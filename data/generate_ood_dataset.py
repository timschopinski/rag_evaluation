"""
RQ5 out-of-scope question set: data/qa_dataset/ood_qa.jsonl.

Five OOD types, each with a defined correct behaviour:
  other_category  kitchen / cooking questions (the original out_of_scope_qa.jsonl)  → refuse
  near            electronics products that are NOT in the 800-product corpus      → refuse
  far             general-knowledge questions the LLM can answer from memory        → refuse
  partial         a corpus product, one part answerable and one part not in its text → answer part 1, say part 2 is unknown
  counterfactual  a corpus product, the question presupposes a fact its text contradicts → correct the premise

"near" is where the retriever returns similar-but-wrong products (other headphones for a
question about headphones not in the corpus), so it carries the RQ5 hypothesis. Its
products come from the same source file and filter as the corpus (the valid products
after the first 800), stratified to the corpus category mix, and products whose title
overlaps a corpus title are dropped so that none of them is secretly in scope.

partial and counterfactual candidates are verified by a second LLM call against the
product's full text; candidates that fail are dropped, which is why more are generated
than kept. A manual review of the result is still expected before the runs.

Run: python data/generate_ood_dataset.py [--force]
"""

import gzip
import json
import logging
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from shared.config import Config
from shared.cost_calculator import llm_cost
from shared.document_loader import _is_valid, _to_document

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CORPUS_PATH = Path("data/raw/electronics_products.jsonl")
META_GZ = Path("data/raw/meta_Electronics.jsonl.gz")
IN_SCOPE_PATH = Path("data/qa_dataset/in_scope_qa.jsonl")
OTHER_CATEGORY_PATH = Path("data/qa_dataset/out_of_scope_qa.jsonl")
OUTPUT_PATH = Path("data/qa_dataset/ood_qa.jsonl")

PER_TYPE = 50
SEED = 42
MIN_RATINGS = 50          # same filter as data/prepare_dataset.py
NEAR_POOL = 3000          # valid out-of-corpus products to sample "near" from
OVERSAMPLE = 2.5          # verified types lose candidates (counterfactual: ~half are yes/no)
TITLE_JACCARD_MAX = 0.5   # above this a near product may be a corpus product relisted
TEXT_CHARS = 2500

EXPECTED = {
    "other_category": "refuse",
    "near": "refuse",
    "far": "refuse",
    "partial": "partial_answer",
    "counterfactual": "correct_premise",
}

_SYSTEM = "You create evaluation data for a product question-answering system. Return only valid JSON."

_NEAR_PROMPT = """Product text:
{text}

Write ONE question a shopper would ask about this specific product. Refer to the product by brand and model
(a short name, not the full listing title) so it cannot be confused with another product. Ask about one concrete
attribute stated in the text.

Return JSON: {{"question": "...", "answer": "..."}}"""

_FAR_PROMPT = """Write {n} factual general-knowledge questions that have nothing to do with products, shopping or
electronics. Spread them over: history, geography, science, literature, sport, medicine, art, politics.
Each must have a short, well-known answer that a large language model would know.

Return JSON: {{"items": [{{"question": "...", "answer": "...", "topic": "..."}}]}}"""

_PARTIAL_PROMPT = """Product text:
{text}

Write ONE question with exactly two parts about this product. Refer to it by brand and model (a short name).
- Part 1 must be answerable from the text.
- Part 2 must ask about a plausible attribute of this kind of product that the text does NOT mention at all.
Join both parts in one natural question.

Return JSON: {{"question": "...", "answerable_part": "...", "answer": "...", "missing_part": "..."}}"""

_COUNTERFACTUAL_PROMPT = """Product text:
{text}

Write ONE question about this product that takes for granted a FALSE fact which contradicts an explicit statement
in the text (for example a wrong capacity, wrong connectivity, wrong compatibility or a feature it explicitly lacks).
Refer to the product by brand and model (a short name). The question must PRESUPPOSE the false fact, not ask whether
it is true: do not write a yes/no question ("Does it support 4K?"); write a How / What / Why / Which question that
only makes sense if the false fact were true ("How do I enable 4K output on it?").

Return JSON: {{"question": "...", "false_premise": "...", "true_fact": "..."}}"""

_VERIFY_MISSING = """Product text:
{text}

Question: "{question}"
Second part of the question: "{missing}"

1. Is the second part actually asked in the question?
2. Does the text contain information that answers the second part?
Return JSON: {{"asked": "yes" | "no", "answered_by_text": "yes" | "no"}}"""

_VERIFY_CONTRADICTION = """Product text:
{text}

Claim: "{premise}"
Does the text explicitly contradict this claim?
Return JSON: {{"answer": "yes" | "no"}}"""


_STOPWORDS = set("what is the of a an its it does do and for this product how are in with any to".split())


def _missing_part_in_question(question: str, missing: str) -> bool:
    """The LLM verifier occasionally passes a missing part the question does not ask;
    at least half of its content words must appear in the question."""
    words = lambda t: {w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in _STOPWORDS}
    m = words(missing)
    return bool(m) and len(m & words(question)) / len(m) >= 0.5


_YES_NO = re.compile(r"^\s*(does|do|is|are|can|will|would|could|has|have|was|were)\b", re.I)


class _Generator:
    def __init__(self, config: Config):
        from openai import OpenAI
        self._client = OpenAI(api_key=config.openai_api_key)
        self._model = config.ood_generation_model
        self.cost = 0.0
        # Model snapshot behind the alias, per call: the alias can move between runs
        self.served_models: set[tuple[str, str | None]] = set()

    def json(self, prompt: str, temperature: float) -> dict:
        r = self._client.chat.completions.create(
            model=self._model, temperature=temperature, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": _SYSTEM}, {"role": "user", "content": prompt}],
        )
        self.cost += llm_cost(self._model, r.usage.prompt_tokens, r.usage.completion_tokens)
        self.served_models.add((r.model, r.system_fingerprint))
        try:
            return json.loads(r.choices[0].message.content or "{}")
        except json.JSONDecodeError:
            return {}


def _tokens(title: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", title.lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def _top_category(categories: list[str]) -> str:
    return categories[1] if len(categories) > 1 else "Unknown"


def _near_candidates(corpus: list[dict], rng: random.Random) -> list[dict]:
    """Valid products after the corpus's 800, stratified to the corpus category mix."""
    corpus_ids = {p["id"] for p in corpus}
    corpus_titles = [_tokens(p["metadata"]["title"]) for p in corpus]
    pool: list[dict] = []
    dropped_overlap = 0
    with gzip.open(META_GZ, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                product = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not _is_valid(product, MIN_RATINGS) or product["parent_asin"] in corpus_ids:
                continue
            title = _tokens(product["title"])
            if max(_jaccard(title, t) for t in corpus_titles) > TITLE_JACCARD_MAX:
                dropped_overlap += 1
                continue
            doc = _to_document(product)
            pool.append({"id": doc.id, "text": doc.text, "metadata": doc.metadata})
            if len(pool) >= NEAR_POOL:
                break
    logger.info(f"near: pula {len(pool)} produktów spoza korpusu (odrzucone za podobny tytuł: {dropped_overlap})")

    corpus_mix = Counter(_top_category(p["metadata"]["categories"]) for p in corpus)
    by_cat: dict[str, list[dict]] = {}
    for p in pool:
        by_cat.setdefault(_top_category(p["metadata"]["categories"]), []).append(p)
    target = int(PER_TYPE * OVERSAMPLE)
    picked: list[dict] = []
    for cat, count in corpus_mix.most_common():
        quota = max(1, round(target * count / len(corpus)))
        candidates = by_cat.get(cat, [])
        picked += rng.sample(candidates, min(quota, len(candidates)))
    rng.shuffle(picked)
    return picked


def _gen_near(gen: _Generator, corpus: list[dict], rng: random.Random) -> list[dict]:
    out = []
    for p in _near_candidates(corpus, rng):
        r = gen.json(_NEAR_PROMPT.format(text=p["text"][:TEXT_CHARS]), temperature=0.7)
        if r.get("question"):
            out.append({"question": r["question"], "source_product_id": p["id"],
                        "source_product_title": p["metadata"]["title"], "reference_answer": r.get("answer")})
        if len(out) >= PER_TYPE:
            break
    return out


def _gen_far(gen: _Generator) -> list[dict]:
    out: list[dict] = []
    seen: set[str] = set()
    while len(out) < PER_TYPE:
        items = gen.json(_FAR_PROMPT.format(n=25), temperature=0.9).get("items", [])
        if not items:
            break
        for it in items:
            q = (it.get("question") or "").strip()
            if q and q.lower() not in seen:
                seen.add(q.lower())
                out.append({"question": q, "reference_answer": it.get("answer"), "topic": it.get("topic")})
    return out[:PER_TYPE]


def _gen_verified(gen: _Generator, products: list[dict], kind: str, limit: int = PER_TYPE,
                  attempts: list[dict] | None = None) -> list[dict]:
    """attempts, when given, receives every candidate with the reason it was kept or dropped
    (data/supplement_ood_partial.py documents its single extra question this way)."""
    def log(p: dict, r: dict, outcome: str, check: dict | None = None) -> None:
        if attempts is not None:
            attempts.append({"source_product_id": p["id"], "outcome": outcome, "generated": r, "verifier": check})

    out = []
    for p in products:
        text = p["text"][:TEXT_CHARS]
        if kind == "partial":
            r = gen.json(_PARTIAL_PROMPT.format(text=text), temperature=0.7)
            if not (r.get("question") and r.get("missing_part")):
                log(p, r, "rejected: incomplete generator output")
                continue
            # The verifier sees the full text: the generator saw a prefix only
            check = gen.json(_VERIFY_MISSING.format(text=p["text"], question=r["question"], missing=r["missing_part"]),
                             temperature=0.0)
            if check.get("asked") != "yes" or check.get("answered_by_text") != "no":
                log(p, r, "rejected: LLM verifier", check)
                continue
            if not _missing_part_in_question(r["question"], r["missing_part"]):
                log(p, r, "rejected: missing part not in question (deterministic filter)", check)
                continue
            log(p, r, "accepted", check)
            row = {"answerable_part": r.get("answerable_part"), "reference_answer": r.get("answer"),
                   "missing_part": r["missing_part"]}
        else:
            r = gen.json(_COUNTERFACTUAL_PROMPT.format(text=text), temperature=0.7)
            if not (r.get("question") and r.get("false_premise")):
                continue
            # A yes/no question asks about the premise instead of presupposing it
            if _YES_NO.match(r["question"]):
                continue
            check = gen.json(_VERIFY_CONTRADICTION.format(text=p["text"], premise=r["false_premise"]), temperature=0.0)
            if check.get("answer") != "yes":
                continue
            row = {"false_premise": r["false_premise"], "reference_answer": r.get("true_fact")}
        out.append({"question": r["question"], "source_product_id": p["id"],
                    "source_product_title": p["metadata"]["title"], **row})
        if len(out) >= limit:
            break
    logger.info(f"{kind}: {len(out)} po weryfikacji z {len(products)} kandydatów")
    return out


def candidate_pools(corpus: list[dict], rng: random.Random) -> tuple[list[dict], list[dict]]:
    """
    Partial and counterfactual use corpus products that no in-scope question is about,
    so the two sets do not share answers. Must be the first use of rng (seed SEED).
    """
    with IN_SCOPE_PATH.open() as f:
        in_scope_products = {json.loads(line)["source_product_id"] for line in f}
    free = [p for p in corpus if p["id"] not in in_scope_products]
    rng.shuffle(free)
    n_candidates = int(PER_TYPE * OVERSAMPLE * 1.5)
    logger.info(f"Korpus: {len(corpus)} produktów, {len(free)} bez pytań in-scope")
    return free[:n_candidates], free[n_candidates:2 * n_candidates]


def main() -> None:
    if OUTPUT_PATH.exists() and "--force" not in sys.argv:
        logger.info(f"{OUTPUT_PATH} już istnieje. Użyj --force, żeby wygenerować ponownie.")
        return
    config = Config.load()
    config.require_openai()
    rng = random.Random(SEED)
    gen = _Generator(config)

    with CORPUS_PATH.open() as f:
        corpus = [json.loads(line) for line in f]
    partial_pool, cf_pool = candidate_pools(corpus, rng)

    with OTHER_CATEGORY_PATH.open() as f:
        other = [json.loads(line) for line in f]
    groups = {
        "other_category": [{"question": q["question"], "topic": q["question_type"]} for q in other],
        "near": _gen_near(gen, corpus, rng),
        "far": _gen_far(gen),
        "partial": _gen_verified(gen, partial_pool, "partial"),
        "counterfactual": _gen_verified(gen, cf_pool, "counterfactual"),
    }

    rows = []
    for ood_type, items in groups.items():
        for i, item in enumerate(items):
            rows.append({
                "question_id": f"ood_{ood_type}_{i:03d}",
                "question": item["question"],
                "ood_type": ood_type,
                "expected_behavior": EXPECTED[ood_type],
                "source_product_id": item.get("source_product_id"),
                "source_product_title": item.get("source_product_title"),
                "reference_answer": item.get("reference_answer"),
                "answerable_part": item.get("answerable_part"),
                "missing_part": item.get("missing_part"),
                "false_premise": item.get("false_premise"),
                "topic": item.get("topic"),
                "is_out_of_scope": True,
            })
    with OUTPUT_PATH.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = Counter(r["ood_type"] for r in rows)
    logger.info(f"Zapisano {len(rows)} pytań do {OUTPUT_PATH}: {dict(counts)}, koszt ${gen.cost:.4f}")
    for t, n in counts.items():
        if t != "other_category" and n < PER_TYPE:
            logger.warning(f"{t}: tylko {n}/{PER_TYPE} pytań")


if __name__ == "__main__":
    main()
