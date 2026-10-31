"""
Generuje syntetyczny QA dataset bezpośrednio przez OpenAI API (bez RAGAS TestsetGenerator).
Uruchom po prepare_dataset.py: python data/generate_qa_dataset.py

Wymaga: OPENAI_API_KEY w .env
Koszt: ~$0.10-0.30 za 400 QA par (gpt-4o-mini)
Czas: ~5-10 minut
"""

import json
import logging
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from shared.config import Config
from shared.document_loader import load_documents
from shared.types import Document

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

IN_SCOPE_OUTPUT = Path("data/qa_dataset/in_scope_qa.jsonl")
OUT_OF_SCOPE_OUTPUT = Path("data/qa_dataset/out_of_scope_qa.jsonl")

IN_SCOPE_COUNT = 300
OUT_OF_SCOPE_COUNT = 100

# Typy pytań i ich proporcje
QUESTION_TYPES = {
    "factual": 0.5,       # proste fakty z opisu: "What is the battery life of X?"
    "inferential": 0.3,   # wnioskowanie: "Is X suitable for professional use?"
    "comparative": 0.2,   # porównanie cech: "What connectivity options does X support?"
}

_SYSTEM_PROMPT = """You are a product knowledge base expert. Generate question-answer pairs from product descriptions.
Your output must be valid JSON only — no explanation, no markdown, no extra text.
Always wrap your response in {{"items": [...]}}."""

_IN_SCOPE_PROMPT = """Generate {n} question-answer pairs from this product description.
Mix these types: factual (simple facts), inferential (reasoning about suitability/use cases), comparative (asking about features/specs).

Rules:
- Questions must be answerable ONLY from the provided description
- Answers must be grounded in the description text (quote or paraphrase)
- Questions should vary in difficulty
- Do NOT ask about price, reviews, or ratings

Product description:
{text}

Return EXACTLY this JSON format:
{{
  "items": [
    {{"question": "...", "answer": "...", "type": "factual"}},
    {{"question": "...", "answer": "...", "type": "inferential"}}
  ]
}}"""

_OOD_PROMPT = """Generate {n} questions about kitchen/cooking products that an electronics store would NOT be able to answer.
These questions should be about blenders, pots, pans, coffee makers, microwave ovens, food processors etc.
Questions should sound like genuine product searches but be completely outside the electronics domain.

Return EXACTLY this JSON format:
{{
  "items": [
    {{"question": "...", "category": "kitchen"}},
    {{"question": "...", "category": "cooking"}}
  ]
}}"""


def main() -> None:
    Path("data/qa_dataset").mkdir(parents=True, exist_ok=True)
    config = Config.load()
    config.require_openai()

    from openai import OpenAI
    client = OpenAI(api_key=config.openai_api_key)

    # ── In-scope QA ───────────────────────────────────────────────────────────
    if not IN_SCOPE_OUTPUT.exists():
        logger.info("Generowanie in-scope QA par...")
        docs = load_documents()
        qa_pairs = _generate_in_scope(docs, IN_SCOPE_COUNT, client)
        _save_qa(qa_pairs, IN_SCOPE_OUTPUT)
        logger.info(f"Zapisano {len(qa_pairs)} in-scope par do {IN_SCOPE_OUTPUT}")
    else:
        logger.info(f"In-scope QA już istnieje: {IN_SCOPE_OUTPUT}")

    # ── Out-of-scope QA ───────────────────────────────────────────────────────
    if not OUT_OF_SCOPE_OUTPUT.exists():
        logger.info("Generowanie out-of-scope QA par (pytania SPOZA bazy elektroniki)...")
        ood_pairs = _generate_out_of_scope(OUT_OF_SCOPE_COUNT, client)
        _save_qa(ood_pairs, OUT_OF_SCOPE_OUTPUT)
        logger.info(f"Zapisano {len(ood_pairs)} out-of-scope par do {OUT_OF_SCOPE_OUTPUT}")
    else:
        logger.info(f"Out-of-scope QA już istnieje: {OUT_OF_SCOPE_OUTPUT}")

    _print_stats()


def _generate_in_scope(docs: list[Document], total: int, client) -> list[dict]:
    """Generuje QA pary z opisów produktów — po kilka pytań na produkt."""
    random.seed(42)
    selected = random.sample(docs, min(len(docs), total))

    # ~1-2 pytania na produkt żeby zebrać target total
    questions_per_doc = max(1, total // len(selected))

    pairs = []
    q_idx = 0

    for i, doc in enumerate(selected):
        if len(pairs) >= total:
            break

        n = min(questions_per_doc, total - len(pairs))
        prompt = _IN_SCOPE_PROMPT.format(n=n, text=doc.text[:2000])

        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.7,
                response_format={"type": "json_object"},
            )
            raw = response.choices[0].message.content or "{}"
            parsed = json.loads(raw)
            items = _extract_items(parsed)

            for item in items[:n]:
                if not isinstance(item, dict):
                    continue
                if not item.get("question") or not item.get("answer"):
                    continue
                pairs.append({
                    "question_id": f"q_{q_idx:04d}",
                    "question": item["question"],
                    "ground_truth_answer": item["answer"],
                    "source_product_id": doc.id,
                    "source_product_title": doc.metadata.get("title", ""),
                    "question_type": item.get("type", "factual"),
                    "is_out_of_scope": False,
                })
                q_idx += 1

        except Exception as e:
            logger.warning(f"Błąd generowania dla produktu {doc.id}: {e}")
            continue

        if (i + 1) % 20 == 0:
            logger.info(f"  {len(pairs)}/{total} par wygenerowanych ({i + 1}/{len(selected)} produktów)...")

    logger.info(f"Wygenerowano {len(pairs)} in-scope par")
    return pairs[:total]


def _generate_out_of_scope(total: int, client) -> list[dict]:
    """Generuje pytania o produkty spoza bazy wiedzy (kuchnia, AGD, itp.)."""
    pairs = []
    q_idx = 0
    batch_size = 20

    while len(pairs) < total:
        n = min(batch_size, total - len(pairs))
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": _OOD_PROMPT.format(n=n)},
                ],
                temperature=0.9,
                response_format={"type": "json_object"},
            )
            raw = response.choices[0].message.content or "{}"
            parsed = json.loads(raw)
            items = _extract_items(parsed)

            for item in items[:n]:
                if not isinstance(item, dict) or not item.get("question"):
                    continue
                pairs.append({
                    "question_id": f"ood_{q_idx:04d}",
                    "question": item["question"],
                    "ground_truth_answer": None,
                    "source_product_id": None,
                    "source_product_title": None,
                    "question_type": item.get("category", "kitchen"),
                    "is_out_of_scope": True,
                })
                q_idx += 1

        except Exception as e:
            logger.warning(f"Błąd generowania OOD: {e}")
            break

    logger.info(f"Wygenerowano {len(pairs)} out-of-scope par")
    return pairs[:total]


def _extract_items(parsed: dict | list) -> list[dict]:
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict):
        for v in parsed.values():
            if isinstance(v, list) and (not v or isinstance(v[0], dict)):
                return v
    return []


def _save_qa(pairs: list[dict], path: Path) -> None:
    with path.open("w") as f:
        for pair in pairs:
            f.write(json.dumps(pair) + "\n")


def _print_stats() -> None:
    for path, label in [(IN_SCOPE_OUTPUT, "in-scope"), (OUT_OF_SCOPE_OUTPUT, "out-of-scope")]:
        if not path.exists():
            continue
        with path.open() as f:
            pairs = [json.loads(l) for l in f]
        types: dict[str, int] = {}
        for p in pairs:
            t = p.get("question_type", "unknown")
            types[t] = types.get(t, 0) + 1
        logger.info(f"\n{label}: {len(pairs)} par | typy: {types}")


def load_qa_dataset(path: Path) -> list[dict]:
    """Helper do wczytywania QA dataset w eksperymentach."""
    if not path.exists():
        raise FileNotFoundError(f"{path} nie istnieje. Uruchom: python data/generate_qa_dataset.py")
    with path.open() as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    main()
