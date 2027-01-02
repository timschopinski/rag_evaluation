"""
Adds the 50th "partial" question to data/qa_dataset/ood_qa.jsonl (299 → 300 questions).

Why one question is missing: the original run (generate_ood_dataset.py, Nov 2026) stopped
after 50 verified partial candidates; the deterministic "missing part is asked" filter was
added afterwards and removed ood_partial_047, leaving 49. Its candidate was never written down.

What this script does, so the extra question follows the original procedure exactly:
  1. Rebuilds the original partial candidate pool (seed 42, same shuffle, same in-scope
     exclusion) through generate_ood_dataset.candidate_pools, and checks that every existing
     partial question's product sits in it. That proves the pool order is the original one.
  2. Continues the original loop right after the last accepted candidate (the product of the
     highest existing partial ID). Earlier positions were either accepted, rejected, or held the
     dropped 047, so none of them is reused.
  3. Runs the unchanged generator / LLM verifier / deterministic filter (_gen_verified, same
     model, prompts and temperatures) and keeps the FIRST candidate that passes. The system's
     answers are never looked at.
  4. Writes the question with the next free ID (ood_partial_050: 049 is taken, and 047 is not
     reused because it named a different, dropped question) after the last partial row.
     The other 299 lines are copied byte for byte.

Every attempt is logged to data/qa_dataset/ood_partial_supplement_log.json.

Run: python data/supplement_ood_partial.py            (refuses if the dataset already has 300)
"""

import json
import logging
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.generate_ood_dataset import (
    CORPUS_PATH,
    EXPECTED,
    OUTPUT_PATH,
    SEED,
    _gen_verified,
    _Generator,
    candidate_pools,
)
from shared.config import Config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

NEW_ID = "ood_partial_050"
TARGET_TOTAL = 300
LOG_PATH = Path("data/qa_dataset/ood_partial_supplement_log.json")


def resume_position(pool_ids: list[str], existing: list[dict]) -> int:
    """Index in the pool right after the last accepted partial product."""
    positions = {}
    for row in existing:
        pid = row["source_product_id"]
        if pid not in pool_ids:
            raise RuntimeError(f"{row['question_id']}: produkt {pid} nie należy do odtworzonej puli — inna kolejność")
        positions[row["question_id"]] = pool_ids.index(pid)
    order = [positions[q] for q in sorted(positions)]
    if order != sorted(order):
        raise RuntimeError("Kolejność ID nie odpowiada kolejności w puli — pula nie jest pierwotna")
    return max(order) + 1


def main() -> None:
    lines = OUTPUT_PATH.read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    if len(rows) >= TARGET_TOTAL or any(r["question_id"] == NEW_ID for r in rows):
        logger.info(f"{OUTPUT_PATH} ma już {len(rows)} pytań / {NEW_ID}. Nic do zrobienia.")
        return

    config = Config.load()
    config.require_openai()
    with CORPUS_PATH.open() as f:
        corpus = [json.loads(line) for line in f]
    partial_pool, cf_pool = candidate_pools(corpus, random.Random(SEED))
    pool_ids = [p["id"] for p in partial_pool]

    existing = [r for r in rows if r["ood_type"] == "partial"]
    start = resume_position(pool_ids, existing)
    used = {r["source_product_id"] for r in rows if r.get("source_product_id")}
    candidates = [p for p in partial_pool[start:] if p["id"] not in used]
    logger.info(f"Pula partial: {len(pool_ids)}; ostatni przyjęty kandydat na pozycji {start - 1}; "
                f"wznawiam od pozycji {start} ({len(candidates)} kandydatów)")

    gen = _Generator(config)
    attempts: list[dict] = []
    found = _gen_verified(gen, candidates, "partial", limit=1, attempts=attempts)
    if not found:
        raise RuntimeError("Żaden kandydat nie przeszedł weryfikacji")
    item = found[0]

    new_row = {
        "question_id": NEW_ID,
        "question": item["question"],
        "ood_type": "partial",
        "expected_behavior": EXPECTED["partial"],
        "source_product_id": item["source_product_id"],
        "source_product_title": item["source_product_title"],
        "reference_answer": item.get("reference_answer"),
        "answerable_part": item.get("answerable_part"),
        "missing_part": item.get("missing_part"),
        "false_premise": None,
        "topic": None,
        "is_out_of_scope": True,
    }
    # Insert after the last partial row so the file stays grouped by type
    last_partial = max(i for i, r in enumerate(rows) if r["ood_type"] == "partial")
    lines.insert(last_partial + 1, json.dumps(new_row, ensure_ascii=False))
    OUTPUT_PATH.write_text("\n".join(lines) + "\n")

    LOG_PATH.write_text(json.dumps({
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "question_id": NEW_ID,
        "model_alias": config.ood_generation_model,
        "served_models": sorted([m, fp] for m, fp in gen.served_models),
        "seed": SEED,
        "pool_size": len(pool_ids),
        "resume_position": start,
        "attempts": [{"pool_position": pool_ids.index(a["source_product_id"]), **a} for a in attempts],
        "cost_usd": gen.cost,
    }, indent=2, ensure_ascii=False))
    counts = Counter(json.loads(line)["ood_type"] for line in lines)
    logger.info(f"Dodano {NEW_ID} ({item['source_product_id']}) po {len(attempts)} próbach, koszt ${gen.cost:.5f}. "
                f"Rozkład: {dict(counts)}")


if __name__ == "__main__":
    main()
