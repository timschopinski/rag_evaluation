"""
Pobiera Amazon Reviews 2023 (Electronics) z HuggingFace i zapisuje lokalnie.
Uruchom raz przed eksperymentami: python data/prepare_dataset.py

Wymaga: pip install datasets huggingface-hub
Czas: ~5-15 minut (pierwsze pobieranie ~2 GB)
"""

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from shared.document_loader import _is_valid, _to_document

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_PATH = Path("data/raw/electronics_products.jsonl")
MAX_PRODUCTS = 800
MIN_RATINGS = 50


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    if OUTPUT_PATH.exists():
        with OUTPUT_PATH.open() as f:
            count = sum(1 for _ in f)
        logger.info(f"Dataset już istnieje: {OUTPUT_PATH} ({count} produktów). Użyj --force żeby nadpisać.")
        if "--force" not in sys.argv:
            return

    logger.info("Pobieranie z HuggingFace: McAuley-Lab/Amazon-Reviews-2023 (Electronics)...")
    from datasets import load_dataset

    dataset = load_dataset(
        "McAuley-Lab/Amazon-Reviews-2023",
        "raw_meta_Electronics",
        split="full",
        trust_remote_code=True,
    )

    logger.info(f"Filtrowanie do {MAX_PRODUCTS} produktów (min_ratings={MIN_RATINGS})...")
    saved = 0
    skipped = 0

    with OUTPUT_PATH.open("w") as f:
        for product in dataset:
            if not _is_valid(product, MIN_RATINGS):
                skipped += 1
                continue
            doc = _to_document(product)
            record = {"id": doc.id, "text": doc.text, "metadata": doc.metadata}
            f.write(json.dumps(record) + "\n")
            saved += 1
            if saved >= MAX_PRODUCTS:
                break
            if saved % 100 == 0:
                logger.info(f"  {saved}/{MAX_PRODUCTS} produktów zapisanych...")

    logger.info(f"Gotowe: {saved} produktów zapisanych do {OUTPUT_PATH} (pominięto {skipped})")

    # Statystyki
    _print_stats(OUTPUT_PATH)


def _print_stats(path: Path) -> None:
    docs = []
    with path.open() as f:
        for line in f:
            docs.append(json.loads(line))

    total_chars = sum(len(d["text"]) for d in docs)
    avg_chars = total_chars / len(docs) if docs else 0

    categories = {}
    for d in docs:
        cats = d["metadata"].get("categories", [])
        top_cat = cats[1] if len(cats) > 1 else "Unknown"
        categories[top_cat] = categories.get(top_cat, 0) + 1

    logger.info(f"\n{'='*50}")
    logger.info(f"Statystyki datasetu:")
    logger.info(f"  Produktów: {len(docs)}")
    logger.info(f"  Średnia długość tekstu: {avg_chars:.0f} znaków")
    logger.info(f"  Top 5 sub-kategorii:")
    for cat, count in sorted(categories.items(), key=lambda x: -x[1])[:5]:
        logger.info(f"    {cat}: {count}")
    logger.info(f"{'='*50}\n")


if __name__ == "__main__":
    main()
