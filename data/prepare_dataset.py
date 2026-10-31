"""
Pobiera Amazon Reviews 2023 (Electronics) bezpośrednio z serwera McAuley Lab i zapisuje lokalnie.
Uruchom raz przed eksperymentami: python data/prepare_dataset.py

Nie wymaga HuggingFace datasets library — używa bezpośredniego HTTP download.
Czas: ~5-15 minut (plik ~1-2 GB skompresowany)
"""

import gzip
import json
import logging
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).parent.parent))

from shared.document_loader import _is_valid, _to_document

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SOURCE_URL = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Electronics.jsonl.gz"
GZ_PATH = Path("data/raw/meta_Electronics.jsonl.gz")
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

    _download_if_needed(SOURCE_URL, GZ_PATH)
    _extract_and_filter(GZ_PATH, OUTPUT_PATH)
    _print_stats(OUTPUT_PATH)


def _download_if_needed(url: str, dest: Path) -> None:
    if dest.exists():
        logger.info(f"Plik skompresowany już istnieje: {dest} — pomijam pobieranie")
        return

    logger.info(f"Pobieranie: {url}")
    logger.info("Rozmiar: ~1-2 GB. Może potrwać kilka minut...")

    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        downloaded = 0
        with dest.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):  # 1 MB chunks
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded / total * 100
                    print(f"\r  {pct:.1f}% ({downloaded // 1024 // 1024} MB / {total // 1024 // 1024} MB)", end="", flush=True)
    print()
    logger.info(f"Pobrano: {dest}")


def _extract_and_filter(gz_path: Path, output_path: Path) -> None:
    logger.info(f"Filtrowanie do {MAX_PRODUCTS} produktów (min_ratings={MIN_RATINGS})...")
    saved = 0
    skipped = 0
    processed = 0

    with gzip.open(gz_path, "rt", encoding="utf-8") as gz_file, output_path.open("w") as out:
        for line in gz_file:
            line = line.strip()
            if not line:
                continue

            processed += 1
            try:
                product = json.loads(line)
            except json.JSONDecodeError:
                continue

            if not _is_valid(product, MIN_RATINGS):
                skipped += 1
                continue

            doc = _to_document(product)
            record = {"id": doc.id, "text": doc.text, "metadata": doc.metadata}
            out.write(json.dumps(record) + "\n")
            saved += 1

            if saved % 100 == 0:
                logger.info(f"  {saved}/{MAX_PRODUCTS} produktów zapisanych (przetworzono {processed})...")

            if saved >= MAX_PRODUCTS:
                break

    logger.info(f"Gotowe: {saved} produktów zapisanych do {output_path} (pominięto {skipped})")


def _print_stats(path: Path) -> None:
    docs = []
    with path.open() as f:
        for line in f:
            docs.append(json.loads(line))

    total_chars = sum(len(d["text"]) for d in docs)
    avg_chars = total_chars / len(docs) if docs else 0

    categories: dict[str, int] = {}
    for d in docs:
        cats = d["metadata"].get("categories", [])
        top_cat = cats[1] if len(cats) > 1 else "Unknown"
        categories[top_cat] = categories.get(top_cat, 0) + 1

    logger.info(f"\n{'=' * 50}")
    logger.info("Statystyki datasetu:")
    logger.info(f"  Produktów: {len(docs)}")
    logger.info(f"  Średnia długość tekstu: {avg_chars:.0f} znaków")
    logger.info("  Top 5 sub-kategorii:")
    for cat, count in sorted(categories.items(), key=lambda x: -x[1])[:5]:
        logger.info(f"    {cat}: {count}")
    logger.info(f"{'=' * 50}\n")


if __name__ == "__main__":
    main()
