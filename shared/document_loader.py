import json
import logging
from pathlib import Path

from shared.types import Document

logger = logging.getLogger(__name__)

_RAW_PATH = Path("data/raw/electronics_products.jsonl")


def load_documents(source: str = "file", max_products: int = 800, min_ratings: int = 50) -> list[Document]:
    """
    Wczytuje produkty elektroniczne jako dokumenty RAG.
    source='file'  — z lokalnego JSONL (szybkie, po prepare_dataset.py)
    source='hf'    — bezpośrednio z HuggingFace (wolne, ~30 min pierwsze pobieranie)
    """
    if source == "file":
        return _load_from_file(_RAW_PATH)
    return _load_from_huggingface(max_products, min_ratings)


def _load_from_file(path: Path) -> list[Document]:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} nie istnieje. Uruchom najpierw: python data/prepare_dataset.py"
        )
    docs = []
    with path.open() as f:
        for line in f:
            raw = json.loads(line)
            docs.append(Document(id=raw["id"], text=raw["text"], metadata=raw["metadata"]))
    logger.info(f"Wczytano {len(docs)} dokumentów z {path}")
    return docs


def _load_from_huggingface(max_products: int, min_ratings: int) -> list[Document]:
    from datasets import load_dataset  # leniwy import — nie każdy moduł potrzebuje HF

    logger.info("Pobieranie Amazon Reviews 2023 Electronics z HuggingFace...")
    dataset = load_dataset(
        "McAuley-Lab/Amazon-Reviews-2023",
        "raw_meta_Electronics",
        split="full",
        trust_remote_code=True,
    )

    docs = []
    for product in dataset:
        if not _is_valid(product, min_ratings):
            continue
        docs.append(_to_document(product))
        if len(docs) >= max_products:
            break

    logger.info(f"Wczytano {len(docs)} dokumentów z HuggingFace")
    return docs


def _is_valid(product: dict, min_ratings: int) -> bool:
    return (
        bool(product.get("title", "").strip())
        and bool(product.get("description") or product.get("features"))
        and (product.get("rating_number") or 0) >= min_ratings
    )


def _to_document(product: dict) -> Document:
    parts = []

    title = (product.get("title") or "").strip()
    if title:
        parts.append(title)

    features = [f for f in (product.get("features") or []) if f]
    if features:
        parts.append("Features:\n" + "\n".join(f"- {f}" for f in features))

    description = " ".join([d for d in (product.get("description") or []) if d]).strip()
    if description:
        parts.append(f"Description:\n{description}")

    details = product.get("details") or {}
    if details:
        spec_line = " | ".join(f"{k}: {v}" for k, v in details.items() if v)
        parts.append(f"Specifications:\n{spec_line}")

    return Document(
        id=product["parent_asin"],
        text="\n\n".join(parts),
        metadata={
            "title": title,
            "categories": product.get("categories", []),
            "price": product.get("price", ""),
            "average_rating": product.get("average_rating", 0.0),
            "rating_number": product.get("rating_number", 0),
            "store": product.get("store", ""),
        },
    )
