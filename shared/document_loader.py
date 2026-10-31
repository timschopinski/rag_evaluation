import json
import logging
from pathlib import Path

from shared.types import Document

logger = logging.getLogger(__name__)

_RAW_PATH = Path("data/raw/electronics_products.jsonl")


def load_documents(path: Path = _RAW_PATH) -> list[Document]:
    """
    Wczytuje produkty elektroniczne z lokalnego JSONL.
    Przed pierwszym użyciem uruchom: python data/prepare_dataset.py
    """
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
