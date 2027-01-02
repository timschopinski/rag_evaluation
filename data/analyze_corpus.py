"""
Descriptive statistics of the 800-product corpus (data/raw/electronics_products.jsonl).

Why: the thesis studies RAG for a multi-brand electronics shop that only has product cards
(title, feature bullets, description, specification table), not full technical documentation.
These numbers describe how short, uneven and incomplete those cards are in the actual corpus,
and what the fixed-size chunker really does to them.

Everything is read from the processed file the experiments use. The card sections are the
ones shared/document_loader._to_document writes ("Features:", "Description:", "Specifications:"
blocks after the title), so their presence is exact, not a guess. Tokens are cl100k_base, the
tokenizer of shared/chunkers.py; chunk counts come from the project's own fixed chunker.

Field semantics (not to be over-read):
  store         the Amazon "store" field of the product listing: the brand/storefront name a
                listing is shown under. It is not a seller id and not a verified manufacturer.
  Brand,        keys of the specification table ("details"), filled in by the listing author,
  Manufacturer  present only on some cards and not normalised by Amazon.

Run: python data/analyze_corpus.py   → results/corpus/{corpus_stats.json, per_product.csv}
"""

import json
import logging
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from shared.chunkers import _TOKENIZER, chunk
from shared.config import Config
from shared.document_loader import load_documents

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("results/corpus")
FIT_LIMITS = (128, 256, 512, 1024)
# Same constant as the inline check in shared/chunkers._fixed_chunker
MIN_TAIL_TOKENS = 20
SECTIONS = {"features": "\n\nFeatures:\n", "description": "\n\nDescription:\n", "specifications": "\n\nSpecifications:\n"}


def _section(text: str, name: str) -> str:
    """Body of one card section ('' if absent); sections follow each other in a fixed order."""
    marker = SECTIONS[name]
    start = text.find(marker)
    if start < 0:
        return ""
    body = text[start + len(marker):]
    for other in SECTIONS.values():
        cut = body.find(other)
        if cut >= 0:
            body = body[:cut]
    return body


def _spec_value(spec: str, key: str) -> str | None:
    m = re.search(rf"(?:^|\| ){re.escape(key)}: ([^|]+)", spec)
    return m.group(1).strip() if m else None


def _norm(name: str | None) -> str | None:
    """Case and punctuation folded, so 'SAMSUNG' and 'Samsung' count once."""
    if not name:
        return None
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip() or None


def per_product() -> pd.DataFrame:
    config = Config.load()
    docs = load_documents()
    chunks = chunk(docs, strategy="fixed", config=config, chunk_size=512, overlap=0.0)
    n_chunks = Counter(c.doc_id for c in chunks)
    rows = []
    for d in docs:
        tokens = len(_TOKENIZER.encode(d.text))
        tail = tokens % 512
        spec = _section(d.text, "specifications")
        title = d.metadata.get("title") or ""
        rows.append({
            "id": d.id,
            "tokens": tokens,
            "title_tokens": len(_TOKENIZER.encode(title)),
            "features_tokens": len(_TOKENIZER.encode(_section(d.text, "features"))),
            "description_tokens": len(_TOKENIZER.encode(_section(d.text, "description"))),
            "specifications_tokens": len(_TOKENIZER.encode(spec)),
            "has_title": bool(title.strip()),
            "has_features": SECTIONS["features"] in d.text,
            "has_description": SECTIONS["description"] in d.text,
            "has_specifications": SECTIONS["specifications"] in d.text,
            # Some listings paste the title into the description field: present, but no new information
            "description_repeats_title": _section(d.text, "description").strip().lower() == title.strip().lower(),
            "n_features": _section(d.text, "features").count("\n- ") + _section(d.text, "features").startswith("- "),
            "chunks_512": n_chunks.get(d.id, 0),
            # The chunker stops at a final window shorter than MIN_TAIL_TOKENS (tokens beyond full windows)
            "dropped_tail_tokens": tail if 0 < tail < MIN_TAIL_TOKENS else 0,
            "store": d.metadata.get("store") or "",
            "brand": _spec_value(spec, "Brand"),
            "manufacturer": _spec_value(spec, "Manufacturer"),
            "category_l1": d.metadata["categories"][1] if len(d.metadata.get("categories", [])) > 1 else "(brak)",
            "category_leaf": d.metadata["categories"][-1] if d.metadata.get("categories") else "(brak)",
            "category_depth": len(d.metadata.get("categories", [])),
            "has_price": d.metadata.get("price") not in (None, "", "None"),
        })
    df = pd.DataFrame(rows)
    # The chunker's own output must agree with the arithmetic above
    expected = df["tokens"] // 512 + ((df["tokens"] % 512) >= MIN_TAIL_TOKENS)
    if not (expected == df["chunks_512"]).all():
        raise RuntimeError("Liczba chunków nie zgadza się z regułą pomijania końcówek")
    return df


def describe(s: pd.Series) -> dict:
    q = np.percentile(s, [25, 50, 75, 90, 95, 99])
    return {"min": int(s.min()), "max": int(s.max()), "mean": float(s.mean()), "median": float(q[1]),
            "std": float(s.std(ddof=1)), "q1": float(q[0]), "q3": float(q[2]),
            "p90": float(q[3]), "p95": float(q[4]), "p99": float(q[5])}


def summarize(df: pd.DataFrame) -> dict:
    n = len(df)
    combo = (df["has_features"].map({True: "F", False: "-"}) + df["has_description"].map({True: "D", False: "-"})
             + df["has_specifications"].map({True: "S", False: "-"}))
    combo_labels = {"FDS": "cechy + opis + specyfikacja", "F-S": "cechy + specyfikacja", "FD-": "cechy + opis",
                    "-DS": "opis + specyfikacja", "F--": "tylko cechy", "-D-": "tylko opis", "--S": "tylko specyfikacja",
                    "---": "sam tytuł"}
    stores = df["store"].replace("", np.nan)
    one_chunk = df["chunks_512"] == 1
    fits_512 = df["tokens"] <= 512
    total_tokens = int(df["tokens"].sum())
    return {
        "products": n,
        "source": "McAuley-Lab/Amazon-Reviews-2023, raw_meta_Electronics: pierwsze 800 produktów spełniających "
                  "filtr (tytuł, opis lub cechy, ≥ 50 ocen) w kolejności pliku źródłowego",
        "tokenizer": "cl100k_base",
        "store": {
            "non_empty": int(stores.notna().sum()),
            "unique_raw": int(stores.dropna().nunique()),
            "unique_normalised": int(stores.dropna().map(_norm).nunique()),
            "products_per_store_max": int(stores.value_counts().max()),
            "stores_with_one_product": int((stores.value_counts() == 1).sum()),
            "top10": stores.value_counts().head(10).to_dict(),
        },
        "brand_field": {"present": int(df["brand"].notna().sum()),
                        "unique_normalised": int(df["brand"].dropna().map(_norm).nunique())},
        "manufacturer_field": {"present": int(df["manufacturer"].notna().sum()),
                               "unique_normalised": int(df["manufacturer"].dropna().map(_norm).nunique())},
        "categories": {
            "level1_unique": int(df["category_l1"].nunique()),
            "level1_counts": df["category_l1"].value_counts().to_dict(),
            "leaf_unique": int(df["category_leaf"].nunique()),
            "depth_counts": {int(k): int(v) for k, v in df["category_depth"].value_counts().sort_index().items()},
        },
        "sections": {
            "title": int(df["has_title"].sum()),
            "features": int(df["has_features"].sum()),
            "description": int(df["has_description"].sum()),
            "specifications": int(df["has_specifications"].sum()),
            "all_three_plus_title": int((df["has_title"] & df["has_features"] & df["has_description"]
                                         & df["has_specifications"]).sum()),
            "no_description": int((~df["has_description"]).sum()),
            "description_repeats_title": int(df["description_repeats_title"].sum()),
            "description_under_50_tokens": int((df["has_description"] & (df["description_tokens"] < 50)).sum()),
            "no_description_pct": float((~df["has_description"]).mean() * 100),
            "combinations": {combo_labels[k]: int(v) for k, v in combo.value_counts().items()},
            "price_present": int(df["has_price"].sum()),
            "features_bullets": describe(df.loc[df["has_features"], "n_features"]),
        },
        "tokens": describe(df["tokens"]),
        "tokens_by_section": {s: describe(df.loc[df[f"has_{s}"], f"{s}_tokens"])
                              for s in ("features", "description", "specifications")},
        "fits_whole": {str(k): {"count": int((df["tokens"] <= k).sum()), "pct": float((df["tokens"] <= k).mean() * 100)}
                       for k in FIT_LIMITS},
        "fixed_512": {
            "chunks_total": int(df["chunks_512"].sum()),
            "chunks_per_product": {int(k): int(v) for k, v in df["chunks_512"].value_counts().sort_index().items()},
            "one_chunk": int(one_chunk.sum()),
            "fits_512_tokens": int(fits_512.sum()),
            "one_chunk_after_dropping_tail": int((one_chunk & ~fits_512).sum()),
            "products_with_dropped_tail": int((df["dropped_tail_tokens"] > 0).sum()),
            "dropped_tokens": int(df["dropped_tail_tokens"].sum()),
            "dropped_tokens_pct": float(df["dropped_tail_tokens"].sum() / total_tokens * 100),
            "dropped_tail_tokens": describe(df.loc[df["dropped_tail_tokens"] > 0, "dropped_tail_tokens"]),
            "total_tokens": total_tokens,
        },
    }


def main() -> None:
    df = per_product()
    stats = summarize(df)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_DIR / "per_product.csv", index=False)
    (OUTPUT_DIR / "corpus_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    t, f = stats["tokens"], stats["fixed_512"]
    logger.info(f"{stats['products']} produktów, store: {stats['store']['unique_raw']} unikatowych; tokeny: "
                f"średnia {t['mean']:.5f}, mediana {t['median']}, min {t['min']}, max {t['max']}; ≤512: "
                f"{f['fits_512_tokens']}, 1 chunk: {f['one_chunk']}, chunki {f['chunks_per_product']} = {f['chunks_total']}")


if __name__ == "__main__":
    main()
