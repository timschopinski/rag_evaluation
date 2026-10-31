"""
Generuje syntetyczny QA dataset z corpus produktów używając RAGAS TestsetGenerator.
Uruchom po prepare_dataset.py: python data/generate_qa_dataset.py

Wymaga: OPENAI_API_KEY w .env
Koszt: ~$0.50-1.00 za 400 QA par (gpt-4o-mini)
Czas: ~15-30 minut
"""

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from shared.config import Config
from shared.document_loader import load_documents

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

IN_SCOPE_OUTPUT = Path("data/qa_dataset/in_scope_qa.jsonl")
OUT_OF_SCOPE_OUTPUT = Path("data/qa_dataset/out_of_scope_qa.jsonl")

IN_SCOPE_COUNT = 300
OUT_OF_SCOPE_COUNT = 100


def main() -> None:
    Path("data/qa_dataset").mkdir(parents=True, exist_ok=True)
    config = Config.load()
    config.require_openai()

    # ── In-scope QA ───────────────────────────────────────────────────────────
    if not IN_SCOPE_OUTPUT.exists():
        logger.info("Generowanie in-scope QA par...")
        docs = load_documents(source="file")
        qa_pairs = _generate_with_ragas(docs, IN_SCOPE_COUNT, config)
        _save_qa(qa_pairs, IN_SCOPE_OUTPUT)
        logger.info(f"Zapisano {len(qa_pairs)} in-scope par do {IN_SCOPE_OUTPUT}")
    else:
        logger.info(f"In-scope QA już istnieje: {IN_SCOPE_OUTPUT}")

    # ── Out-of-scope QA ───────────────────────────────────────────────────────
    if not OUT_OF_SCOPE_OUTPUT.exists():
        logger.info("Generowanie out-of-scope QA par (pytania o produkty SPOZA korpusu)...")
        ood_docs = _load_ood_documents(config)
        ood_pairs = _generate_with_ragas(ood_docs, OUT_OF_SCOPE_COUNT, config)
        # Oznaczamy jako OOD
        for pair in ood_pairs:
            pair["is_out_of_scope"] = True
        _save_qa(ood_pairs, OUT_OF_SCOPE_OUTPUT)
        logger.info(f"Zapisano {len(ood_pairs)} out-of-scope par do {OUT_OF_SCOPE_OUTPUT}")
    else:
        logger.info(f"Out-of-scope QA już istnieje: {OUT_OF_SCOPE_OUTPUT}")


def _generate_with_ragas(docs, count: int, config: Config) -> list[dict]:
    from langchain_core.documents import Document as LCDocument
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas.testset import TestsetGenerator
    from ragas.testset.evolutions import multi_context, reasoning, simple

    lc_docs = [
        LCDocument(page_content=doc.text, metadata={"source": doc.id, **doc.metadata})
        for doc in docs
    ]

    generator_llm = ChatOpenAI(model="gpt-4o-mini", api_key=config.openai_api_key)
    critic_llm = ChatOpenAI(model="gpt-4o-mini", api_key=config.openai_api_key)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=config.openai_api_key)

    generator = TestsetGenerator.from_langchain(generator_llm, critic_llm, embeddings)

    testset = generator.generate_with_langchain_docs(
        lc_docs,
        test_size=count,
        distributions={simple: 0.5, reasoning: 0.3, multi_context: 0.2},
    )

    qa_pairs = []
    for i, row in testset.to_pandas().iterrows():
        qa_pairs.append({
            "question_id": f"q_{i:04d}",
            "question": row.get("question", ""),
            "ground_truth_answer": row.get("ground_truth", ""),
            "source_context": row.get("contexts", []),
            "question_type": row.get("evolution_type", "simple"),
            "is_out_of_scope": False,
        })

    return qa_pairs


def _load_ood_documents(config: Config):
    """Wczytuje produkty z innej kategorii (Kitchen) jako OOD corpus."""
    logger.info("Pobieranie OOD corpus (Kitchen) z HuggingFace...")
    from datasets import load_dataset
    from shared.document_loader import _is_valid, _to_document

    dataset = load_dataset(
        "McAuley-Lab/Amazon-Reviews-2023",
        "raw_meta_Kitchen",
        split="full",
        trust_remote_code=True,
    )

    docs = []
    for product in dataset:
        if not _is_valid(product, min_ratings=50):
            continue
        docs.append(_to_document(product))
        if len(docs) >= 100:
            break

    logger.info(f"Wczytano {len(docs)} OOD dokumentów (Kitchen)")
    return docs


def _save_qa(pairs: list[dict], path: Path) -> None:
    with path.open("w") as f:
        for pair in pairs:
            f.write(json.dumps(pair) + "\n")


def load_qa_dataset(path: Path) -> list[dict]:
    """Helper do wczytywania QA dataset w eksperymentach."""
    if not path.exists():
        raise FileNotFoundError(f"{path} nie istnieje. Uruchom: python data/generate_qa_dataset.py")
    with path.open() as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    main()
