import hashlib
import json
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Literal

import tiktoken

from shared.config import Config
from shared.types import Chunk, Document

logger = logging.getLogger(__name__)

ChunkStrategy = Literal["fixed", "semantic", "sentence", "propositional", "late"]

_TOKENIZER = tiktoken.get_encoding("cl100k_base")

_PROPOSITIONAL_PROMPT = """Extract all atomic factual propositions from the product description below.
Each proposition must:
1. Be a single, self-contained sentence
2. Include the product name or "this product" explicitly — no pronouns like "it" or "they"
3. Express exactly one fact
4. Be directly supported by the text

Return only the propositions, one per line. No numbering, no explanations.

Product description:
{text}"""


def chunk(
    documents: list[Document],
    strategy: ChunkStrategy = "fixed",
    config: Config | None = None,
    **kwargs,
) -> list[Chunk]:
    """
    Główny entry point — zwraca listę Chunk dla wszystkich dokumentów.
    kwargs przekazywane są do konkretnej strategii.
    """
    chunks, _ = chunk_with_cost(documents, strategy, config, **kwargs)
    return chunks


def chunk_with_cost(
    documents: list[Document],
    strategy: ChunkStrategy = "fixed",
    config: Config | None = None,
    **kwargs,
) -> tuple[list[Chunk], float]:
    """
    Like chunk(), but also returns the API cost of building the chunks (USD).

    For propositional chunking the cost is the cost of generating the propositions,
    reported even when they are served from cache — it is a property of the
    strategy, not of whether this particular run happened to pay for it.
    """
    config = config or Config.load()

    per_doc_chunkers = {
        "fixed": _fixed_chunker,
        "semantic": _semantic_chunker,
        "sentence": _sentence_chunker,
    }

    if strategy == "propositional":
        all_chunks, cost = _propositional_chunk_all(documents, config)
    elif strategy == "late":
        all_chunks, cost = _late_chunk_all(documents, config, **kwargs)
    elif strategy in per_doc_chunkers:
        all_chunks = []
        for doc in documents:
            all_chunks.extend(per_doc_chunkers[strategy](doc, config=config, **kwargs))
        cost = 0.0
    else:
        raise ValueError(f"Nieznana strategia: {strategy}. Dostępne: {[*per_doc_chunkers, 'propositional', 'late']}")

    logger.info(f"Strategia '{strategy}': {len(all_chunks)} chunków z {len(documents)} dokumentów")
    return all_chunks, cost


# ── Fixed-size ────────────────────────────────────────────────────────────────

def _fixed_chunker(
    doc: Document,
    chunk_size: int = 512,
    overlap: float = 0.0,
    config: Config | None = None,
    **_,
) -> list[Chunk]:
    tokens = _TOKENIZER.encode(doc.text)
    overlap_tokens = int(chunk_size * overlap)
    step = chunk_size - overlap_tokens

    chunks = []
    for i, start in enumerate(range(0, len(tokens), step)):
        token_slice = tokens[start : start + chunk_size]
        if len(token_slice) < 20:  # pomijamy zbyt krótkie ogony
            break
        text = _TOKENIZER.decode(token_slice)
        chunks.append(_make_chunk(doc, i, text, {"strategy": "fixed", "chunk_size": chunk_size, "overlap": overlap}))

    return chunks


# ── Semantic ──────────────────────────────────────────────────────────────────

def _semantic_chunker(doc: Document, config: Config | None = None, **_) -> list[Chunk]:
    config = config or Config.load()
    config.require_openai()

    from langchain_experimental.text_splitter import SemanticChunker
    from langchain_openai import OpenAIEmbeddings

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=config.openai_api_key,
    )
    splitter = SemanticChunker(embeddings, breakpoint_threshold_type="percentile")
    texts = splitter.split_text(doc.text)

    return [
        _make_chunk(doc, i, text, {"strategy": "semantic"})
        for i, text in enumerate(texts)
        if text.strip()
    ]


# ── Propositional ─────────────────────────────────────────────────────────────

_PROPOSITIONS_CACHE_DIR = Path("data/processed")


def _propositional_chunk_all(documents: list[Document], config: Config) -> tuple[list[Chunk], float]:
    """
    Rozbija dokumenty na atomowe zdania-fakty przez LLM.

    Results are cached per document in JSONL and appended as soon as each call
    returns, so an interrupted run resumes instead of starting over. The cache key
    includes the prompt and the text, so editing either invalidates stale entries.
    """
    config.require_openai()
    from openai import OpenAI

    from shared.cost_calculator import llm_cost

    model = config.chunking_llm_model
    cache_path = _PROPOSITIONS_CACHE_DIR / f"propositions_{model.replace('/', '_')}.jsonl"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    cache: dict[str, dict] = {}
    if cache_path.exists():
        with cache_path.open() as f:
            for line in f:
                if line.strip():
                    entry = json.loads(line)
                    cache[entry["key"]] = entry

    keys = {doc.id: _proposition_cache_key(doc.text) for doc in documents}
    missing = [doc for doc in documents if keys[doc.id] not in cache]
    logger.info(
        f"Propositional [{model}]: {len(documents) - len(missing)} z cache, "
        f"{len(missing)} do wygenerowania ({config.chunking_max_workers} wątków)"
    )

    if missing:
        client = OpenAI(api_key=config.openai_api_key)
        lock = threading.Lock()

        def generate(doc: Document) -> dict:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": _PROPOSITIONAL_PROMPT.format(text=doc.text)}],
                temperature=0.0,
            )
            raw = response.choices[0].message.content or ""
            return {
                "key": keys[doc.id],
                "doc_id": doc.id,
                "propositions": [line.strip() for line in raw.splitlines() if line.strip()],
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens,
            }

        t0 = time.perf_counter()
        failed = 0
        with cache_path.open("a") as f, ThreadPoolExecutor(max_workers=config.chunking_max_workers) as pool:
            futures = {pool.submit(generate, doc): doc for doc in missing}
            for done, future in enumerate(as_completed(futures), start=1):
                try:
                    entry = future.result()
                except Exception as e:
                    failed += 1
                    logger.warning(f"Propositional: dokument {futures[future].id} nie powiódł się: {e}")
                    continue
                with lock:
                    cache[entry["key"]] = entry
                    f.write(json.dumps(entry) + "\n")
                    f.flush()
                if done % 50 == 0 or done == len(missing):
                    logger.info(f"Propositional: {done}/{len(missing)} ({time.perf_counter() - t0:.0f}s)")

        if failed:
            # A partial index would make the strategy look worse than it is
            raise RuntimeError(
                f"Propositional: {failed} dokumentów bez propozycji — uruchom ponownie, gotowe wyniki są w cache"
            )

    chunks: list[Chunk] = []
    cost = 0.0
    for doc in documents:
        entry = cache[keys[doc.id]]
        cost += llm_cost(model, entry["input_tokens"], entry["output_tokens"])
        chunks.extend(
            _make_chunk(doc, i, prop, {"strategy": "propositional"})
            for i, prop in enumerate(entry["propositions"])
        )

    logger.info(f"Propositional: koszt generowania propozycji ${cost:.4f}")
    return chunks, cost


def _proposition_cache_key(text: str) -> str:
    return hashlib.sha256((_PROPOSITIONAL_PROMPT + "\x00" + text).encode()).hexdigest()


# ── Late Chunking ─────────────────────────────────────────────────────────────

def _group_sentences(sentences: list[str], chunk_size: int) -> list[list[int]]:
    """Greedy grouping of consecutive sentences into chunks of at most chunk_size tokens."""
    groups: list[list[int]] = []
    current: list[int] = []
    current_tokens = 0
    for i, sentence in enumerate(sentences):
        token_count = count_tokens(sentence)
        if current and current_tokens + token_count > chunk_size:
            groups.append(current)
            current, current_tokens = [], 0
        current.append(i)
        current_tokens += token_count
    if current:
        groups.append(current)
    return groups


def _sentence_chunker(doc: Document, chunk_size: int = 512, config: Config | None = None, **_) -> list[Chunk]:
    """
    Naive control for late chunking: identical sentence-aligned boundaries, but each
    chunk is embedded on its own later. Comparing against this isolates the effect
    of contextual (late) embedding from the effect of where chunks are cut.
    """
    sentences = _split_into_sentences(doc.text)
    return [
        _make_chunk(doc, i, " ".join(sentences[j] for j in group), {"strategy": "sentence", "chunk_size": chunk_size})
        for i, group in enumerate(_group_sentences(sentences, chunk_size))
    ]


def _late_chunk_all(
    documents: list[Document],
    config: Config,
    chunk_size: int = 512,
    **_,
) -> tuple[list[Chunk], float]:
    """
    Late chunking: cały dokument przechodzi przez model naraz (Jina, late_chunking=True),
    więc embedding każdego zdania „widzi” kontekst całego dokumentu. Zdania łączymy
    w chunki (te same granice co _sentence_chunker), a ich embeddingi uśredniamy.

    Chunks come back with .embedding set — they must be indexed as-is and queried
    with the same model (config.late_chunking_embedding_model), never re-embedded.
    The returned cost is the Jina embedding cost, i.e. this strategy's indexing cost.
    """
    if not config.jina_api_key:
        raise ValueError("Late chunking wymaga JINA_API_KEY")

    import numpy as np

    from shared.cost_calculator import embedding_cost
    from shared.embedders import jina_embed_request

    model = config.late_chunking_embedding_model

    def process(doc: Document) -> tuple[list[Chunk], int]:
        sentences = _split_into_sentences(doc.text)
        if not sentences:
            return [], 0
        data = jina_embed_request(
            config.jina_api_key, model, sentences, task="retrieval.passage", late_chunking=True
        )
        sentence_embeddings = [item["embedding"] for item in sorted(data["data"], key=lambda x: x["index"])]
        if len(sentence_embeddings) != len(sentences):
            raise RuntimeError(f"Jina zwróciła {len(sentence_embeddings)} embeddingów dla {len(sentences)} zdań")

        chunks: list[Chunk] = []
        for i, group in enumerate(_group_sentences(sentences, chunk_size)):
            c = _make_chunk(
                doc, i, " ".join(sentences[j] for j in group),
                {"strategy": "late", "chunk_size": chunk_size, "embedding_model": model},
            )
            c.embedding = np.mean([sentence_embeddings[j] for j in group], axis=0).tolist()
            chunks.append(c)
        return chunks, data.get("usage", {}).get("total_tokens", 0)

    results: dict[str, list[Chunk]] = {}
    total_tokens = 0
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=config.jina_max_workers) as pool:
        futures = {pool.submit(process, doc): doc for doc in documents}
        for done, future in enumerate(as_completed(futures), start=1):
            doc_chunks, tokens = future.result()  # any failure aborts: a partial index is not comparable
            results[futures[future].id] = doc_chunks
            total_tokens += tokens
            if done % 100 == 0 or done == len(documents):
                logger.info(f"Late chunking: {done}/{len(documents)} ({time.perf_counter() - t0:.0f}s)")

    all_chunks = [c for doc in documents for c in results[doc.id]]
    cost = embedding_cost(model, total_tokens)
    logger.info(f"Late chunking [{model}]: {total_tokens} tokenów, koszt ${cost:.4f}")
    return all_chunks, cost


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_chunk(doc: Document, index: int, text: str, extra_meta: dict) -> Chunk:
    return Chunk(
        id=f"{doc.id}_chunk_{index}",
        doc_id=doc.id,
        text=text,
        chunk_index=index,
        metadata={**doc.metadata, **extra_meta},
    )


def _split_into_sentences(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


def count_tokens(text: str) -> int:
    return len(_TOKENIZER.encode(text))
