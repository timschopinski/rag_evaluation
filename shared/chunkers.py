import logging
import re
import time
from typing import Literal

import tiktoken

from shared.config import Config
from shared.types import Chunk, Document

logger = logging.getLogger(__name__)

ChunkStrategy = Literal["fixed", "semantic", "propositional", "late"]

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
    config = config or Config.load()

    chunkers = {
        "fixed": _fixed_chunker,
        "semantic": _semantic_chunker,
        "propositional": _propositional_chunker,
        "late": _late_chunker,
    }

    if strategy not in chunkers:
        raise ValueError(f"Nieznana strategia: {strategy}. Dostępne: {list(chunkers)}")

    all_chunks: list[Chunk] = []
    for doc in documents:
        doc_chunks = chunkers[strategy](doc, config=config, **kwargs)
        all_chunks.extend(doc_chunks)

    logger.info(f"Strategia '{strategy}': {len(all_chunks)} chunków z {len(documents)} dokumentów")
    return all_chunks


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

def _propositional_chunker(doc: Document, config: Config | None = None, **_) -> list[Chunk]:
    """
    Rozbija dokument na atomowe zdania-fakty przez LLM.
    Drogi i wolny (~200× vs fixed), ale najwyższa precision. Używaj na małych korpusach.
    """
    config = config or Config.load()
    config.require_openai()

    from openai import OpenAI

    client = OpenAI(api_key=config.openai_api_key)
    prompt = _PROPOSITIONAL_PROMPT.format(text=doc.text[:3000])  # limit żeby nie przekroczyć kontekstu

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )

    raw = response.choices[0].message.content or ""
    propositions = [line.strip() for line in raw.splitlines() if line.strip()]

    return [
        _make_chunk(doc, i, prop, {"strategy": "propositional"})
        for i, prop in enumerate(propositions)
    ]


# ── Late Chunking ─────────────────────────────────────────────────────────────

def _late_chunker(
    doc: Document,
    chunk_size: int = 512,
    overlap: float = 0.0,
    config: Config | None = None,
    **_,
) -> list[Chunk]:
    """
    Late chunking: najpierw embedduje cały dokument używając Jina API (late_chunking=True),
    które zwraca embeddingi na poziomie zdań zachowując pełny kontekst dokumentu.
    Następnie łączy zdania w chunki zadanego rozmiaru.

    Wymaga JINA_API_KEY. Fallback do fixed-size jeśli klucz niedostępny.
    """
    config = config or Config.load()

    if not config.jina_api_key:
        logger.warning("JINA_API_KEY nie ustawiony — late chunking fallback do fixed-size")
        return _fixed_chunker(doc, chunk_size=chunk_size, overlap=overlap)

    import requests

    sentences = _split_into_sentences(doc.text)
    if not sentences:
        return _fixed_chunker(doc, chunk_size=chunk_size, overlap=overlap)

    response = requests.post(
        "https://api.jina.ai/v1/embeddings",
        headers={
            "Authorization": f"Bearer {config.jina_api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": "jina-embeddings-v3",
            "input": sentences,
            "task": "retrieval.passage",
            "late_chunking": True,
        },
        timeout=60,
    )
    response.raise_for_status()
    sentence_embeddings = [item["embedding"] for item in response.json()["data"]]

    # Łączymy zdania w chunki wg limitu tokenów, embeddingi poolujemy przez mean
    chunks = []
    chunk_idx = 0
    i = 0
    while i < len(sentences):
        buffer_sentences = []
        buffer_tokens = 0
        buffer_embeddings = []

        while i < len(sentences):
            token_count = len(_TOKENIZER.encode(sentences[i]))
            if buffer_tokens + token_count > chunk_size and buffer_sentences:
                break
            buffer_sentences.append(sentences[i])
            buffer_tokens += token_count
            buffer_embeddings.append(sentence_embeddings[i])
            i += 1

        text = " ".join(buffer_sentences)
        # Mean pooling embedów zdań w chunku
        import numpy as np
        pooled = list(np.mean(buffer_embeddings, axis=0))

        c = _make_chunk(doc, chunk_idx, text, {"strategy": "late", "chunk_size": chunk_size})
        c.embedding = pooled
        chunks.append(c)
        chunk_idx += 1

    return chunks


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
