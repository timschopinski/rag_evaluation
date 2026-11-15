import logging
import uuid
from typing import Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    VectorParams,
    Filter,
    FieldCondition,
    MatchValue,
    ScoredPoint,
)

from shared.types import Chunk, RetrievalResult

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(self, host: str = "localhost", port: int = 6333):
        self._client = QdrantClient(host=host, port=port)

    def create_collection(self, collection_name: str, vector_size: int, recreate: bool = False) -> None:
        existing = [c.name for c in self._client.get_collections().collections]
        if collection_name in existing:
            if recreate:
                self._client.delete_collection(collection_name)
                logger.info(f"Usunięto kolekcję: {collection_name}")
            else:
                logger.info(f"Kolekcja '{collection_name}' już istnieje — pomijam tworzenie")
                return

        self._client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        logger.info(f"Utworzono kolekcję '{collection_name}' (dims={vector_size})")

    def index(
        self,
        chunks: list[Chunk],
        embeddings: list[list[float]],
        collection_name: str,
        batch_size: int = 256,
    ) -> None:
        """Indeksuje chunki wraz z embeddingami w Qdrant."""
        if len(chunks) != len(embeddings):
            raise ValueError(f"Niezgodność: {len(chunks)} chunków vs {len(embeddings)} embeddingów")

        points = [
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.id)),
                vector=embedding,
                payload={
                    "chunk_id": chunk.id,
                    "doc_id": chunk.doc_id,
                    "text": chunk.text,
                    "chunk_index": chunk.chunk_index,
                    **chunk.metadata,
                },
            )
            for chunk, embedding in zip(chunks, embeddings)
        ]

        for i in range(0, len(points), batch_size):
            self._client.upsert(collection_name=collection_name, points=points[i : i + batch_size])

        logger.info(f"Zaindeksowano {len(points)} chunków w '{collection_name}'")

    def search(
        self,
        query_embedding: list[float],
        collection_name: str,
        top_k: int = 5,
        doc_id_filter: Optional[str] = None,
    ) -> list[RetrievalResult]:
        """Wyszukiwanie wektorowe — zwraca top_k najbliższych chunków."""
        query_filter = None
        if doc_id_filter:
            query_filter = Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id_filter))]
            )

        # qdrant-client >= 1.13 removed .search(); query_points() is the replacement
        results: list[ScoredPoint] = self._client.query_points(
            collection_name=collection_name,
            query=query_embedding,
            limit=top_k,
            query_filter=query_filter,
        ).points

        return [_scored_point_to_result(r, rank=i + 1) for i, r in enumerate(results)]

    def collection_exists(self, collection_name: str) -> bool:
        return collection_name in [c.name for c in self._client.get_collections().collections]

    def count(self, collection_name: str) -> int:
        return self._client.count(collection_name=collection_name).count

    def vector_size(self, collection_name: str) -> int:
        vectors = self._client.get_collection(collection_name).config.params.vectors
        return vectors.size


def _scored_point_to_result(point: ScoredPoint, rank: int) -> RetrievalResult:
    payload = point.payload or {}
    chunk = Chunk(
        id=payload.get("chunk_id", str(point.id)),
        doc_id=payload.get("doc_id", ""),
        text=payload.get("text", ""),
        chunk_index=payload.get("chunk_index", 0),
        metadata={k: v for k, v in payload.items() if k not in {"chunk_id", "doc_id", "text", "chunk_index"}},
    )
    return RetrievalResult(chunk=chunk, score=float(point.score), rank=rank)
