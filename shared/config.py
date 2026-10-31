from dataclasses import dataclass
from pathlib import Path
import os

from dotenv import load_dotenv


@dataclass
class Config:
    # API Keys
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    cohere_api_key: str = ""
    voyage_api_key: str = ""
    jina_api_key: str = ""

    # Qdrant
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "rag_evaluation"

    # MLflow
    mlflow_tracking_uri: str = "./results/mlflow"

    # Paths
    data_dir: Path = Path("data")
    results_dir: Path = Path("results")

    # Experiment defaults — NIE ZMIENIAĆ między RQ (patrz CLAUDE.md)
    default_embedding_model: str = "text-embedding-3-small"
    default_llm_model: str = "gpt-4o-mini"
    default_chunk_size: int = 512
    default_chunk_overlap: float = 0.1
    default_top_k: int = 5

    @classmethod
    def load(cls) -> "Config":
        load_dotenv()
        return cls(
            openai_api_key=os.getenv("OPENAI_API_KEY", ""),
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", ""),
            cohere_api_key=os.getenv("COHERE_API_KEY", ""),
            voyage_api_key=os.getenv("VOYAGE_API_KEY", ""),
            jina_api_key=os.getenv("JINA_API_KEY", ""),
            qdrant_host=os.getenv("QDRANT_HOST", "localhost"),
            qdrant_port=int(os.getenv("QDRANT_PORT", "6333")),
            qdrant_collection=os.getenv("QDRANT_COLLECTION", "rag_evaluation"),
            mlflow_tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "./results/mlflow"),
            default_embedding_model=os.getenv("DEFAULT_EMBEDDING_MODEL", "text-embedding-3-small"),
            default_llm_model=os.getenv("DEFAULT_LLM_MODEL", "gpt-4o-mini"),
            default_chunk_size=int(os.getenv("DEFAULT_CHUNK_SIZE", "512")),
            default_chunk_overlap=float(os.getenv("DEFAULT_CHUNK_OVERLAP", "0.1")),
            default_top_k=int(os.getenv("DEFAULT_TOP_K", "5")),
        )

    def require_openai(self) -> None:
        if not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY not set in .env")

    def require_anthropic(self) -> None:
        if not self.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY not set in .env")

    def require_cohere(self) -> None:
        if not self.cohere_api_key:
            raise ValueError("COHERE_API_KEY not set in .env")

    def require_voyage(self) -> None:
        if not self.voyage_api_key:
            raise ValueError("VOYAGE_API_KEY not set in .env")
