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

    # MLflow — file store is refused by MLflow 3.x, hence SQLite
    mlflow_tracking_uri: str = "sqlite:///results/mlflow.db"
    mlflow_artifact_root: str = "results/mlflow/artifacts"
    # Supplementary measurements (Dec 2026: ood_partial_050, E4.2 q_0044). results/mlflow.db
    # was last migrated by a newer MLflow (alembic revision a8f7c2d654e9) than the project venv
    # has (3.17.2), which refuses to open it; upgrading mlflow in the venv could move other
    # pinned dependencies, so supplements are tracked in a separate store instead
    supplement_mlflow_tracking_uri: str = "sqlite:///results/mlflow_supplement.db"
    supplement_mlflow_artifact_root: str = "results/mlflow_supplement/artifacts"

    # Paths
    data_dir: Path = Path("data")
    results_dir: Path = Path("results")

    # Experiment defaults — NIE ZMIENIAĆ między RQ (patrz CLAUDE.md)
    # Fixed by RQ2: best ranking (MRR@10 +0.046 vs 3-small) and the only significant
    # RAGAS gain (context precision +0.045), free; on par with 3-large (docs/RQ2_embeddings.md)
    default_embedding_model: str = "BAAI/bge-m3"
    # RQ1 ran before RQ2 picked the embedder; pinned so RQ1 stays reproducible
    rq1_embedding_model: str = "text-embedding-3-small"
    default_llm_model: str = "gpt-4o-mini"
    # Fixed by RQ1: 1024 had marginally better context precision but equal answer
    # quality at +37% per-query cost; overlap did not help (docs/RQ1_chunking.md)
    default_chunk_size: int = 512
    default_chunk_overlap: float = 0.0
    default_top_k: int = 5

    # Propositional chunking — an index-building cost, so it belongs to the chunking strategy
    chunking_llm_model: str = "gpt-4o-mini"
    chunking_max_workers: int = 8
    # Late chunking needs a long-context embedder; RQ1 compares it against naive
    # chunking on this same model so that only the chunking method differs
    late_chunking_embedding_model: str = "jina-embeddings-v3"
    jina_max_workers: int = 2  # Jina rate-limits hard (429 already at 5 parallel requests)
    # "mps" aborts the process on macOS < 15 with torch 2.15 (MPSNDArray selector missing);
    # CPU is slower but identical numerically, and keeps latency comparable across machines
    local_embedding_device: str = "cpu"

    # RQ3 — retrieval strategies. Candidate depth is shared by every fusion variant so
    # that alpha / fusion method is the only thing that differs between them
    hybrid_candidate_k: int = 50
    rrf_k: int = 60  # Cormack et al. 2009; the value used by Elasticsearch / Qdrant RRF
    # E3.3 reranks the hybrid list; alpha follows the doc default until E3.2 picks one
    rerank_base_alpha: float = 0.5
    rerank_candidate_k: int = 20
    hyde_llm_model: str = "gpt-4o-mini"
    # Fixed by RQ3: no hybrid, reranker or HyDE variant beat plain vector search after
    # Holm correction (docs/RQ3_search_strategies.md)
    default_retrieval_strategy: str = "vector"

    # RQ4 — E4.3 compares LLMs at one top-k; doc default until E4.1 picks the best k
    rq4_llm_top_k: int = 5
    # "off": thinking disabled on Claude models that allow it (see shared/llm_client.py);
    # "default": each model's own default (adaptive thinking on Claude 5.5)
    claude_thinking: str = "off"
    answer_judge_max_workers: int = 8

    # RQ5 — OOD question set (data/generate_ood_dataset.py)
    ood_generation_model: str = "gpt-4o-mini"
    # Fixed by RQ4: k = 3 is the knee of quality vs cost (docs/RQ4_topk_llm.md)
    rq5_top_k: int = 3
    # The RQ3 configurations compared on OOD questions: best hybrid alpha (E3.2) and a
    # reranker from the top of E3.3. bge-reranker-v2-m3 ties Jina v2 there (MRR@10 0.940
    # vs 0.943, within judge-free retrieval noise) and runs locally, so the run does not
    # depend on an API balance
    rq5_hybrid_alpha: float = 0.7
    rq5_reranker_model: str = "BAAI/bge-reranker-v2-m3"
    # E5.3 gate: threshold = the score that keeps this share of in-scope questions
    rq5_gate_in_scope_pass_rate: float = 0.95
    # RQ6: one-off indexing cost (chunking LLM + document embeddings) is spread over this
    # many queries when it is added to the per-query cost
    rq6_amortized_queries: int = 10_000

    # RAGAS judge — kept fixed across all RQs so that scores stay comparable
    # even when the system's own LLM / embedding model is the variable under test
    eval_llm_model: str = "gpt-4o-mini"
    eval_embedding_model: str = "text-embedding-3-small"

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
            mlflow_tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "sqlite:///results/mlflow.db"),
            mlflow_artifact_root=os.getenv("MLFLOW_ARTIFACT_ROOT", "results/mlflow/artifacts"),
            default_embedding_model=os.getenv("DEFAULT_EMBEDDING_MODEL", "BAAI/bge-m3"),
            rq1_embedding_model=os.getenv("RQ1_EMBEDDING_MODEL", "text-embedding-3-small"),
            default_llm_model=os.getenv("DEFAULT_LLM_MODEL", "gpt-4o-mini"),
            default_chunk_size=int(os.getenv("DEFAULT_CHUNK_SIZE", "512")),
            default_chunk_overlap=float(os.getenv("DEFAULT_CHUNK_OVERLAP", "0.0")),
            default_top_k=int(os.getenv("DEFAULT_TOP_K", "5")),
            chunking_llm_model=os.getenv("CHUNKING_LLM_MODEL", "gpt-4o-mini"),
            chunking_max_workers=int(os.getenv("CHUNKING_MAX_WORKERS", "8")),
            late_chunking_embedding_model=os.getenv("LATE_CHUNKING_EMBEDDING_MODEL", "jina-embeddings-v3"),
            jina_max_workers=int(os.getenv("JINA_MAX_WORKERS", "2")),
            local_embedding_device=os.getenv("LOCAL_EMBEDDING_DEVICE", "cpu"),
            hybrid_candidate_k=int(os.getenv("HYBRID_CANDIDATE_K", "50")),
            rrf_k=int(os.getenv("RRF_K", "60")),
            rerank_base_alpha=float(os.getenv("RERANK_BASE_ALPHA", "0.5")),
            rerank_candidate_k=int(os.getenv("RERANK_CANDIDATE_K", "20")),
            hyde_llm_model=os.getenv("HYDE_LLM_MODEL", "gpt-4o-mini"),
            default_retrieval_strategy=os.getenv("DEFAULT_RETRIEVAL_STRATEGY", "vector"),
            rq4_llm_top_k=int(os.getenv("RQ4_LLM_TOP_K", "5")),
            claude_thinking=os.getenv("CLAUDE_THINKING", "off"),
            answer_judge_max_workers=int(os.getenv("ANSWER_JUDGE_MAX_WORKERS", "8")),
            ood_generation_model=os.getenv("OOD_GENERATION_MODEL", "gpt-4o-mini"),
            rq5_top_k=int(os.getenv("RQ5_TOP_K", "3")),
            rq5_hybrid_alpha=float(os.getenv("RQ5_HYBRID_ALPHA", "0.7")),
            rq5_reranker_model=os.getenv("RQ5_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"),
            rq5_gate_in_scope_pass_rate=float(os.getenv("RQ5_GATE_IN_SCOPE_PASS_RATE", "0.95")),
            rq6_amortized_queries=int(os.getenv("RQ6_AMORTIZED_QUERIES", "10000")),
            eval_llm_model=os.getenv("EVAL_LLM_MODEL", "gpt-4o-mini"),
            eval_embedding_model=os.getenv("EVAL_EMBEDDING_MODEL", "text-embedding-3-small"),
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

    def require_jina(self) -> None:
        if not self.jina_api_key:
            raise ValueError("JINA_API_KEY not set in .env")

    def require_voyage(self) -> None:
        if not self.voyage_api_key:
            raise ValueError("VOYAGE_API_KEY not set in .env")
