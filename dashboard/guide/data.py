import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.rq5_robustness.analysis_spec import INSCOPE_RUN, OOD_RUN, OUT_OF_CORPUS, prompt_run, run_slug
from experiments.rq5_robustness.gate import calibrate_threshold, calibration_ids
from shared.config import Config
from shared.document_loader import load_documents
from shared.results_io import load_per_query
from shared.types import Document

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
QA_DIR = ROOT / "data" / "qa_dataset"
CORPUS_PATH = ROOT / "data" / "raw" / "electronics_products.jsonl"

RQ2_RETRIEVAL = "rq2_embeddings/retrieval"
TOP_K_STAGE = "rq4_topk_llm/e4_1"
LLM_STAGE = "rq4_topk_llm/e4_3"


@lru_cache(maxsize=None)
def per_query(stage: str, run_name: str) -> pd.DataFrame:
    frame = load_per_query(RESULTS / stage, run_name)
    if frame is None:
        raise FileNotFoundError(f"Brak wyników per pytanie: {stage}/{run_name}")
    return frame


@lru_cache(maxsize=None)
def questions(file_name: str) -> pd.DataFrame:
    with (QA_DIR / file_name).open(encoding="utf-8") as f:
        return pd.DataFrame([json.loads(line) for line in f]).set_index("question_id")


@lru_cache(maxsize=None)
def corpus() -> list[Document]:
    return load_documents(CORPUS_PATH)


@lru_cache(maxsize=None)
def chunk_counts() -> pd.Series:
    from shared.chunkers import chunk

    config = Config.load()
    chunks = chunk(corpus(), "fixed", chunk_size=config.default_chunk_size, overlap_pct=config.default_chunk_overlap)
    return pd.Series([c.doc_id for c in chunks]).value_counts()


@lru_cache(maxsize=None)
def relevant_chunks() -> pd.Series:
    return questions("in_scope_qa.jsonl")["source_product_id"].map(chunk_counts())


def strategy_runs(strategy: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    slug = run_slug(strategy)
    return per_query("rq5_robustness/e5_1", INSCOPE_RUN(slug)), per_query("rq5_robustness/e5_2", OOD_RUN(slug))


def prompt_runs(prompt: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    if prompt == "refusal":
        return strategy_runs("vector")
    return (per_query("rq5_robustness/e5_3", prompt_run(prompt, "inscope")),
            per_query("rq5_robustness/e5_3", prompt_run(prompt, "ood")))


def out_of_corpus(ood: pd.DataFrame) -> pd.DataFrame:
    return ood[ood["ood_type"].isin(OUT_OF_CORPUS)]


def top1_labels(strategy: str) -> tuple[np.ndarray, np.ndarray]:
    in_scope, ood = strategy_runs(strategy)
    outside = out_of_corpus(ood)
    scores = np.concatenate([in_scope["top1_score"], outside["top1_score"]])
    answerable = np.concatenate([np.ones(len(in_scope), dtype=bool), np.zeros(len(outside), dtype=bool)])
    return scores, answerable


def gate_threshold(strategy: str) -> float:
    in_scope, _ = strategy_runs(strategy)
    calibration = in_scope.loc[calibration_ids(in_scope.index), "top1_score"].to_numpy()
    return calibrate_threshold(calibration, Config.load().rq5_gate_in_scope_pass_rate)
