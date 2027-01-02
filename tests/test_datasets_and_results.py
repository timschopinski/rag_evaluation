"""
Integrity checks on the committed datasets and results (December 2026 supplements included).

These read the files in data/ and results/, so they fail when a dataset or a result file is
edited by hand, when a merge drops or duplicates a question, or when a result that the
supplements must not touch (RQ1–RQ3, E4.1, E4.3, E5.1) changes.
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from experiments.rq5_robustness.run_experiment import type_breakdown
from shared.results_io import load_final_results
from shared.results_merge import recompute_metrics, reproduction_errors

ROOT = Path(__file__).resolve().parents[1]
QA = ROOT / "data" / "qa_dataset"
RESULTS = ROOT / "results"
CHECKSUMS = RESULTS / "supplement_2026-12" / "checksums_before.json"

OOD_COUNTS = {"other_category": 100, "near": 50, "far": 50, "partial": 50, "counterfactual": 50}
EXPECTED = {"other_category": "refuse", "near": "refuse", "far": "refuse", "partial": "partial_answer",
            "counterfactual": "correct_premise"}
OOD_FIELDS = {"question_id", "question", "ood_type", "expected_behavior", "source_product_id", "source_product_title",
              "reference_answer", "answerable_part", "missing_part", "false_premise", "topic", "is_out_of_scope"}
IN_SCOPE_FIELDS = {"question_id", "question", "ground_truth_answer", "source_product_id", "source_product_title",
                   "question_type", "is_out_of_scope"}

RQ5_OOD_RUNS = {"e5_2": ["rq5-ood-vector", "rq5-ood-bm25", "rq5-ood-hybrid", "rq5-ood-hybrid-rerank"],
                "e5_3": ["rq5-prompt-no-refusal-ood", "rq5-prompt-gate-ood"]}
RQ5_INSCOPE_RUNS = {"e5_1": ["rq5-inscope-vector", "rq5-inscope-bm25", "rq5-inscope-hybrid", "rq5-inscope-hybrid-rerank"],
                    "e5_3": ["rq5-prompt-no-refusal-inscope", "rq5-prompt-gate-inscope"]}
LITM_RUNS = [f"rq4-litm-position-{p}" for p in (1, 3, 5, 8, 10)]


def _jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f]


@pytest.fixture(scope="module")
def ood() -> list[dict]:
    return _jsonl(QA / "ood_qa.jsonl")


@pytest.fixture(scope="module")
def in_scope() -> list[dict]:
    return _jsonl(QA / "in_scope_qa.jsonl")


@pytest.fixture(scope="module")
def corpus_ids() -> set[str]:
    return {p["id"] for p in _jsonl(ROOT / "data" / "raw" / "electronics_products.jsonl")}


# ── Datasets ─────────────────────────────────────────────────────────────────

def test_set_sizes_and_ood_type_distribution(ood, in_scope, corpus_ids):
    assert len(corpus_ids) == 800
    assert len(in_scope) == 300
    assert len(ood) == 300
    assert Counter(q["ood_type"] for q in ood) == OOD_COUNTS


# Exact repeats present since the datasets were generated (documented as a limitation, kept unchanged
# so that results stay comparable). The in-scope pair asks about two different products; the four
# OOD pairs come from the original out_of_scope_qa.jsonl.
KNOWN_DUPLICATES = {
    "in_scope": {("q_0016", "q_0053")},
    "ood": {("ood_other_category_000", "ood_other_category_040"), ("ood_other_category_008", "ood_other_category_087"),
            ("ood_other_category_028", "ood_other_category_063"), ("ood_other_category_030", "ood_other_category_061")},
}


def _duplicate_pairs(rows: list[dict]) -> set[tuple[str, ...]]:
    by_text: dict[str, list[str]] = {}
    for q in rows:
        by_text.setdefault(q["question"].strip().lower(), []).append(q["question_id"])
    return {tuple(sorted(ids)) for ids in by_text.values() if len(ids) > 1}


def test_ids_unique_and_no_new_duplicate_questions(ood, in_scope):
    for name, rows in (("ood", ood), ("in_scope", in_scope)):
        assert len({q["question_id"] for q in rows}) == len(rows)
        assert _duplicate_pairs(rows) == KNOWN_DUPLICATES[name]
    assert not {q["question_id"] for q in ood} & {q["question_id"] for q in in_scope}
    assert not {q["question"].strip().lower() for q in ood} & {q["question"].strip().lower() for q in in_scope}


def test_schema(ood, in_scope):
    for q in ood:
        assert set(q) == OOD_FIELDS, q["question_id"]
        assert q["expected_behavior"] == EXPECTED[q["ood_type"]]
        assert q["question_id"].startswith(f"ood_{q['ood_type']}_") and q["is_out_of_scope"] is True
        if q["ood_type"] == "partial":
            assert q["answerable_part"] and q["missing_part"] and q["reference_answer"]
        if q["ood_type"] == "counterfactual":
            assert q["false_premise"] and q["reference_answer"]
        if q["ood_type"] in ("partial", "counterfactual", "near"):
            assert q["source_product_id"]
    for q in in_scope:
        assert set(q) == IN_SCOPE_FIELDS and q["ground_truth_answer"] and q["is_out_of_scope"] is False


def test_product_overlap_rules(ood, in_scope, corpus_ids):
    in_scope_products = {q["source_product_id"] for q in in_scope}
    assert in_scope_products <= corpus_ids
    by_type = {t: [q["source_product_id"] for q in ood if q["ood_type"] == t] for t in ("partial", "counterfactual", "near")}
    for t in ("partial", "counterfactual"):
        # Corpus products no in-scope question is about, each used once
        assert set(by_type[t]) <= corpus_ids and not set(by_type[t]) & in_scope_products
        assert len(set(by_type[t])) == len(by_type[t])
    assert not set(by_type["partial"]) & set(by_type["counterfactual"])
    assert not set(by_type["near"]) & corpus_ids


def test_supplementary_partial_question(ood):
    """ood_partial_050 was added after generation; the other 299 lines are the original file."""
    new = next(q for q in ood if q["question_id"] == "ood_partial_050")
    assert new["source_product_id"] == "B091J57SWN"
    assert "ood_partial_047" not in {q["question_id"] for q in ood}
    lines = (QA / "ood_qa.jsonl").read_text().splitlines()
    original = "\n".join(line for line in lines if '"ood_partial_050"' not in line) + "\n"
    expected = json.loads(CHECKSUMS.read_text())["ood_qa_before_sha256"]
    assert hashlib.sha256(original.encode()).hexdigest() == expected
    log = json.loads((QA / "ood_partial_supplement_log.json").read_text())
    assert log["attempts"][0]["outcome"] == "accepted" and log["resume_position"] == 63


# ── Per-query completeness and aggregation ───────────────────────────────────

def _pq(stage: str, run: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / stage / "per_query" / f"{run}.csv")


@pytest.mark.parametrize("stage,run", [(s, r) for s, runs in RQ5_OOD_RUNS.items() for r in runs])
def test_rq5_ood_runs_cover_the_ood_set(stage, run, ood):
    pq = _pq(f"rq5_robustness/{stage}", run)
    assert len(pq) == 300 and pq["question_id"].is_unique
    assert set(pq["question_id"]) == {q["question_id"] for q in ood}
    judge = [c for c in pq if c.startswith("judge_")]
    assert len(judge) == 4 and not pq[judge].isna().any().any()
    assert (pq.set_index("question_id")["ood_type"] == pd.Series({q["question_id"]: q["ood_type"] for q in ood})).all()


@pytest.mark.parametrize("stage,run", [(s, r) for s, runs in RQ5_INSCOPE_RUNS.items() for r in runs])
def test_rq5_inscope_runs_cover_the_inscope_set(stage, run, in_scope):
    pq = _pq(f"rq5_robustness/{stage}", run)
    assert set(pq["question_id"]) == {q["question_id"] for q in in_scope} and len(pq) == 300


def test_litm_positions_share_the_same_300_questions(in_scope):
    ids = [set(_pq("rq4_topk_llm/e4_2", r)["question_id"]) for r in LITM_RUNS]
    assert all(i == ids[0] for i in ids) and ids[0] == {q["question_id"] for q in in_scope}
    for r in LITM_RUNS:
        pq = _pq("rq4_topk_llm/e4_2", r)
        assert len(pq) == 300 and not pq["answer_correctness"].isna().any()
        # q_0044 is in the controlled context only: its natural retrieval missed the product
        assert pq.set_index("question_id").loc["q_0044", "recall@10"] == 0


def _qa_by_id() -> dict:
    return {q["question_id"]: q for f in ("in_scope_qa.jsonl", "ood_qa.jsonl") for q in _jsonl(QA / f)}


@pytest.mark.parametrize("stage,run", [*[(f"rq5_robustness/{s}", r) for s, runs in RQ5_OOD_RUNS.items() for r in runs],
                                       *[("rq4_topk_llm/e4_2", r) for r in LITM_RUNS]])
def test_final_results_row_matches_its_per_query_file(stage, run):
    """results.csv (what notebooks and docs read) must follow from the per-query rows."""
    row = load_final_results(RESULTS / stage).set_index("run_name").loc[run].to_dict()
    row["run_name"] = run
    pq = _pq(stage, run)
    qa = _qa_by_id()
    extra = (lambda d: type_breakdown(d.to_dict("records"), qa)) if stage.startswith("rq5") else None
    assert row["eval_pairs"] == 300 and row["eval_sample"] == 300
    assert reproduction_errors(recompute_metrics(pq, row, None, extra), row) == {}


def test_merged_runs_keep_the_original_rows():
    for stage, tag in [("rq5_robustness/e5_2", "2026-12-30_ood_partial_050"),
                       ("rq5_robustness/e5_3", "2026-12-30_ood_partial_050"),
                       ("rq4_topk_llm/e4_2", "2026-12-30_q_0044")]:
        for path in (RESULTS / stage / "archive" / tag / "per_query").glob("*.csv"):
            old = pd.read_csv(path).set_index("question_id")
            new = pd.read_csv(RESULTS / stage / "per_query" / path.name).set_index("question_id")
            assert len(new) == len(old) + 1
            pd.testing.assert_frame_equal(new.loc[old.index, old.columns], old)


def test_unrelated_results_and_archives_unchanged():
    manifest = json.loads(CHECKSUMS.read_text())
    files = {**manifest["unchanged"], **manifest["archived_originals"]}
    changed = [p for p, h in files.items() if hashlib.sha256((ROOT / p).read_bytes()).hexdigest() != h]
    assert changed == []


# ── Corpus statistics ────────────────────────────────────────────────────────

def test_corpus_statistics_match_the_index():
    stats = json.loads((RESULTS / "corpus" / "corpus_stats.json").read_text())
    f = stats["fixed_512"]
    assert stats["products"] == 800 and stats["store"]["unique_raw"] == 662
    assert f["chunks_total"] == 1128 == json.loads((RESULTS / "rq3_search" / "index_meta.json").read_text()) \
        ["rq3_bge_m3_d44e256dce"]["num_chunks"]
    assert sum(f["chunks_per_product"].values()) == 800
    assert sum(int(k) * v for k, v in f["chunks_per_product"].items()) == f["chunks_total"]
    assert f["one_chunk"] - f["fits_512_tokens"] == f["one_chunk_after_dropping_tail"] == 25
    assert stats["tokens"]["mean"] == pytest.approx(500.56375) and stats["tokens"]["median"] == 452.5


# ── Documentation matches the result files ───────────────────────────────────

def _row(doc: str, label: str) -> list[str]:
    """Cells of the single markdown table row whose first cell is `label` (bold allowed)."""
    rows = [line for line in (ROOT / doc).read_text().splitlines()
            if line.startswith("|") and line.split("|")[1].strip().strip("*") == label]
    assert len(rows) == 1, (doc, label, rows)
    return [c.strip().strip("*") for c in rows[0].split("|")[2:-1]]


def _mean(stage: str, run: str, col: str) -> float:
    return float(_pq(stage, run)[col].mean())


def test_rq4_e42_tables_match_results():
    expected = [f"{_mean('rq4_topk_llm/e4_2', r, 'answer_correctness'):.3f}" for r in LITM_RUNS]
    assert _row("docs/RQ4_topk_llm.md", "Answer correctness")[:5] == expected
    assert _row("docs/PRZEWODNIK.md", "Correctness") == expected
    refusals = [str(int(_pq("rq4_topk_llm/e4_2", r)["refusal"].sum())) for r in LITM_RUNS]
    assert _row("docs/RQ4_topk_llm.md", "Odmowy (z 300)") == refusals
    assert _row("docs/PRZEWODNIK.md", "Odmowy (z 300)") == refusals
    for label, col in (("Faithfulness", "faithfulness"), ("Answer relevance", "answer_relevance")):
        cells = [line for line in (ROOT / "docs/RQ4_topk_llm.md").read_text().split("### E4.2")[1].splitlines()
                 if line.startswith(f"| {label} |")][0].split("|")[2:-1]
        assert [c.strip() for c in cells] == [f"{_mean('rq4_topk_llm/e4_2', r, col):.3f}" for r in LITM_RUNS]


def test_rq5_tables_match_results():
    runs = RQ5_OOD_RUNS["e5_2"]
    expected = [f"{_mean('rq5_robustness/e5_2', r, 'judge_behavior_correct'):.3f}" for r in runs]
    assert _row("docs/RQ5_robustness.md", "razem") == expected
    e53 = {"bez instrukcji odmowy": ("e5_3", "rq5-prompt-no-refusal-ood"),
           "z instrukcją odmowy": ("e5_2", "rq5-ood-vector"),
           "instrukcja + bramka (próg 0.626)": ("e5_3", "rq5-prompt-gate-ood")}
    for label, (stage, run) in e53.items():
        cells = _row("docs/RQ5_robustness.md", label)
        assert cells[2] == f"{_mean(f'rq5_robustness/{stage}', run, 'judge_behavior_correct'):.3f}"
        assert cells[3] == f"{100 * _mean(f'rq5_robustness/{stage}', run, 'judge_unsupported_claims'):.1f}%"


def test_ood_counts_in_docs_match_dataset(ood):
    partial = sum(q["ood_type"] == "partial" for q in ood)
    assert _row("docs/RQ5_robustness.md", "`partial`")[0] == str(partial)
    assert _row("docs/PRZEWODNIK.md", "`partial`")[0] == str(partial)


def test_corpus_numbers_in_docs_match_statistics():
    stats = json.loads((RESULTS / "corpus" / "corpus_stats.json").read_text())
    per = stats["fixed_512"]["chunks_per_product"]
    assert _row("docs/dataset.md", "Produkty") == [str(v) for v in per.values()]
    assert _row("docs/dataset.md", "512")[0] == str(stats["fits_whole"]["512"]["count"])
    assert _row("docs/dataset.md", "**brak opisu**".strip("*"))[0] == str(stats["sections"]["no_description"])
