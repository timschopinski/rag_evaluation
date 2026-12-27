import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dashboard"))

from shared.classification import ConfusionMatrix, confusion_matrix

RESULTS_AVAILABLE = (ROOT / "results" / "rq5_robustness" / "e5_1" / "results.csv").exists()
needs_results = pytest.mark.skipif(not RESULTS_AVAILABLE, reason="wymaga katalogu results/")


def test_confusion_matrix_counts_each_cell():
    matrix = confusion_matrix(np.array([1, 1, 1, 0, 0]), np.array([1, 1, 0, 1, 0]))
    assert matrix == ConfusionMatrix(tp=2, fp=1, fn=1, tn=1)


def test_confusion_matrix_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        confusion_matrix(np.array([1, 0]), np.array([1]))


def test_derived_metrics():
    matrix = ConfusionMatrix(tp=8, fp=2, fn=4, tn=6)
    assert matrix.precision == pytest.approx(0.8)
    assert matrix.recall == pytest.approx(8 / 12)
    assert matrix.f1 == pytest.approx(2 * 0.8 * (8 / 12) / (0.8 + 8 / 12))
    assert matrix.false_positive_rate == pytest.approx(0.25)
    assert matrix.accuracy == pytest.approx(0.7)


def test_kappa_is_one_for_agreement_and_zero_for_chance():
    assert ConfusionMatrix(tp=5, fp=0, fn=0, tn=5).cohen_kappa == pytest.approx(1.0)
    assert ConfusionMatrix(tp=25, fp=25, fn=25, tn=25).cohen_kappa == pytest.approx(0.0)


def test_precision_is_nan_without_positive_predictions():
    assert np.isnan(ConfusionMatrix(tp=0, fp=0, fn=3, tn=3).precision)


@needs_results
def test_average_precision_matches_documented_example():
    from guide.judging import average_precision

    assert average_precision((0, 1, 1)) == pytest.approx(7 / 12)
    assert average_precision((1, 1, 0)) == pytest.approx(1.0)
    assert average_precision((0, 0, 0)) == 0.0


@needs_results
@pytest.mark.parametrize("strategy", ["vector", "bm25", "hybrid", "hybrid_rerank"])
def test_guide_matches_rq5_separation(strategy):
    from experiments.rq5_robustness.analysis_spec import separation
    from guide.classification import auroc, gate_confusion
    from guide.data import gate_threshold, strategy_runs
    from shared.config import Config

    expected = separation(*strategy_runs(strategy), Config.load().rq5_gate_in_scope_pass_rate)
    assert gate_threshold(strategy) == pytest.approx(expected["threshold"])
    assert auroc(strategy) == pytest.approx(expected["auroc"])
    assert gate_confusion(strategy, expected["threshold"]).false_positive_rate == pytest.approx(expected["fpr"])


@needs_results
def test_holm_thresholds_agree_with_adjusted_p_values():
    from guide.statistics import embedding_family

    table = embedding_family()
    passes = (table["p"] < table["holm_threshold"]).cummin()
    assert (passes == table["significant_holm"]).all()
