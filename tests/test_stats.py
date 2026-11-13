import numpy as np
import pytest

import pandas as pd

from shared.stats import compare_paired, holm_adjust, paired_bootstrap_ci, significance_table


def test_identical_scores_are_not_significant():
    a = np.array([0.5, 0.8, 1.0, 0.0, 0.7])
    result = compare_paired(a, a.copy())
    assert result.diff == 0.0
    assert not result.significant
    assert np.isnan(result.p_value)


def test_clear_improvement_is_significant():
    rng = np.random.default_rng(0)
    a = rng.uniform(0.3, 0.6, size=200)
    b = a + 0.2
    result = compare_paired(a, b)
    assert result.diff == pytest.approx(0.2)
    assert result.ci_low > 0
    assert result.significant
    assert result.p_value < 0.001


def test_nan_drops_whole_pair():
    a = np.array([0.1, np.nan, 0.5, 0.9])
    b = np.array([0.2, 0.4, np.nan, 1.0])
    result = compare_paired(a, b)
    assert result.n == 2
    assert result.mean_a == pytest.approx(0.5)
    assert result.mean_b == pytest.approx(0.6)


def test_bootstrap_is_reproducible_with_seed():
    rng = np.random.default_rng(1)
    a, b = rng.random(50), rng.random(50)
    assert paired_bootstrap_ci(a, b, seed=7) == paired_bootstrap_ci(a, b, seed=7)


def test_unpaired_shapes_raise():
    with pytest.raises(ValueError):
        compare_paired(np.zeros(3), np.zeros(4))


def test_holm_matches_hand_computation():
    # sorted p: 0.01*3=0.03, 0.02*2=0.04, 0.04*1 -> max(0.04, 0.04)
    adjusted = holm_adjust(np.array([0.04, 0.01, 0.02]))
    assert adjusted == pytest.approx([0.04, 0.03, 0.04])


def test_holm_ignores_nan_and_caps_at_one():
    adjusted = holm_adjust(np.array([np.nan, 0.6, 0.01]))
    assert np.isnan(adjusted[0])
    assert adjusted[1:] == pytest.approx([0.6, 0.02])
    assert holm_adjust(np.array([0.9, 0.8]))[0] == 1.0


def test_significance_table_pairs_on_common_questions_and_adjusts():
    a = pd.DataFrame({"m": [0.1, 0.2, 0.3, 0.4]}, index=["q1", "q2", "q3", "q4"])
    b = pd.DataFrame({"m": [0.9, 0.8, 0.7]}, index=["q3", "q2", "q1"])
    table = significance_table({"a": a, "b": b}, [("a", "b"), ("b", "a")], ["m", "missing"])
    assert list(table["n"]) == [3, 3]
    assert table.loc[0, "diff"] == pytest.approx(0.6)
    assert table["p_holm"].tolist() == pytest.approx(holm_adjust(table["p"].to_numpy()).tolist())
