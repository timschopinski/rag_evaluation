import numpy as np
import pytest

from shared.stats import compare_paired, paired_bootstrap_ci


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
