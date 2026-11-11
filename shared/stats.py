"""
Paired significance tests for comparing two configurations on the same questions.

Every RQ evaluates all configurations on the identical QA sample, so the per-question
scores are paired. Comparing only the means (as results.csv does) ignores that pairing
and cannot tell a real 2 pp difference from judge noise.
"""

from dataclasses import dataclass

import numpy as np
from scipy.stats import wilcoxon


@dataclass
class PairedComparison:
    n: int                # pairs where both scores are present
    mean_a: float
    mean_b: float
    diff: float           # mean_b - mean_a
    ci_low: float
    ci_high: float
    p_value: float        # two-sided Wilcoxon signed-rank; NaN when undefined

    @property
    def significant(self) -> bool:
        # The bootstrap CI is the primary criterion: Wilcoxon on bounded RAGAS scores
        # with many ties (0/1 recall) is conservative, so the two can disagree slightly
        return not (self.ci_low <= 0.0 <= self.ci_high)


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile CI of mean(b - a), resampling questions (not scores) to keep pairs intact."""
    diffs = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    if diffs.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diffs.size, size=(n_resamples, diffs.size))
    boot_means = diffs[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(boot_means, [alpha, 1.0 - alpha])
    return float(low), float(high)


def compare_paired(
    a: np.ndarray,
    b: np.ndarray,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 42,
) -> PairedComparison:
    """NaN in either score (failed RAGAS sample) drops the whole pair, not just one side."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"Wyniki muszą być sparowane: {a.shape} vs {b.shape}")
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]

    ci_low, ci_high = paired_bootstrap_ci(a, b, n_resamples, confidence, seed)
    diffs = b - a
    # wilcoxon raises when every difference is zero
    p_value = float(wilcoxon(a, b).pvalue) if np.any(diffs != 0) else float("nan")

    return PairedComparison(
        n=int(a.size),
        mean_a=float(a.mean()) if a.size else float("nan"),
        mean_b=float(b.mean()) if b.size else float("nan"),
        diff=float(diffs.mean()) if diffs.size else float("nan"),
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=p_value,
    )
