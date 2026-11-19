"""
E5.3 confidence gate: refuse without calling the LLM when retrieval is not confident.

The threshold is a quantile of the top-1 score on in-scope questions, so it is set by
how many answerable questions the gate may block, not by looking at OOD questions. It
is fitted on a calibration half and the other half shows whether the pass rate holds.
"""

from collections.abc import Iterable

import numpy as np

from shared.types import RetrievalResult

# In-scope question ids are assigned in random product order, so the first half is a random half
CALIBRATION_FRACTION = 0.5


def calibration_ids(question_ids: Iterable[str]) -> list[str]:
    ids = sorted(question_ids)
    return ids[: int(len(ids) * CALIBRATION_FRACTION)]


def calibrate_threshold(in_scope_top1: np.ndarray, pass_rate: float) -> float:
    """The score that pass_rate of in-scope questions reach or exceed."""
    scores = np.asarray(in_scope_top1, dtype=float)
    scores = scores[~np.isnan(scores)]
    if scores.size == 0:
        raise ValueError("Brak wyników top-1 do kalibracji progu")
    return float(np.quantile(scores, 1.0 - pass_rate))


def score_gate(results: list[RetrievalResult], threshold: float) -> bool:
    return bool(results) and results[0].score >= threshold
