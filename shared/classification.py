from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ConfusionMatrix:
    tp: int
    fp: int
    fn: int
    tn: int

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.fn + self.tn

    @property
    def precision(self) -> float:
        return _ratio(self.tp, self.tp + self.fp)

    @property
    def recall(self) -> float:
        return _ratio(self.tp, self.tp + self.fn)

    @property
    def false_positive_rate(self) -> float:
        return _ratio(self.fp, self.fp + self.tn)

    @property
    def accuracy(self) -> float:
        return _ratio(self.tp + self.tn, self.total)

    @property
    def f1(self) -> float:
        return _ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn)

    @property
    def cohen_kappa(self) -> float:
        predicted_positive, actual_positive = self.tp + self.fp, self.tp + self.fn
        predicted_negative, actual_negative = self.fn + self.tn, self.fp + self.tn
        chance = (predicted_positive * actual_positive + predicted_negative * actual_negative) / self.total**2
        return _ratio(self.accuracy - chance, 1.0 - chance)


def confusion_matrix(actual: np.ndarray, predicted: np.ndarray) -> ConfusionMatrix:
    actual, predicted = np.asarray(actual, dtype=bool), np.asarray(predicted, dtype=bool)
    if actual.shape != predicted.shape:
        raise ValueError(f"Etykiety i predykcje muszą mieć tę samą długość: {actual.shape} vs {predicted.shape}")
    return ConfusionMatrix(
        tp=int((actual & predicted).sum()),
        fp=int((~actual & predicted).sum()),
        fn=int((actual & ~predicted).sum()),
        tn=int((~actual & ~predicted).sum()),
    )


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else float("nan")
