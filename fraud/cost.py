"""Business-cost model used to pick the decision threshold.

* Missed fraud (false negative): the bank absorbs the transaction amount
  (chargeback), with a floor because even tiny frauds carry handling cost.
* False alarm (false positive): an analyst review plus customer friction.
* Caught fraud (true positive): still costs one review.

Defaults are illustrative and configurable from the training CLI.
"""
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class CostModel:
    review_cost: float = 5.0          # analyst time per alert
    false_alarm_cost: float = 15.0    # extra friction / churn risk on a legit customer
    min_fraud_loss: float = 25.0      # floor on the loss from a missed fraud

    def to_dict(self) -> dict:
        return asdict(self)


def total_cost(y_true: np.ndarray, flagged: np.ndarray, amount: np.ndarray, cm: CostModel) -> float:
    y_true = np.asarray(y_true).astype(bool)
    flagged = np.asarray(flagged).astype(bool)
    loss = np.maximum(np.asarray(amount, dtype=float), cm.min_fraud_loss)
    fn = y_true & ~flagged
    fp = ~y_true & flagged
    tp = y_true & flagged
    return float(loss[fn].sum() + fp.sum() * (cm.review_cost + cm.false_alarm_cost) + tp.sum() * cm.review_cost)


def best_threshold(y_true, scores, amount, cm: CostModel, grid: np.ndarray | None = None) -> tuple[float, float]:
    """Return (threshold, cost) minimising total cost over a threshold grid."""
    scores = np.asarray(scores, dtype=float)
    if grid is None:
        grid = np.unique(np.concatenate([np.linspace(0.0, 1.0, 1001), np.quantile(scores, np.linspace(0.9, 1.0, 501))]))
    best_t, best_c = 0.5, float("inf")
    for t in grid:
        c = total_cost(y_true, scores >= t, amount, cm)
        if c < best_c:
            best_t, best_c = float(t), c
    return best_t, best_c
