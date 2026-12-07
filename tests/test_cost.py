import numpy as np

from fraud.cost import CostModel, best_threshold, total_cost

CM = CostModel(review_cost=5, false_alarm_cost=15, min_fraud_loss=25)


def test_total_cost_by_hand():
    y = np.array([1, 1, 0, 0])
    flagged = np.array([1, 0, 1, 0])
    amount = np.array([100.0, 10.0, 50.0, 70.0])
    # TP: review 5; FN: max(10, 25)=25; FP: 5 + 15 = 20; TN: 0
    assert total_cost(y, flagged, amount, CM) == 5 + 25 + 20


def test_best_threshold_separates_perfect_scores():
    y = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    amount = np.full(5, 500.0)
    t, cost = best_threshold(y, scores, amount, CM)
    assert 0.3 < t <= 0.8
    assert cost == 2 * CM.review_cost


def test_cheap_frauds_are_not_worth_reviewing():
    # Frauds worth less than a false alarm: with noisy scores the cheapest policy flags nothing.
    y = np.array([1, 0, 0, 0, 1, 0])
    scores = np.array([0.9, 0.85, 0.8, 0.7, 0.2, 0.1])
    amount = np.full(6, 1.0)
    t, cost = best_threshold(y, scores, amount, CostModel(5, 100, 0))
    assert t > 0.9 and cost == 2.0
