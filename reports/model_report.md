# Model report

Generated 2026-12-07T16:28:28+00:00. Chosen model: **xgboost** (highest validation PR-AUC).

Data: ULB credit card fraud dataset (OpenML 1597), chronological 60/20/20 split,
rows {'train': 170884, 'validation': 56961, 'test': 56962}, fraud rate {'train': 0.00211, 'validation': 0.001, 'test': 0.00132}.

## Model comparison (PR-AUC is the selection metric)

| Model | Val PR-AUC | Val ROC-AUC | Test PR-AUC | Test ROC-AUC | Train s |
|---|---|---|---|---|---|
| logistic_regression | 0.7554 | 0.9692 | 0.7461 | 0.9818 | 0.6 |
| random_forest | 0.7679 | 0.9646 | 0.8164 | 0.9506 | 31.4 |
| xgboost | 0.7766 | 0.9816 | 0.7678 | 0.9818 | 4.2 |

## Test set at different operating points

Cost model: {'review_cost': 5.0, 'false_alarm_cost': 15.0, 'min_fraud_loss': 25.0}. The threshold was chosen on the validation set only.

| Operating point | Threshold | Precision | Recall | TP | FP | FN | Accuracy | Business cost |
|---|---|---|---|---|---|---|---|---|
| Cost-optimal threshold | 0.882 | 0.887 | 0.733 | 55 | 7 | 20 | 99.9530% | $4,292 |
| Default 0.5 | 0.5 | 0.147 | 0.840 | 63 | 365 | 12 | 99.3380% | $10,109 |
| No model (approve all) | 0.5 | 0.000 | 0.000 | 0 | 0 | 75 | 99.8680% | $8,803 |

Note how "approve everything" already scores 99.87% accuracy while catching
zero fraud. That is why accuracy is not used to compare models.
