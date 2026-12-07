# Real-Time Fraud Detection Service with Explainability

This project is an end-to-end credit card fraud model:

1. Train and compare three classifiers on a highly imbalanced dataset.
2. Choose the decision threshold that minimises **business cost** rather than one that maximises accuracy.
3. Serve the model as a Dockerized FastAPI endpoint. Every flagged transaction comes back with its top **SHAP** reasons, and a **data-drift** monitor watches incoming traffic.

```
POST /score ─► pydantic validation ─► feature transform ─► XGBoost ─► cost-optimal threshold ─► flag / approve
                                                                │                                   │
                                                                └─► drift window (PSI) ◄────────────┴─► SHAP top-3 reasons
```

## Dashboard

`docker compose up --build`, then open `http://localhost:8000/`. It has four tabs:

| Tab | What you can do |
|---|---|
| **Score a transaction** | Load a real legitimate or fraudulent transaction from the held-out data (or edit any field) and score it. You get the decision, the fraud probability against the cost-optimal threshold, and a chart of the SHAP contributions that pushed the score up or down. |
| **Live monitor** | Stream sample transactions through `/score/batch` at 5–60 per second. Watch the decision feed, frauds caught, false alarms, recall and precision update live, and click any flagged row to see why it was flagged. You can also inject an amount shift to trigger drift. |
| **Data drift** | The PSI of every feature against the training data, with the moderate (0.1) and major (0.25) levels marked. It refreshes automatically while traffic flows. |
| **Model** | Test metrics, business cost compared with the default 0.5 threshold and with having no model, the three-model comparison, and the training data and cost assumptions. |

![Scoring a fraudulent transaction, with its SHAP reasons](docs/screenshots/score.png)

![Live monitor streaming in-distribution traffic](docs/screenshots/monitor.png)

<p>
  <img src="docs/screenshots/drift.png" width="49%" alt="Feature drift (PSI) after streaming traffic">
  <img src="docs/screenshots/model.png" width="49%" alt="Model metrics, business cost and model comparison">
</p>

The sample transactions in `app/static/samples.json` come from `scripts/make_samples.py`: 300 rows from the training period and 300 from the held-out test period, with fraud oversampled to 10% so it shows up in a short demo. The dashboard says so on screen. Frauds from the training period were seen during training, so recall on the *Training period* stream is optimistic. Use the *Held-out period* stream for an honest view. That stream also shows the real time-of-day drift described below.

The UI is plain HTML, CSS and JavaScript in `app/static/` with no build step. Charts are small dependency-free SVG.

## Results

Results come from a chronological 60/20/20 split of the 284,807-transaction ULB dataset, which has a 0.17% fraud rate. The full numbers are in [`reports/model_report.md`](reports/model_report.md).

| Model | Validation PR-AUC | Test PR-AUC | Test ROC-AUC |
|---|---|---|---|
| Logistic regression (balanced) | 0.755 | 0.746 | 0.982 |
| Random forest (balanced subsample) | 0.768 | 0.816 | 0.951 |
| **XGBoost** (`scale_pos_weight`) | **0.777** | 0.768 | 0.982 |

XGBoost is selected because it has the highest **validation** PR-AUC. The test set has only 75 frauds, so test PR-AUC is noisy: the random forest's higher test score is a reminder of that, not a reason to switch after looking at test data.

Test-set results for the chosen model at three operating points:

| Operating point | Precision | Recall | False alarms | Missed frauds | Accuracy | Business cost |
|---|---|---|---|---|---|---|
| **Cost-optimal threshold (0.882)** | 0.887 | 0.733 | 7 | 20 | 99.95% | **$4,292** |
| Default threshold 0.5 | 0.147 | 0.840 | 365 | 12 | 99.34% | $10,109 |
| No model (approve everything) | n/a | 0 | 0 | 75 | 99.87% | $8,803 |

- "Approve everything" scores 99.87% accuracy and catches no fraud. That is why models are compared on **precision-recall AUC** and accuracy is ignored.
- The default 0.5 threshold catches more fraud, but it raises 365 false alarms and ends up costing *more than having no model*.
- The cost-optimal threshold, tuned on validation data only, cuts total cost by **51%** compared with no model and by **58%** compared with the 0.5 threshold.

![Precision-recall curves](reports/pr_curves.png)

## Approach

- **Data** (`fraud/data.py`): the ULB/Worldline dataset of European card transactions from September 2013. It is downloaded from OpenML on first use; a Kaggle `creditcard.csv` placed in `data/` also works. Features `V1`–`V28` are PCA components, because the original features are confidential, plus `Amount`. The data is split **by time**, so the model is trained on the past and evaluated on the future, as it would be used in production. A random split would be over-optimistic.
- **Imbalance:** logistic regression uses `class_weight="balanced"`, the random forest uses `balanced_subsample`, and XGBoost uses `scale_pos_weight = negatives / positives`. XGBoost early-stops on validation PR-AUC.
- **Cost-based threshold** (`fraud/cost.py`):
  - A missed fraud costs the transaction amount (a chargeback), with a $25 floor.
  - A false alarm costs a $5 analyst review plus $15 of customer friction.
  - A caught fraud still costs the $5 review.

  The threshold is chosen by sweeping a grid on the validation set. All of these costs are CLI flags, so the operating point can be re-derived when the business assumptions change:
  ```bash
  python -m fraud.train --review-cost 8 --false-alarm-cost 30 --min-fraud-loss 50
  ```
- **Explainability** (`fraud/explain.py`): SHAP `TreeExplainer` for tree models, and `LinearExplainer` on scaled inputs for logistic regression. The API returns the three features with the largest absolute SHAP values (log-odds), each with its value and direction. Because `V1`–`V28` are anonymised PCA components, the reasons are feature names such as `V14 = -4.29 (increases risk)`. On real, non-anonymised features the same code would produce human-readable reasons.
- **Drift check** (`fraud/drift.py`): at training time, decile bin edges and expected proportions are stored for every feature and for the model score. The service keeps a rolling window of recent requests and reports the Population Stability Index per feature: below 0.1 is stable, 0.1–0.25 is moderate, above 0.25 is major.

## Running it

```bash
docker compose up --build          # serves the committed model on :8000 (API_PORT=... to change)
```

```bash
curl -s localhost:8000/score -H 'content-type: application/json' -d '{
  "transaction_id": "tx-123", "V1": -2.3122, "V2": 1.952, "V3": -1.6099, "V4": 3.9979, "V5": -0.5222, "V6": -1.4265,
  "V7": -2.5374, "V8": 1.3917, "V9": -2.7701, "V10": -2.7723, "V11": 3.202, "V12": -2.8999, "V13": -0.5952,
  "V14": -4.2893, "V15": 0.3897, "V16": -1.1407, "V17": -2.8301, "V18": -0.0168, "V19": 0.417, "V20": 0.1269,
  "V21": 0.5172, "V22": -0.035, "V23": -0.4652, "V24": 0.3202, "V25": 0.0445, "V26": 0.1778, "V27": 0.2611,
  "V28": -0.1433, "Amount": 0.0 }'
```

```json
{
  "transaction_id": "tx-123",
  "fraud_probability": 0.947647,
  "threshold": 0.882,
  "decision": "flag",
  "reasons": [
    {"feature": "V14", "value": -4.2893, "contribution": 1.3637, "direction": "increases_risk"},
    {"feature": "V10", "value": -2.7723, "contribution": 0.5961, "direction": "increases_risk"},
    {"feature": "V4",  "value": 3.9979,  "contribution": 0.445,  "direction": "increases_risk"}
  ]
}
```

| Endpoint | |
|---|---|
| `GET /` | The dashboard. |
| `POST /score?explain=flagged\|always\|never&top_k=3` | Score one transaction. Reasons are attached to flagged transactions by default; `top_k` (1–10) sets how many are returned. |
| `POST /score/batch` | Up to 1,000 transactions per request. Takes the same `explain` and `top_k` parameters. |
| `GET /drift` | PSI per feature and for the model score over the recent window. |
| `POST /drift/reset` | Clear the monitoring window, for example after a retrain or a known traffic change. |
| `GET /model` | Model name, version, threshold, cost model and test metrics. |
| `GET /health`, `GET /docs` | Liveness check and OpenAPI UI. |

**Input validation:**
- All 28 PCA features and `Amount` are required.
- Values must be finite numbers within sane bounds, and `Amount` must be at least 0.
- Unknown fields are rejected.
- Invalid requests get a 422 response.

**Simulating traffic and drift** against a running service, using `scripts/replay.py`. These results were measured against the Docker container, with a 2,000-request window per scenario:

| Scenario | Command | Drift status | Highest PSI |
|---|---|---|---|
| In-distribution traffic | `--source train --n 2000` | stable | V25 = 0.009 |
| Injected shift (amounts ×5) | `--source train --n 2000 --shift-amount 5` | major, 1 feature | `log_amount` = 1.20 |
| Later time window (held-out test rows) | `--source test --n 2000` | major, 14 features | V1 = 1.68, V3 = 1.10, V28 = 0.70 |

The third row is real drift in the data, not a bug. A random sample from the training window scores a PSI below 0.01. But `V1`, `V3` and `V28` follow time of day in this dataset, and the held-out window covers different hours from most of the training data. In production this is the signal to compare against a reference for the same hour of day, or to retrain on a rolling window.

## Training locally

```bash
pip install -r requirements-dev.txt
python -m fraud.train            # about 1 minute; writes models/ and reports/
pytest                           # tests use synthetic data, no download needed
```

The tests cover:

- feature transforms
- the cost function and threshold search, checked against hand-computed cases
- PSI and the drift monitor: stable data, shifted data, the minimum-sample rule and the bounded window
- model selection and save/load round-trips
- SHAP reasons recovering the injected fraud signal
- API validation (422 cases), explain modes, batch scoring, the drift endpoint
- the committed artifact

CI runs the tests, builds the Docker image and smoke-tests the container.

## Notes and limitations

- Drift state is in process memory, so the image runs a single uvicorn worker. Scale by adding containers. Fleet-wide drift would mean sending feature logs to a shared store.
- The cost figures are illustrative assumptions, not industry numbers. Their purpose is to show how the threshold is derived.
- The model is trained once, offline. In production the drift report would be the trigger for retraining.
- Dataset: Dal Pozzolo et al., *Calibrating Probability with Undersampling for Unbalanced Classification* (2015), ULB Machine Learning Group, distributed under the Open Database License.
