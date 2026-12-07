import numpy as np

from fraud.model import FraudModel


def test_selects_model_with_best_validation_pr_auc(trained):
    _, meta = trained
    best = max(meta["comparison"], key=lambda n: meta["comparison"][n]["validation"]["pr_auc"])
    assert meta["model_name"] == best
    assert set(meta["comparison"]) == {"logistic_regression", "random_forest", "xgboost"}


def test_beats_random_and_cost_baseline(trained):
    _, meta = trained
    test = meta["test"]
    assert test["pr_auc"] > 5 * meta["data"]["fraud_rate"]["test"]
    assert test["cost_optimal"]["business_cost"] < test["baseline_flag_nothing"]["business_cost"]
    assert 0.0 <= meta["threshold"] <= 1.0


def test_chronological_split_sizes(trained, synthetic_df):
    _, meta = trained
    rows = meta["data"]["rows"]
    assert sum(rows.values()) == len(synthetic_df)
    assert rows["train"] == int(0.6 * len(synthetic_df))


def test_save_load_roundtrip(trained, synthetic_df, tmp_path):
    model, _ = trained
    model.save(tmp_path)
    loaded = FraudModel.load(tmp_path)
    raw = synthetic_df.drop(columns="Class").head(50)
    np.testing.assert_allclose(model.score(raw)[1], loaded.score(raw)[1])
    assert loaded.threshold == model.threshold


def test_shap_reasons(trained, synthetic_df):
    model, _ = trained
    frauds = synthetic_df[synthetic_df.Class == 1].drop(columns="Class").head(5)
    X, _ = model.score(frauds)
    reasons = model.explainer.top_reasons(X, frauds, k=3)
    assert all(len(r) == 3 for r in reasons)
    # The injected fraud signal should dominate the explanations.
    top = {r[0]["feature"] for r in reasons}
    assert top <= {"V14", "V10", "V4"}
