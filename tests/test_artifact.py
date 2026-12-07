"""Checks on the committed model artifact (skipped if it has not been trained)."""
import pandas as pd
import pytest

from fraud.features import MODEL_FEATURES, RAW_FEATURES
from fraud.model import MODELS_DIR, FraudModel

pytestmark = pytest.mark.skipif(not (MODELS_DIR / "model.joblib").exists(), reason="no trained model")


def test_committed_model_loads_and_scores():
    model = FraudModel.load()
    assert model.metadata["features"] == MODEL_FEATURES
    assert model.threshold == model.metadata["threshold"]
    raw = pd.DataFrame([{c: 0.0 for c in RAW_FEATURES}])
    _, p = model.score(raw)
    assert 0.0 <= p[0] <= 1.0
    assert model.metadata["test"]["pr_auc"] > 0.5
