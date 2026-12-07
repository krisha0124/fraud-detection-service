"""The deployable model bundle: estimator + threshold + metadata + drift reference."""
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fraud.explain import Explainer
from fraud.features import MODEL_FEATURES, build_features

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


@dataclass
class FraudModel:
    estimator: object
    threshold: float
    metadata: dict
    background: pd.DataFrame

    def __post_init__(self):
        self._explainer: Explainer | None = None

    @property
    def explainer(self) -> Explainer:
        if self._explainer is None:
            self._explainer = Explainer(self.estimator, self.background)
        return self._explainer

    def score(self, raw: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        X = build_features(raw)
        return X, self.estimator.predict_proba(X)[:, 1]

    def save(self, directory: Path = MODELS_DIR) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump({"estimator": self.estimator, "threshold": self.threshold,
                     "background": self.background}, directory / "model.joblib", compress=3)
        (directory / "metadata.json").write_text(json.dumps(self.metadata, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path = MODELS_DIR) -> "FraudModel":
        bundle = joblib.load(directory / "model.joblib")
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        if metadata.get("features") != MODEL_FEATURES:
            raise ValueError("model was trained with a different feature set")
        return cls(bundle["estimator"], bundle["threshold"], metadata, bundle["background"])
