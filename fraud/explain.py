"""SHAP explanations: the top features pushing a transaction towards (or away from) fraud."""
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline


class Explainer:
    def __init__(self, model, background: pd.DataFrame):
        self.model = model
        if isinstance(model, Pipeline):  # scaler + logistic regression
            scaler, linear = model[:-1], model[-1]
            self._transform = scaler.transform
            self._explainer = shap.LinearExplainer(linear, scaler.transform(background))
        else:  # tree ensembles (XGBoost / random forest)
            self._transform = None
            self._explainer = shap.TreeExplainer(model)

    def shap_values(self, X: pd.DataFrame) -> np.ndarray:
        data = self._transform(X) if self._transform is not None else X
        values = self._explainer.shap_values(data)
        if isinstance(values, list):  # older shap: one array per class
            values = values[1]
        values = np.asarray(values)
        if values.ndim == 3:  # (n, features, classes)
            values = values[:, :, 1]
        return values

    def top_reasons(self, X: pd.DataFrame, raw: pd.DataFrame, k: int = 3) -> list[list[dict]]:
        values = self.shap_values(X)
        out = []
        for i in range(len(X)):
            order = np.argsort(-np.abs(values[i]))[:k]
            reasons = []
            for j in order:
                feature = X.columns[j]
                display = "Amount" if feature == "log_amount" else feature
                reasons.append({
                    "feature": display,
                    "value": float(raw.iloc[i][display]),
                    "contribution": round(float(values[i, j]), 4),
                    "direction": "increases_risk" if values[i, j] > 0 else "decreases_risk",
                })
            out.append(reasons)
        return out
