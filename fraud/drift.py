"""Data-drift monitoring with the Population Stability Index (PSI).

At training time we store, per feature, decile bin edges and the share of
training rows in each bin. At serving time a rolling window of incoming
transactions is binned the same way and compared:

    PSI = sum((actual% - expected%) * ln(actual% / expected%))

Common rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 major shift.
"""
from collections import deque
from threading import Lock

import numpy as np
import pandas as pd

EPS = 1e-4
MODERATE, MAJOR = 0.1, 0.25


def build_reference(X: pd.DataFrame, scores: np.ndarray | None = None, n_bins: int = 10) -> dict:
    ref: dict[str, dict] = {}
    cols = {c: X[c].to_numpy(dtype=float) for c in X.columns}
    if scores is not None:
        cols["model_score"] = np.asarray(scores, dtype=float)
    for name, values in cols.items():
        edges = np.unique(np.quantile(values, np.linspace(0, 1, n_bins + 1)[1:-1]))
        expected = _proportions(values, edges)
        ref[name] = {"edges": edges.tolist(), "expected": expected.tolist()}
    return ref


def _proportions(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(edges, values, side="right")
    counts = np.bincount(idx, minlength=len(edges) + 1).astype(float)
    return counts / max(len(values), 1)


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e = np.clip(np.asarray(expected, dtype=float), EPS, None)
    a = np.clip(np.asarray(actual, dtype=float), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def level(value: float) -> str:
    return "major" if value > MAJOR else "moderate" if value > MODERATE else "stable"


class DriftMonitor:
    """Thread-safe rolling window of recent feature vectors (and scores)."""

    def __init__(self, reference: dict, window: int = 2000, min_samples: int = 200):
        self.reference = reference
        self.min_samples = min_samples
        self._rows: deque[dict[str, float]] = deque(maxlen=window)
        self._lock = Lock()

    def reset(self) -> None:
        with self._lock:
            self._rows.clear()

    def observe(self, features: pd.DataFrame, scores: np.ndarray | None = None) -> None:
        records = features.to_dict(orient="records")
        if scores is not None:
            for r, s in zip(records, scores):
                r["model_score"] = float(s)
        with self._lock:
            self._rows.extend(records)

    def report(self) -> dict:
        with self._lock:
            rows = list(self._rows)
        n = len(rows)
        if n < self.min_samples:
            return {"status": "insufficient_data", "samples": n, "min_samples": self.min_samples, "features": {}}
        frame = pd.DataFrame(rows)
        features = {}
        for name, ref in self.reference.items():
            if name not in frame:
                continue
            actual = _proportions(frame[name].to_numpy(dtype=float), np.asarray(ref["edges"]))
            value = psi(ref["expected"], actual)
            features[name] = {"psi": round(value, 4), "level": level(value)}
        drifted = sorted((k for k, v in features.items() if v["level"] != "stable"),
                         key=lambda k: -features[k]["psi"])
        worst = max((v["psi"] for v in features.values()), default=0.0)
        return {"status": level(worst), "samples": n, "drifted_features": drifted, "features": features}
