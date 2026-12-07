"""Feature definitions shared by training and serving, so both use exactly the same transforms."""
import numpy as np
import pandas as pd

PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
RAW_FEATURES = PCA_FEATURES + ["Amount"]
MODEL_FEATURES = PCA_FEATURES + ["log_amount"]
TARGET = "Class"


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Raw transaction columns -> model feature matrix (column order fixed)."""
    missing = [c for c in RAW_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    out = df[PCA_FEATURES].astype("float64").copy()
    out["log_amount"] = np.log1p(df["Amount"].astype("float64").clip(lower=0))
    return out[MODEL_FEATURES]
