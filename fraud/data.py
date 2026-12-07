"""Loading and splitting the credit card fraud dataset.

Source: "Credit Card Fraud Detection" (ULB Machine Learning Group / Worldline),
284,807 European card transactions from September 2013, 492 of them fraud.
Features V1-V28 are PCA components (the originals are confidential); Amount is
the transaction amount. Downloaded from OpenML (data_id=1597) on first use.
A Kaggle ``creditcard.csv`` dropped into ``data/`` works too.
"""
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from fraud.features import RAW_FEATURES, TARGET

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CSV_PATH = DATA_DIR / "creditcard.csv"
OPENML_ID = 1597


def load_dataset(path: Path = CSV_PATH) -> pd.DataFrame:
    if not path.exists():
        from sklearn.datasets import fetch_openml

        print(f"downloading dataset from OpenML (id={OPENML_ID}) ...")
        frame = fetch_openml(data_id=OPENML_ID, as_frame=True, parser="auto").frame
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
    df = pd.read_csv(path)
    df[TARGET] = df[TARGET].astype(str).str.strip("'\"").astype(int)
    return df[RAW_FEATURES + [TARGET]]


@dataclass
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def time_split(df: pd.DataFrame, train_frac: float = 0.6, val_frac: float = 0.2) -> Split:
    """Chronological split (rows are in time order in the source data).

    Training on the past and evaluating on the future avoids the optimistic
    leakage of a random split and mirrors how a deployed model is used.
    """
    n = len(df)
    a, b = int(n * train_frac), int(n * (train_frac + val_frac))
    return Split(train=df.iloc[:a].reset_index(drop=True),
                 val=df.iloc[a:b].reset_index(drop=True),
                 test=df.iloc[b:].reset_index(drop=True))
