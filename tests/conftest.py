import numpy as np
import pandas as pd
import pytest

from fraud.cost import CostModel
from fraud.features import PCA_FEATURES


def synthetic_transactions(n: int = 20000, fraud_rate: float = 0.01, seed: int = 0) -> pd.DataFrame:
    """Imbalanced data shaped like the real dataset: fraud shifts a few PCA features."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fraud_rate).astype(int)
    X = rng.normal(size=(n, len(PCA_FEATURES)))
    df = pd.DataFrame(X, columns=PCA_FEATURES)
    df.loc[y == 1, "V14"] -= 3.0
    df.loc[y == 1, "V10"] -= 2.0
    df.loc[y == 1, "V4"] += 2.0
    df["Amount"] = np.round(rng.lognormal(3.5, 1.2, size=n), 2)
    df["Class"] = y
    return df


@pytest.fixture(scope="session")
def synthetic_df():
    return synthetic_transactions()


@pytest.fixture(scope="session")
def trained(synthetic_df):
    from fraud.train import train

    model, metadata = train(synthetic_df, CostModel(), fast=True, save=False)
    return model, metadata


@pytest.fixture
def sample_transaction(synthetic_df) -> dict:
    row = synthetic_df.drop(columns="Class").iloc[0].to_dict()
    return {k: float(v) for k, v in row.items()}
