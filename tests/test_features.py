import numpy as np
import pandas as pd
import pytest

from fraud.features import MODEL_FEATURES, build_features


def test_feature_order_and_log_amount(synthetic_df):
    X = build_features(synthetic_df.head(5))
    assert list(X.columns) == MODEL_FEATURES
    np.testing.assert_allclose(X["log_amount"], np.log1p(synthetic_df["Amount"].head(5)))


def test_missing_column_raises(synthetic_df):
    with pytest.raises(ValueError, match="V3"):
        build_features(synthetic_df.drop(columns="V3"))


def test_negative_amount_clipped():
    row = {f"V{i}": 0.0 for i in range(1, 29)} | {"Amount": -5.0}
    assert build_features(pd.DataFrame([row]))["log_amount"].iloc[0] == 0.0
