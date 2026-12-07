from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from fraud.features import PCA_FEATURES

_pca_fields = {name: (float, Field(ge=-1000, le=1000)) for name in PCA_FEATURES}

_TransactionBase = create_model(
    "_TransactionBase",
    __config__=ConfigDict(extra="forbid", allow_inf_nan=False),
    **_pca_fields,
)


class Transaction(_TransactionBase):
    """One card transaction. V1-V28 are the PCA features of the source dataset."""

    transaction_id: str | None = Field(default=None, max_length=64)
    Amount: float = Field(ge=0, le=1_000_000)


class Reason(BaseModel):
    feature: str
    value: float
    contribution: float = Field(description="SHAP value in log-odds; positive pushes towards fraud")
    direction: Literal["increases_risk", "decreases_risk"]


class ScoreResult(BaseModel):
    transaction_id: str | None
    fraud_probability: float
    threshold: float
    decision: Literal["flag", "approve"]
    reasons: list[Reason] | None = None


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transactions: list[Transaction] = Field(min_length=1, max_length=1000)


class BatchResult(BaseModel):
    results: list[ScoreResult]
    flagged: int
