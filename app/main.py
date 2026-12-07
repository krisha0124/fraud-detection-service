import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.schemas import BatchRequest, BatchResult, ScoreResult, Transaction
from fraud.drift import DriftMonitor
from fraud.features import RAW_FEATURES
from fraud.model import MODELS_DIR, FraudModel

log = logging.getLogger("fraud-api")
Explain = Literal["flagged", "always", "never"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not hasattr(app.state, "model"):
        app.state.model = FraudModel.load(Path(os.environ.get("MODEL_DIR", MODELS_DIR)))
    model: FraudModel = app.state.model
    app.state.drift = DriftMonitor(
        model.metadata["drift_reference"],
        window=int(os.environ.get("DRIFT_WINDOW", 2000)),
        min_samples=int(os.environ.get("DRIFT_MIN_SAMPLES", 200)),
    )
    log.info("loaded %s v%s, threshold=%.3f", model.metadata["model_name"],
             model.metadata["model_version"], model.threshold)
    yield


app = FastAPI(title="Fraud Scoring Service", version="1.0.0", lifespan=lifespan,
              description="Real-time credit card fraud scoring with SHAP explanations and drift monitoring")

STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def ui() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


def _score(request: Request, txs: list[Transaction], explain: Explain, top_k: int = 3) -> list[ScoreResult]:
    model: FraudModel = request.app.state.model
    raw = pd.DataFrame([t.model_dump(include=set(RAW_FEATURES)) for t in txs])[RAW_FEATURES]
    X, probs = model.score(raw)
    request.app.state.drift.observe(X, probs)

    flagged = probs >= model.threshold
    to_explain = [i for i in range(len(txs)) if explain == "always" or (explain == "flagged" and flagged[i])]
    reasons: dict[int, list] = {}
    if to_explain:
        explained = model.explainer.top_reasons(X.iloc[to_explain], raw.iloc[to_explain], k=top_k)
        reasons = dict(zip(to_explain, explained))

    return [
        ScoreResult(
            transaction_id=t.transaction_id,
            fraud_probability=round(float(probs[i]), 6),
            threshold=model.threshold,
            decision="flag" if flagged[i] else "approve",
            reasons=reasons.get(i),
        )
        for i, t in enumerate(txs)
    ]


@app.get("/health")
def health(request: Request) -> dict:
    return {"status": "ok", "model_loaded": hasattr(request.app.state, "model")}


@app.get("/model")
def model_info(request: Request) -> dict:
    m = request.app.state.model.metadata
    keys = ("model_name", "model_version", "trained_at", "threshold", "cost_model", "data", "test", "comparison")
    return {k: m[k] for k in keys if k in m}


@app.post("/score", response_model=ScoreResult)
def score(tx: Transaction, request: Request,
          explain: Explain = Query("flagged", description="when to attach SHAP reasons"),
          top_k: int = Query(3, ge=1, le=10, description="number of SHAP reasons")) -> ScoreResult:
    return _score(request, [tx], explain, top_k)[0]


@app.post("/score/batch", response_model=BatchResult)
def score_batch(body: BatchRequest, request: Request, explain: Explain = Query("flagged"),
                top_k: int = Query(3, ge=1, le=10)) -> BatchResult:
    results = _score(request, body.transactions, explain, top_k)
    return BatchResult(results=results, flagged=sum(r.decision == "flag" for r in results))


@app.get("/drift")
def drift(request: Request) -> dict:
    return request.app.state.drift.report()


@app.post("/drift/reset", status_code=204)
def drift_reset(request: Request) -> None:
    """Clear the monitoring window, e.g. after a retrain or a known traffic change."""
    request.app.state.drift.reset()
