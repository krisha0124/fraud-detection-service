import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client(trained):
    app.state.model = trained[0]
    with TestClient(app) as c:
        yield c


def _fraud_like(tx):
    return tx | {"V14": -6.0, "V10": -4.0, "V4": 4.0}


def test_score_legit_and_fraud(client, sample_transaction):
    legit = client.post("/score", json=sample_transaction | {"transaction_id": "t1"}).json()
    assert legit["decision"] == "approve" and legit["reasons"] is None
    assert legit["transaction_id"] == "t1"

    fraud = client.post("/score", json=_fraud_like(sample_transaction)).json()
    assert fraud["decision"] == "flag"
    assert len(fraud["reasons"]) == 3
    assert fraud["reasons"][0]["direction"] == "increases_risk"


def test_explain_modes(client, sample_transaction):
    r = client.post("/score?explain=always", json=sample_transaction).json()
    assert len(r["reasons"]) == 3
    r = client.post("/score?explain=never", json=_fraud_like(sample_transaction)).json()
    assert r["reasons"] is None


@pytest.mark.parametrize("mutate", [
    lambda t: {k: v for k, v in t.items() if k != "V7"},   # missing feature
    lambda t: t | {"Amount": -1},                          # negative amount
    lambda t: t | {"V3": "abc"},                           # wrong type
    lambda t: t | {"V3": 1e9},                             # out of range
    lambda t: t | {"unexpected": 1},                       # unknown field
])
def test_input_validation(client, sample_transaction, mutate):
    assert client.post("/score", json=mutate(sample_transaction)).status_code == 422


def test_batch(client, sample_transaction):
    body = {"transactions": [sample_transaction, _fraud_like(sample_transaction)]}
    r = client.post("/score/batch", json=body).json()
    assert r["flagged"] == 1 and len(r["results"]) == 2
    assert client.post("/score/batch", json={"transactions": []}).status_code == 422


def test_drift_endpoint(client, synthetic_df):
    assert client.get("/drift").json()["status"] == "insufficient_data"
    rows = synthetic_df.drop(columns="Class").head(250).to_dict(orient="records")
    client.post("/score/batch?explain=never", json={"transactions": rows})
    report = client.get("/drift").json()
    assert report["samples"] == 250 and "V14" in report["features"]


def test_model_info(client):
    info = client.get("/model").json()
    assert info["threshold"] == app.state.model.threshold and "test" in info


def test_top_k(client, sample_transaction):
    r = client.post("/score?explain=always&top_k=6", json=sample_transaction).json()
    assert len(r["reasons"]) == 6
    contribs = [abs(x["contribution"]) for x in r["reasons"]]
    assert contribs == sorted(contribs, reverse=True)
    assert client.post("/score?top_k=0", json=sample_transaction).status_code == 422
    assert client.post("/score?top_k=11", json=sample_transaction).status_code == 422
    batch = client.post("/score/batch?explain=always&top_k=5", json={"transactions": [sample_transaction]}).json()
    assert len(batch["results"][0]["reasons"]) == 5


def test_drift_reset(client, synthetic_df):
    rows = synthetic_df.drop(columns="Class").head(250).to_dict(orient="records")
    client.post("/score/batch?explain=never", json={"transactions": rows})
    assert client.get("/drift").json()["samples"] >= 250
    assert client.post("/drift/reset").status_code == 204
    assert client.get("/drift").json() == {
        "status": "insufficient_data", "samples": 0, "min_samples": 200, "features": {}}


def test_dashboard_is_served(client):
    page = client.get("/")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    assert 'src="/static/app.js"' in page.text
    for asset in ("app.js", "ui.js", "base.css", "app.css"):
        assert client.get(f"/static/{asset}").status_code == 200
    samples = client.get("/static/samples.json").json()
    assert samples["columns"][-1] == "Class" and len(samples["columns"]) == 30
    assert all(len(row) == 30 for row in samples["train"] + samples["test"])
    assert {row[-1] for row in samples["test"]} == {0, 1}
    # the UI only sends fields the API accepts
    tx = dict(zip(samples["columns"][:-1], samples["test"][0][:-1]))
    assert client.post("/score", json=tx | {"transaction_id": "ui-1"}).status_code == 200
