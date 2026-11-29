from fastapi.testclient import TestClient

from serving.app import create_app
from src import config


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] and body["circuit_state"] == "closed"


def test_predict_contract(client, sample_request):
    r = client.post("/predict", json=sample_request)
    assert r.status_code == 200
    b = r.json()
    assert b["transaction_id"] == sample_request["transaction_id"]
    assert 0.0 <= b["fraud_probability"] <= 1.0
    assert b["decision"] in {"ALLOW", "REVIEW", "BLOCK"}
    assert b["scoring_source"] == "model"
    assert "X-Request-ID" in r.headers


def test_high_risk_example_is_blocked(client, sample_request):
    assert client.post("/predict", json=sample_request).json()["decision"] == "BLOCK"


def test_validation_error_shape(client, sample_request):
    r = client.post("/predict", json={**sample_request, "amount": -5})
    assert r.status_code == 422
    b = r.json()
    assert b["error"] == "validation_error" and b["details"][0]["field"] == "amount"
    assert b["request_id"]


def test_malformed_json(client):
    r = client.post("/predict", content="{oops", headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_unseen_category_and_missing_values_warn(client, sample_request):
    payload = {**sample_request, "merchant_category": "crypto_exchange", "distance_from_home_km": None}
    b = client.post("/predict", json=payload).json()
    assert any(w.startswith("unseen_category") for w in b["warnings"])
    assert any(w.startswith("missing:distance") for w in b["warnings"])


def test_batch_endpoint_and_limits(client, sample_request):
    txs = [{**sample_request, "transaction_id": f"T{i}"} for i in range(5)]
    r = client.post("/predict/batch", json={"transactions": txs})
    assert r.status_code == 200 and r.json()["n"] == 5
    big = [{**sample_request, "transaction_id": f"T{i}"} for i in range(1001)]
    assert client.post("/predict/batch", json={"transactions": big}).status_code == 413
    assert client.post("/predict/batch", json={"transactions": []}).status_code == 422


def test_batch_matches_single(client, sample_request):
    single = client.post("/predict", json=sample_request).json()["fraud_probability"]
    batch = client.post("/predict/batch", json={"transactions": [sample_request]}).json()
    assert batch["predictions"][0]["fraud_probability"] == single


def test_metrics_endpoint(client, sample_request):
    client.post("/predict", json=sample_request)
    m = client.get("/metrics").json()
    assert m["counters"]["predictions"] >= 1 and m["latency_ms"]["p50"] > 0


def test_fallback_when_model_fails(monkeypatch, sample_request):
    monkeypatch.setenv("SIMULATE_MODEL_FAILURE", "1")
    with TestClient(create_app()) as c:
        b = c.post("/predict", json=sample_request).json()
        assert b["scoring_source"] == "fallback_rule"
        assert b["decision"] in {"ALLOW", "REVIEW"}          # degraded mode never auto-blocks
        for _ in range(5):
            c.post("/predict", json=sample_request)
        assert c.get("/health").json()["circuit_state"] == "open"


def test_degraded_start_without_artifacts(sample_request):
    with TestClient(create_app(artifact_dir=config.ROOT / "nope")) as c:
        assert c.get("/health").json()["status"] == "degraded"
        assert c.post("/predict", json=sample_request).json()["scoring_source"] == "fallback_rule"
