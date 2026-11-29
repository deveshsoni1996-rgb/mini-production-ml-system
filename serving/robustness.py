"""Edge-case / robustness matrix: fires deliberately unusual payloads at the real
FastAPI app (in-process TestClient) and records how each one is handled.

    python -m serving.robustness      -> reports/robustness.json
"""
from __future__ import annotations

import json
import os

from fastapi.testclient import TestClient

from src import config

BASE = json.loads((config.DATA_DIR / "sample_request.json").read_text())
LOW = {**BASE, "transaction_id": "T00000000low", "timestamp": "2026-06-15T13:05:00+05:30", "amount": 640.0,
       "merchant_category": "grocery", "channel": "contactless", "device_type": "pos_terminal", "country": "IN",
       "card_present": True, "is_new_device": False, "distance_from_home_km": 3.2, "account_age_days": 900,
       "cust_txn_count_1h": 0, "cust_txn_count_24h": 1, "cust_avg_amount_30d": 820.0, "secs_since_last_txn": 41000}


def cases():
    def m(**kw):
        return {**BASE, **kw}

    no_opt = {k: v for k, v in BASE.items() if k not in (
        "distance_from_home_km", "account_age_days", "cust_txn_count_1h", "cust_txn_count_24h",
        "cust_avg_amount_30d", "secs_since_last_txn")}
    return [
        ("Valid low-risk transaction", "/predict", LOW),
        ("Valid high-risk transaction", "/predict", BASE),
        ("Low-risk txn, unseen category (crypto_exchange)", "/predict", {**LOW, "merchant_category": "crypto_exchange"}),
        ("Low-risk txn, all feature-store fields missing", "/predict",
         {k: v for k, v in LOW.items() if k not in ("distance_from_home_km", "account_age_days", "cust_txn_count_1h",
                                                     "cust_txn_count_24h", "cust_avg_amount_30d", "secs_since_last_txn")}),
        ("Missing optional feature-store fields", "/predict", no_opt),
        ("Explicit nulls for numeric features", "/predict", m(distance_from_home_km=None, cust_avg_amount_30d=None)),
        ("Unseen merchant category (crypto_exchange)", "/predict", m(merchant_category="crypto_exchange")),
        ("Unseen country code (ZZ)", "/predict", m(country="ZZ")),
        ("Extreme but legal amount (INR 99 lakh)", "/predict", m(amount=9_900_000)),
        ("Amount above hard cap (INR 5e9)", "/predict", m(amount=5e9)),
        ("Negative amount", "/predict", m(amount=-10)),
        ("Wrong type (amount='abc')", "/predict", m(amount="abc")),
        ("Invalid enum (channel='telepathy')", "/predict", m(channel="telepathy")),
        ("Lower-case / malformed country ('india')", "/predict", m(country="india")),
        ("Unknown extra field (typo 'amout')", "/predict", m(amout=10)),
        ("Missing required field (timestamp)", "/predict", {k: v for k, v in BASE.items() if k != "timestamp"}),
        ("Inconsistent counts (1h > 24h)", "/predict", m(cust_txn_count_1h=9, cust_txn_count_24h=2)),
        ("Malformed JSON body", "/predict", "{not json"),
        ("Empty batch", "/predict/batch", {"transactions": []}),
        ("Oversized batch (1001 records)", "/predict/batch",
         {"transactions": [m(transaction_id=f"T{i}") for i in range(1001)]}),
    ]


def run(client: TestClient, label_suffix=""):
    rows = []
    for name, path, body in cases():
        if isinstance(body, str):
            r = client.post(path, content=body, headers={"Content-Type": "application/json"})
        else:
            r = client.post(path, json=body)
        j = r.json()
        if r.status_code == 200 and "decision" in j:
            outcome = f"{j['decision']} p={j['fraud_probability']:.3f} via {j['scoring_source']}"
            note = "; ".join(j["warnings"]) or "-"
        else:
            outcome = j.get("error", "?")
            note = "; ".join(f"{d['field']}: {d['message']}" for d in j.get("details", [])) or j.get("message", "")
        rows.append({"case": name + label_suffix, "http_status": r.status_code, "outcome": outcome,
                     "detail": note[:160]})
    return rows


def main() -> None:
    from serving.app import create_app
    with TestClient(create_app()) as c:
        rows = run(c)
    os.environ["SIMULATE_MODEL_FAILURE"] = "1"
    with TestClient(create_app()) as c:
        r = c.post("/predict", json=BASE).json()
        for _ in range(6):
            c.post("/predict", json=BASE)
        h = c.get("/health").json()
    os.environ.pop("SIMULATE_MODEL_FAILURE")
    rows.append({"case": "Model raises at scoring time (simulated)", "http_status": 200,
                 "outcome": f"{r['decision']} p={r['fraud_probability']:.3f} via {r['scoring_source']}",
                 "detail": f"after 5 failures circuit_state={h['circuit_state']}, /health status={h['status']}"})
    with TestClient(create_app(artifact_dir=config.ROOT / "does_not_exist")) as c:
        r = c.post("/predict", json=BASE).json()
        h = c.get("/health").json()
    rows.append({"case": "Artifacts missing at startup", "http_status": 200,
                 "outcome": f"{r['decision']} via {r['scoring_source']}",
                 "detail": f"service starts in degraded mode; /health={h['status']}, model_loaded={h['model_loaded']}"})
    (config.REPORT_DIR / "robustness.json").write_text(json.dumps(rows, indent=2))
    for row in rows:
        print(f"{row['http_status']}  {row['case']:<45} {row['outcome']:<35} {row['detail'][:90]}")


if __name__ == "__main__":
    main()
