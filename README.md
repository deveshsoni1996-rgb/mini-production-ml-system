# Mini Production ML System — Real-time Card Fraud Detection

[![ci](https://github.com/deveshsoni1996-rgb/mini-production-ml-system/actions/workflows/ci.yml/badge.svg)](https://github.com/deveshsoni1996-rgb/mini-production-ml-system/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.13-blue) ![tests](https://img.shields.io/badge/tests-38%20passing-brightgreen)

**Course:** ML Model Engineering — BITS Pilani WILP · **Assignment:** Design & Build a Mini Production ML System (Option B: Financial Transaction Fraud Detection)
**Student:** Soni Devesh Pankajkumar · **ID:** 2025EM1100125

📄 **Technical report (PDF):** [`docs/report/MLME_Assignment_2025EM1100125_Soni_Devesh_Pankajkumar.pdf`](docs/report/MLME_Assignment_2025EM1100125_Soni_Devesh_Pankajkumar.pdf)

An end-to-end, leak-free ML system that scores card transactions in real time. It covers seeded synthetic data with
four fraud typologies, point-in-time features, an automated leakage audit, cost-sensitive LightGBM, a FastAPI service
with Pydantic contracts and a circuit-breaker fallback, a batch CLI, latency profiling, and PSI/KS drift monitoring
with a champion/challenger retraining loop.

![architecture](docs/architecture.png)

## Headline results (held-out June test month, 37,766 transactions, 0.68% fraud)

| Model | PR-AUC (95% CI) | Recall @ P≥0.90 | Precision | Recall | F1 | Business cost (INR) |
|---|---|---|---|---|---|---|
| Approve-all / dummy prior | 0.007 | 0.00 | – | 0.00 | 0.00 | 10.40 lakh |
| Heuristic rule (fallback) | 0.361 | 0.15 | 0.49 | 0.52 | 0.51 | 4.07 lakh |
| Logistic Regression (balanced) | 0.831 | 0.70 | 0.48 | 0.84 | 0.61 | 2.51 lakh |
| **LightGBM + cost-optimal threshold** | **0.891 (0.858–0.922)** | **0.81** | **0.63** | **0.89** | **0.74** | **1.96 lakh (−81%)** |

| Serving (1 uvicorn worker, 2 vCPU) | p50 | p95 | p99 |
|---|---|---|---|
| `/predict` end-to-end HTTP (1,000 requests) | 13.9 ms | 18.7 ms | 20.3 ms |
| Degraded mode (fallback rule) | 5.0 ms | 6.3 ms | 8.3 ms |
| Batch CLI (vectorized) | ~132,000 records/s at 100k rows per call | | |

## Quickstart

```bash
git clone https://github.com/deveshsoni1996-rgb/mini-production-ml-system.git
cd mini-production-ml-system
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                          # exact versions; full transitive lock in requirements.lock
```

Trained artifacts and sample inputs are committed, so you can **serve immediately**:

```bash
uvicorn serving.app:app --port 8000                     # Swagger UI: http://localhost:8000/docs
curl -s localhost:8000/health
curl -s -X POST localhost:8000/predict -H "Content-Type: application/json" -d @data/sample_request.json
```

```json
{"transaction_id":"T00000000demo","fraud_probability":0.998682,"decision":"BLOCK","scoring_source":"model",
 "model_version":"20261129.130219","warnings":[],"latency_ms":14.8}
```

A malformed payload returns a structured 422:

```bash
curl -s -X POST localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"transaction_id":"T1","amount":-5}'
# {"error":"validation_error","message":"Request payload failed schema validation","request_id":"…",
#  "details":[{"field":"timestamp","message":"Field required"},{"field":"amount","message":"Input should be greater than 0"}, …]}
```

Batch scoring:

```bash
python -m serving.predict_batch --input data/sample_batch.csv --output outputs/scores.csv
# → outputs/scores.csv (transaction_id, fraud_probability, decision, scoring_source, model_version, scored_at_utc)
# → outputs/scores.rejects.csv (5 malformed rows with reasons)
```

## Reproduce everything from scratch (~8 minutes)

```bash
make all          # = data → train → test → batch → robustness → drift → benchmark
```

| Step | Command | Output |
|---|---|---|
| Generate data (seed 42) | `make data` | `data/*.parquet`, samples |
| Leakage audit + training | `make train` | `artifacts/*`, `reports/metrics.json`, `reports/leakage_audit.json`, figures |
| Tests (38) | `make test` | pytest |
| Edge-case matrix | `make robustness` | `reports/robustness.json` |
| Drift + retraining | `make drift` | `reports/drift_*.json`, `reports/retrain_experiment.json` |
| Latency / throughput | `make benchmark` | `reports/benchmark.json`, latency figures |
| Docker (optional) | `make docker-build docker-run` | image `fraud-api` |

Re-running `make all` in a clean virtualenv reproduces every model metric and threshold bit-for-bit. Latency
numbers vary with the hardware.

## Repository layout

```
mini-production-ml-system/
├── README.md · Makefile · Dockerfile · requirements.txt · requirements.lock · pytest.ini
├── .github/workflows/ci.yml      # tests + batch smoke test on every push
├── data/                         # sample_request.json, sample_batch.csv (+ generated parquet, git-ignored)
├── artifacts/                    # preprocessor.joblib, model.joblib, metadata.json (SHA-256), reference_profile.json
├── src/
│   ├── config.py                 # single source of truth: paths, split dates, feature contract, costs
│   ├── generate_data.py          # synthetic transactions, 4 fraud typologies, drift mode
│   ├── data_pipeline.py          # ingestion, point-in-time features, temporal split, preprocessor
│   ├── features.py               # FeatureDeriver / Winsorizer (inside the pipeline), heuristic rule
│   ├── leakage_audit.py          # 8 automated leakage checks
│   ├── train.py                  # baselines, LightGBM tuning + imbalance ablation, thresholds, export
│   └── evaluate.py               # PR-AUC, cost model, bootstrap CI, plots
├── serving/
│   ├── app.py                    # FastAPI: /health /metadata /metrics /predict /predict/batch
│   ├── schemas.py                # Pydantic v2 contracts
│   ├── inference.py              # FraudScorer: load once (hash-verified) → score many
│   ├── fallback.py               # circuit breaker
│   ├── predict_batch.py          # batch CLI
│   ├── benchmark.py              # p50/p95/p99 + throughput profiling
│   └── robustness.py             # edge-case matrix
├── monitoring/
│   ├── drift.py                  # PSI + KS + score drift + delayed-label performance
│   └── retrain_experiment.py     # weekly PR-AUC, champion/challenger
├── tests/                        # 38 tests: schemas, API, leakage, inference integrity
├── reports/                      # metrics / audit / benchmark / drift JSON + figures
└── docs/                         # architecture.png, report/ (PDF + HTML source)
```

## Key design decisions

- **Leakage prevention:** behavioural features use `closed="left"` time windows, so they only see strictly earlier
  transactions. The split is by time (Jan–Apr / May / Jun). Model inputs come from an explicit allow-list, and
  post-event columns (`chargeback_received`, `review_outcome`) are deliberately present in the raw data to prove the
  audit catches them. All fitted state is learned from training data only, and this is verified in code.
- **Imbalance:** an ablation of `scale_pos_weight` ∈ {1, √ratio, ratio} found that the *unweighted* model with a
  cost-tuned threshold had the best validation PR-AUC and keeps probabilities calibrated (Brier 0.0016). The decision
  threshold minimises `missed-fraud amount + ₹250 × flagged` on the validation month.
- **Three decision bands:** BLOCK (validation precision ≥ 90%), REVIEW (cost-optimal threshold), ALLOW.
- **Graceful degradation:** unseen categories and missing fields are scored, with warnings in the response. Model
  failures trip a circuit breaker and fall back to a transparent rule that can only ALLOW or REVIEW. If artifacts are
  missing at startup, the service starts in degraded mode instead of crashing.
- **Train/serve parity:** feature derivation lives inside the serialized sklearn pipeline, and the API and batch CLI
  share one `FraudScorer`. Tests assert that both produce identical scores.

## Monitoring blueprint (summary)

| Signal | Metric | Warn | Alert / action |
|---|---|---|---|
| Feature drift | PSI per feature (10 train-quantile bins + missing) | ≥ 0.10 | ≥ 0.25 → page owner; ≥ 3 features → retrain |
| Distribution shift | KS test vs training sample | p < 0.01 & D ≥ 0.10 | confirm PSI |
| Prediction drift | PSI of score vs validation scores; flag rate | ≥ 0.10 | ≥ 0.25 → retrain candidate |
| Concept drift | weekly PR-AUC on matured labels (30–45 days) | < 90% of test | < 80% → retrain, champion/challenger |
| System | p99 latency, 5xx rate, fallback rate, circuit state | p99 > 50 ms | 5xx > 1% or circuit open > 5 min |

The drift experiment on simulated Jul–Aug traffic shows covariate WARNs (merchant_category PSI 0.235). The score
PSI stayed stable at 0.028, yet PR-AUC fell from 0.89 to 0.65: concept drift that only label-based monitoring
catches. A challenger retrained on the new data raised August PR-AUC to 0.714 and cut cost by 10%, passing the
promotion gate.

## Data

There was no provided dataset, so the data is synthetic (generated by `src/generate_data.py`). See
[`data/README.md`](data/README.md).
