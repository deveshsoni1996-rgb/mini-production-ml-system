"""FastAPI real-time fraud-scoring service.

Endpoints
    GET  /health          liveness + degraded-mode status
    GET  /metadata        model version, thresholds, training windows, test metrics
    GET  /metrics         operational counters + rolling latency percentiles
    POST /predict         score one transaction
    POST /predict/batch   score up to 1000 transactions in one vectorized call

Run:
    uvicorn serving.app:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import json
import logging
import os
import time
import uuid
from collections import Counter, deque
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from serving.fallback import CircuitBreaker
from serving.inference import ArtifactError, FraudScorer, fallback_scores
from serving.schemas import (
    MAX_BATCH, BatchRequest, BatchResponse, ErrorResponse, HealthResponse, Prediction,
    PredictionResponse, Transaction,
)
from src import config

log = logging.getLogger("api")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s | %(message)s")


class ServiceState:
    def __init__(self):
        self.scorer: FraudScorer | None = None
        self.breaker = CircuitBreaker(failure_threshold=int(os.getenv("CB_FAILURES", 5)),
                                      reset_timeout=float(os.getenv("CB_RESET_SEC", 30)))
        self.started = time.monotonic()
        self.latencies = deque(maxlen=10_000)
        self.counters = Counter()
        self.score_sum = 0.0
        self.pred_log = Path(os.environ["PREDICTION_LOG"]) if os.getenv("PREDICTION_LOG") else None
        self.fallback_threshold = 0.45
        self.version = "unloaded"


def create_app(artifact_dir: str | Path | None = None) -> FastAPI:
    state = ServiceState()
    artifact_dir = Path(artifact_dir or os.getenv("ARTIFACT_DIR", config.ARTIFACT_DIR))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            state.scorer = FraudScorer.load(artifact_dir)
            state.version = state.scorer.version
            state.fallback_threshold = float(state.scorer.metadata.get("fallback_rule_threshold", 0.45))
        except (ArtifactError, OSError, Exception) as exc:  # start degraded rather than not at all
            log.error("model load failed, starting in DEGRADED (fallback-only) mode: %s", exc)
            state.scorer = None
            meta = artifact_dir / "metadata.json"
            if meta.exists():
                state.fallback_threshold = float(json.loads(meta.read_text()).get("fallback_rule_threshold", 0.45))
        yield

    app = FastAPI(title="Real-time Card Fraud Scoring API", version="1.0.0", lifespan=lifespan,
                  description="Mini production ML system - BITS WILP ML Model Engineering")
    app.state.svc = state

    # ------------------------------------------------------------------ middleware & errors
    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
        request.state.request_id = rid
        t0 = time.perf_counter()
        response = await call_next(request)
        ms = (time.perf_counter() - t0) * 1000
        response.headers["X-Request-ID"] = rid
        response.headers["X-Process-Time-ms"] = f"{ms:.3f}"
        if request.url.path.startswith("/predict"):
            state.latencies.append(ms)
            state.counters[f"http_{response.status_code}"] += 1
        return response

    def _err(request: Request, status: int, error: str, message: str, details=None):
        body = ErrorResponse(error=error, message=message, request_id=getattr(request.state, "request_id", "-"),
                             details=details or [])
        return JSONResponse(status_code=status, content=body.model_dump())

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError):
        details = [{"field": ".".join(str(x) for x in e["loc"] if x != "body") or "body", "message": e["msg"]}
                   for e in exc.errors()]
        return _err(request, 422, "validation_error", "Request payload failed schema validation", details)

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        log.exception("unhandled error")
        return _err(request, 500, "internal_error", "Unexpected server error")

    # ------------------------------------------------------------------ scoring core
    def _score(records: list[dict]) -> tuple[np.ndarray, np.ndarray, str]:
        df = pd.DataFrame.from_records(records)
        if state.scorer is not None and state.breaker.allow_request():
            try:
                if os.getenv("SIMULATE_MODEL_FAILURE") == "1":
                    raise RuntimeError("simulated model failure")
                p = state.scorer.score_frame(df)
                if not np.all(np.isfinite(p)):
                    raise ValueError("non-finite model output")
                state.breaker.record_success()
                return p, state.scorer.decide(p), "model"
            except Exception as exc:  # noqa: BLE001
                state.breaker.record_failure()
                state.counters["model_failures"] += 1
                log.warning("model scoring failed (%s); using fallback rule", exc)
        state.counters["fallback_predictions"] += len(records)
        p = fallback_scores(df)
        return p, np.where(p >= state.fallback_threshold, "REVIEW", "ALLOW"), "fallback_rule"

    def _build(records, txs: list[Transaction]) -> list[Prediction]:
        probs, decisions, source = _score(records)
        out = []
        for tx, rec, p, d in zip(txs, records, probs, decisions):
            warns = state.scorer.input_warnings(rec) if state.scorer else []
            if source != "model":
                warns.append("degraded_mode: model unavailable, heuristic fallback used")
            out.append(Prediction(transaction_id=tx.transaction_id, fraud_probability=round(float(p), 6),
                                  decision=str(d), scoring_source=source, model_version=state.version,
                                  warnings=warns))
            state.counters[f"decision_{d}"] += 1
            state.score_sum += float(p)
        state.counters["predictions"] += len(out)
        if state.pred_log:
            with state.pred_log.open("a") as f:
                for rec, pr in zip(records, out):
                    f.write(json.dumps({**rec, "timestamp": str(rec["timestamp"]), **pr.model_dump(),
                                        "logged_at": time.time()}) + "\n")
        return out

    # ------------------------------------------------------------------ routes
    @app.get("/health", response_model=HealthResponse)
    def health():
        loaded = state.scorer is not None
        cs = state.breaker.state
        return HealthResponse(status="ok" if loaded and cs == "closed" else "degraded", model_loaded=loaded,
                              model_version=state.version if loaded else None, circuit_state=cs,
                              uptime_sec=round(time.monotonic() - state.started, 1))

    @app.get("/metadata")
    def metadata():
        if state.scorer is None:
            return {"model_loaded": False}
        m = state.scorer.metadata
        return {k: m[k] for k in ("model_name", "model_version", "trained_at_utc", "algorithm", "thresholds",
                                  "training_window", "test_window", "cost_model", "test_metrics", "runtime")}

    @app.get("/metrics")
    def metrics():
        lat = np.array(state.latencies) if state.latencies else np.array([np.nan])
        n = state.counters["predictions"]
        return {"counters": dict(state.counters), "circuit_state": state.breaker.state,
                "latency_ms": {"p50": float(np.nanpercentile(lat, 50)), "p95": float(np.nanpercentile(lat, 95)),
                               "p99": float(np.nanpercentile(lat, 99)), "window": len(state.latencies)},
                "mean_score": state.score_sum / n if n else None}

    @app.post("/predict", response_model=PredictionResponse,
              responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
    def predict(tx: Transaction):
        t0 = time.perf_counter()
        pred = _build([tx.model_dump()], [tx])[0]
        return PredictionResponse(**pred.model_dump(), latency_ms=round((time.perf_counter() - t0) * 1000, 3))

    @app.post("/predict/batch", response_model=BatchResponse,
              responses={413: {"model": ErrorResponse}, 422: {"model": ErrorResponse}})
    def predict_batch(req: BatchRequest, request: Request):
        if len(req.transactions) > MAX_BATCH:
            return _err(request, 413, "payload_too_large",
                        f"batch has {len(req.transactions)} records; max {MAX_BATCH} - use serving/predict_batch.py")
        t0 = time.perf_counter()
        preds = _build([t.model_dump() for t in req.transactions], req.transactions)
        return BatchResponse(predictions=preds, n=len(preds), latency_ms=round((time.perf_counter() - t0) * 1000, 3))

    return app


app = create_app()
