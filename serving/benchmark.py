"""Empirical latency / throughput profiling (treated as an ablation experiment).

Starts the real API with uvicorn in a subprocess and fires real HTTP requests
built from unseen June transactions. Scenarios:

  A. /predict, sequential (concurrency 1), N requests     -> p50/p95/p99, server vs client time
  B. /predict, concurrency 4 and 16                       -> throughput (req/s) + tail latency
  C. /predict/batch with 100 records per call             -> records/s via REST
  D. Degraded mode (SIMULATE_MODEL_FAILURE=1)             -> fallback latency
  E. In-process component breakdown (validate / preprocess / model)
  F. Offline batch throughput vs batch size               -> records/sec

    python -m serving.benchmark --requests 1000
Outputs reports/benchmark.json and reports/figures/fig_latency*.png
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import subprocess
import sys
import time

import httpx
import numpy as np
import pandas as pd

from src import config

PCTS = (50, 90, 95, 99)


def pct(a) -> dict:
    a = np.asarray(a, float)
    return {f"p{p}": round(float(np.percentile(a, p)), 3) for p in PCTS} | {
        "mean": round(float(a.mean()), 3), "max": round(float(a.max()), 3), "n": int(len(a))}


def payloads(n: int) -> list[dict]:
    df = pd.read_parquet(config.FEATURES_PATH)
    df = df[df[config.TIME_COL] >= config.VAL_END].sample(n, random_state=1, replace=n > 30000)
    out = []
    for r in df.to_dict("records"):
        rec = {"transaction_id": r["transaction_id"], "customer_id": r["customer_id"],
               "timestamp": r["timestamp"].isoformat(), "amount": float(r["amount"]),
               "merchant_category": r["merchant_category"], "channel": r["channel"],
               "device_type": r["device_type"], "country": r["country"], "home_country": r["home_country"],
               "card_present": bool(r["card_present"]), "is_new_device": bool(r["is_new_device"])}
        for c in ("distance_from_home_km", "account_age_days", "cust_avg_amount_30d", "secs_since_last_txn"):
            rec[c] = None if pd.isna(r[c]) else float(r[c])
        for c in ("cust_txn_count_1h", "cust_txn_count_24h"):
            rec[c] = int(r[c])
        out.append(rec)
    return out


def start_server(port: int, env_extra: dict | None = None) -> subprocess.Popen:
    env = {**os.environ, "LOG_LEVEL": "WARNING", **(env_extra or {})}
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "serving.app:app", "--port", str(port),
                             "--log-level", "warning", "--no-access-log"],
                            env=env, cwd=config.ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=0.5).status_code == 200:
                return proc
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    proc.kill()
    raise RuntimeError("server did not start")


def sequential(url: str, reqs: list[dict]) -> tuple[list, list, int]:
    client_ms, server_ms, errors = [], [], 0
    with httpx.Client(timeout=5) as c:
        for p in reqs[:30]:  # warm-up (not recorded)
            c.post(url, json=p)
        for p in reqs:
            t0 = time.perf_counter()
            r = c.post(url, json=p)
            client_ms.append((time.perf_counter() - t0) * 1000)
            server_ms.append(float(r.headers.get("X-Process-Time-ms", "nan")))
            errors += r.status_code != 200
    return client_ms, server_ms, errors


async def concurrent(url: str, reqs: list[dict], conc: int) -> dict:
    lat, errors = [], 0
    sem = asyncio.Semaphore(conc)
    async with httpx.AsyncClient(timeout=10, limits=httpx.Limits(max_connections=conc)) as c:
        async def one(p):
            nonlocal errors
            async with sem:
                t0 = time.perf_counter()
                r = await c.post(url, json=p)
                lat.append((time.perf_counter() - t0) * 1000)
                errors += r.status_code != 200
        t0 = time.perf_counter()
        await asyncio.gather(*(one(p) for p in reqs))
        wall = time.perf_counter() - t0
    return {"concurrency": conc, "requests": len(reqs), "throughput_rps": round(len(reqs) / wall, 1),
            "error_rate": errors / len(reqs), "latency_ms": pct(lat)}


def component_breakdown(reqs: list[dict], n=1000) -> dict:
    from serving.inference import FraudScorer
    from serving.schemas import Transaction
    s = FraudScorer.load()
    v, pre, mdl = [], [], []
    for p in reqs[:n]:
        t0 = time.perf_counter()
        tx = Transaction.model_validate(p)
        t1 = time.perf_counter()
        X = pd.DataFrame([tx.model_dump()]).reindex(columns=config.RAW_INPUT_COLS)
        P = s.preprocessor.transform(X)
        t2 = time.perf_counter()
        s.model.predict_proba(P)
        t3 = time.perf_counter()
        v.append((t1 - t0) * 1000), pre.append((t2 - t1) * 1000), mdl.append((t3 - t2) * 1000)
    return {"pydantic_validation_ms": pct(v), "preprocessing_ms": pct(pre), "lightgbm_predict_ms": pct(mdl)}


def batch_throughput() -> list[dict]:
    from serving.inference import FraudScorer
    s = FraudScorer.load()
    df = pd.read_parquet(config.FEATURES_PATH)
    df = df[df[config.TIME_COL] >= config.VAL_END][config.RAW_INPUT_COLS]
    big = pd.concat([df] * 3, ignore_index=True)          # ~113k rows
    out = []
    for size in (1, 10, 100, 1_000, 10_000, 100_000):
        chunk = big.iloc[:size]
        reps = max(3, int(20_000 / size)) if size < 100_000 else 3
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            s.score_frame(chunk)
            times.append(time.perf_counter() - t0)
        best = float(np.median(times))
        out.append({"batch_size": size, "median_sec": round(best, 5), "records_per_sec": round(size / best, 1)})
    return out


def plot(res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.evaluate import C_LGBM, C_LR, C_RULE, _style

    seq = np.sort(np.asarray(res["_raw"]["sequential_client_ms"]))
    fb = np.sort(np.asarray(res["_raw"]["fallback_client_ms"]))
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    for arr, col, lab in [(seq, C_LGBM, "Model path"), (fb, C_RULE, "Fallback (degraded) path")]:
        ax.plot(arr, np.arange(1, len(arr) + 1) / len(arr) * 100, color=col, lw=2, label=lab)
    for (p, ls), yy in zip(((50, ":"), (95, "--"), (99, "-.")), (20, 40, 60)):
        v = np.percentile(seq, p)
        ax.axvline(v, color="#9c9c9c", lw=0.9, ls=ls)
        ax.text(v, yy, f" p{p} = {v:.1f} ms", fontsize=7.5, color="#191919",
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
    _style(ax, "End-to-end /predict latency CDF (HTTP, concurrency 1)", "Latency (ms)", "% of requests")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "fig_latency_cdf.png")
    plt.close(fig)

    bt = res["batch_throughput"]
    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=200)
    xs = [b["batch_size"] for b in bt]
    ys = [b["records_per_sec"] for b in bt]
    ax.plot(xs, ys, marker="o", color=C_LR, lw=2, ms=6)
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:,.0f}", (x, y), xytext=(0, 7), textcoords="offset points", ha="center",
                    fontsize=7.5, color="#191919")
    ax.set_xscale("log")
    ax.set_yscale("log")
    _style(ax, "Vectorized batch scoring throughput", "Records per call (log)", "Records / sec (log)")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "fig_batch_throughput.png")
    plt.close(fig)
    _ = C_LGBM


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=1000)
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    reqs = payloads(max(a.requests, 2000))
    url = f"http://127.0.0.1:{a.port}"
    res = {"environment": {"python": platform.python_version(), "cpu_count": os.cpu_count(),
                           "machine": platform.machine(), "server": "uvicorn, 1 worker",
                           "note": "client and server share the same host"}}

    proc = start_server(a.port)
    try:
        cms, sms, err = sequential(f"{url}/predict", reqs[:a.requests])
        res["A_sequential"] = {"client_ms": pct(cms), "server_ms": pct(sms), "errors": err,
                               "throughput_rps": round(len(cms) / (sum(cms) / 1000), 1)}
        print("A sequential client:", res["A_sequential"]["client_ms"])
        res["B_concurrent"] = [asyncio.run(concurrent(f"{url}/predict", reqs[:2000], c)) for c in (4, 16)]
        for b in res["B_concurrent"]:
            print("B conc", b["concurrency"], b["throughput_rps"], "rps", b["latency_ms"])
        batches = [{"transactions": reqs[i:i + 100]} for i in range(0, 2000, 100)] * 5
        bl = []
        with httpx.Client(timeout=10) as c:
            for b in batches:
                t0 = time.perf_counter()
                c.post(f"{url}/predict/batch", json=b)
                bl.append((time.perf_counter() - t0) * 1000)
        res["C_rest_batch_100"] = {"latency_ms": pct(bl),
                                   "records_per_sec": round(100 * len(bl) / (sum(bl) / 1000), 1)}
        print("C batch:", res["C_rest_batch_100"])
    finally:
        proc.terminate()
        proc.wait()

    proc = start_server(a.port, {"SIMULATE_MODEL_FAILURE": "1"})
    try:
        fcms, fsms, ferr = sequential(f"{url}/predict", reqs[:min(500, a.requests)])
        res["D_fallback_sequential"] = {"client_ms": pct(fcms), "server_ms": pct(fsms), "errors": ferr}
        print("D fallback:", res["D_fallback_sequential"]["client_ms"])
    finally:
        proc.terminate()
        proc.wait()

    res["E_component_breakdown"] = component_breakdown(reqs)
    print("E:", {k: v["p50"] for k, v in res["E_component_breakdown"].items()})
    res["F_batch_throughput"] = res["batch_throughput"] = batch_throughput()
    print("F:", res["batch_throughput"])
    res["_raw"] = {"sequential_client_ms": cms, "fallback_client_ms": fcms}
    plot(res)
    raw = res.pop("_raw")
    res.pop("batch_throughput")
    (config.REPORT_DIR / "benchmark.json").write_text(json.dumps(res, indent=2))
    pd.DataFrame({"client_ms": raw["sequential_client_ms"]}).to_csv(config.REPORT_DIR / "latency_samples.csv",
                                                                     index=False)
    pd.DataFrame({"client_ms": raw["fallback_client_ms"]}).to_csv(config.REPORT_DIR / "latency_samples_fallback.csv",
                                                                   index=False)
    print("wrote reports/benchmark.json")


if __name__ == "__main__":
    main()
