"""Data-drift and prediction-drift monitoring (PSI + Kolmogorov-Smirnov).

The training run stores a *reference profile* (bin edges + proportions learned
on the training window, and the out-of-sample score distribution on the
validation window). This script compares any new window of traffic against it.

Alert policy (industry-standard PSI bands)
    PSI < 0.10          STABLE   - no action
    0.10 <= PSI < 0.25  WARN     - investigate, notify on-call
    PSI >= 0.25         ALERT    - page owner; retrain candidate
    KS p-value < 0.01 AND D >= 0.10  -> numeric distribution shift (confirms PSI)
Retraining trigger: score PSI >= 0.25, OR >= 3 features in ALERT, OR (once labels
mature) weekly PR-AUC < 80% of the deployed model's test PR-AUC.

Usage:
    python -m monitoring.drift --input data/transactions_drift_features.parquet --name drift_jul_aug
    python -m monitoring.drift --input data/transactions_features.parquet --window test --name control_june
"""
from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src import config

log = logging.getLogger("drift")
EPS = 1e-4
PSI_WARN, PSI_ALERT = 0.10, 0.25
KS_P, KS_D = 0.01, 0.10


def _numeric_edges(x: pd.Series, n_bins=10) -> list[float]:
    qs = np.unique(np.nanquantile(x.astype(float), np.linspace(0, 1, n_bins + 1)[1:-1]))
    return qs.tolist()


def _numeric_props(x: pd.Series, edges) -> list[float]:
    x = x.astype(float).to_numpy()
    missing = np.isnan(x)
    bins = np.digitize(x[~missing], edges)
    counts = np.bincount(bins, minlength=len(edges) + 1).astype(float)
    counts = np.append(counts, missing.sum())          # last bucket = missing
    return (counts / max(1, counts.sum())).tolist()


def _cat_props(x: pd.Series, vocab) -> list[float]:
    s = x.astype(str).where(x.notna(), "__missing__")
    s = s.where(s.isin(vocab), "__other__")
    vc = s.value_counts(normalize=True)
    return [float(vc.get(v, 0.0)) for v in vocab + ["__other__"]]


def psi(expected, actual) -> float:
    e = np.clip(np.asarray(expected, float), EPS, None)
    a = np.clip(np.asarray(actual, float), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def status(p: float) -> str:
    return "ALERT" if p >= PSI_ALERT else "WARN" if p >= PSI_WARN else "STABLE"


def build_reference_profile(X_train: pd.DataFrame, val_scores: np.ndarray) -> dict:
    prof = {"numeric": {}, "categorical": {}}
    for c in config.NUMERIC_INPUTS:
        edges = _numeric_edges(X_train[c])
        prof["numeric"][c] = {"edges": edges, "props": _numeric_props(X_train[c], edges)}
    for c in config.CATEGORICAL_INPUTS + config.BOOL_INPUTS:
        vocab = sorted(X_train[c].astype(str).unique().tolist())
        prof["categorical"][c] = {"vocab": vocab, "props": _cat_props(X_train[c], vocab)}
    edges = _numeric_edges(pd.Series(val_scores))
    prof["score"] = {"edges": edges, "props": _numeric_props(pd.Series(val_scores), edges),
                     "mean": float(np.mean(val_scores))}
    return prof


def drift_report(X_new: pd.DataFrame, scores_new: np.ndarray | None, profile: dict,
                 ref_sample: pd.DataFrame) -> dict:
    rows = []
    for c, ref in profile["numeric"].items():
        p = psi(ref["props"], _numeric_props(X_new[c], ref["edges"]))
        a, b = ref_sample[c].dropna().astype(float), X_new[c].dropna().astype(float)
        ks = ks_2samp(a, b) if len(b) else None
        ks_flag = bool(ks and ks.pvalue < KS_P and ks.statistic >= KS_D)
        rows.append(dict(feature=c, type="numeric", psi=round(p, 4), status=status(p),
                         ks_stat=round(float(ks.statistic), 4) if ks else None,
                         ks_pvalue=float(ks.pvalue) if ks else None, ks_shift=ks_flag))
    for c, ref in profile["categorical"].items():
        new_props = _cat_props(X_new[c], ref["vocab"])
        p = psi(ref["props"], new_props)
        rows.append(dict(feature=c, type="categorical", psi=round(p, 4), status=status(p),
                         unseen_share=round(new_props[-1], 4)))
    out = {"features": rows}
    if scores_new is not None:
        sp = psi(profile["score"]["props"], _numeric_props(pd.Series(scores_new), profile["score"]["edges"]))
        out["score"] = {"psi": round(sp, 4), "status": status(sp),
                        "ref_mean": profile["score"]["mean"], "new_mean": float(np.mean(scores_new))}
    n_alert = sum(r["status"] == "ALERT" for r in rows)
    out["summary"] = {
        "n_features": len(rows), "n_alert": n_alert, "n_warn": sum(r["status"] == "WARN" for r in rows),
        "retrain_recommended": bool(n_alert >= 3 or (scores_new is not None and out["score"]["status"] == "ALERT")),
    }
    return out


def main() -> None:
    import joblib

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--window", choices=["all", "test"], default="all")
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    df = pd.read_parquet(args.input)
    if args.window == "test":
        df = df[df[config.TIME_COL] >= config.VAL_END]
    profile = json.loads((config.ARTIFACT_DIR / "reference_profile.json").read_text())
    ref_sample = pd.read_parquet(config.ARTIFACT_DIR / "reference_sample.parquet")
    pre = joblib.load(config.ARTIFACT_DIR / "preprocessor.joblib")
    model = joblib.load(config.ARTIFACT_DIR / "model.joblib")
    X = df[config.RAW_INPUT_COLS]
    scores = model.predict_proba(pre.transform(X))[:, 1]
    rep = drift_report(X, scores, profile, ref_sample)

    # Delayed-label performance check (labels mature ~30-45 days after txn)
    if config.TARGET in df:
        from sklearn.metrics import average_precision_score
        meta = json.loads((config.ARTIFACT_DIR / "metadata.json").read_text())
        pr = float(average_precision_score(df[config.TARGET], scores))
        base = meta["test_metrics"]["pr_auc"]
        rep["performance"] = {"pr_auc": round(pr, 4), "deployed_test_pr_auc": round(base, 4),
                              "relative": round(pr / base, 3),
                              "status": "ALERT" if pr < 0.8 * base else "STABLE"}
        if pr < 0.8 * base:
            rep["summary"]["retrain_recommended"] = True
    rep["window"] = {"name": args.name, "rows": len(df), "start": str(df[config.TIME_COL].min()),
                     "end": str(df[config.TIME_COL].max())}
    out = config.REPORT_DIR / f"drift_{args.name}.json"
    out.write_text(json.dumps(rep, indent=2))
    for r in rep["features"]:
        log.info("%-22s PSI=%.3f %-6s %s", r["feature"], r["psi"], r["status"],
                 f"KS D={r['ks_stat']}" if r.get("ks_stat") is not None else f"unseen={r.get('unseen_share')}")
    log.info("score: %s | perf: %s | summary: %s", rep.get("score"), rep.get("performance"), rep["summary"])
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
