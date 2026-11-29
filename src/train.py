"""Train baselines + LightGBM, select a cost-optimal threshold, evaluate once on
the held-out test month and export versioned, hash-stamped artifacts.

Usage:
    python -m src.train
Outputs:
    artifacts/preprocessor.joblib     fitted (train-only) preprocessing pipeline
    artifacts/model.joblib            LightGBM classifier
    artifacts/metadata.json           version, thresholds, feature contract, metrics, SHA-256
    artifacts/reference_profile.json  training-time distributions for drift monitoring
    artifacts/reference_sample.parquet sample of train inputs for KS tests
    reports/metrics.json, reports/leakage_audit.json, reports/figures/*.png
"""
from __future__ import annotations

import hashlib
import itertools
import json
import logging
import platform
import time
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix

from monitoring.drift import build_reference_profile
from src import config, evaluate, leakage_audit
from src.data_pipeline import build_preprocessor, model_inputs, temporal_split
from src.features import heuristic_rule_score

log = logging.getLogger("train")


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tune_lightgbm(Xtr, ytr, Xva, yva, feature_names):
    pos_ratio = (ytr == 0).sum() / max(1, (ytr == 1).sum())
    weights = {"none (1.0)": 1.0, "sqrt ratio": float(np.sqrt(pos_ratio)), "full ratio": float(pos_ratio)}
    grid = list(itertools.product(weights.items(), [15, 31], [50, 200], [0.05]))
    trials = []
    for (wname, spw), leaves, mcs, lr in grid:
        clf = lgb.LGBMClassifier(
            n_estimators=2000, learning_rate=lr, num_leaves=leaves, min_child_samples=mcs,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
            scale_pos_weight=spw, random_state=config.SEED, n_jobs=2, verbose=-1,
        )
        t0 = time.perf_counter()
        clf.fit(Xtr, ytr, eval_X=(Xva,), eval_y=(yva,), eval_metric="average_precision",
                callbacks=[lgb.early_stopping(100, verbose=False)])
        s = clf.predict_proba(Xva)[:, 1]
        trials.append(dict(weighting=wname, scale_pos_weight=round(spw, 2), num_leaves=leaves,
                           min_child_samples=mcs, best_iter=int(clf.best_iteration_),
                           val_pr_auc=float(average_precision_score(yva, s)),
                           fit_sec=round(time.perf_counter() - t0, 2), model=clf))
        log.info("  lgbm %-11s leaves=%2d mcs=%3d iters=%4d val PR-AUC=%.4f", wname, leaves, mcs,
                 clf.best_iteration_, trials[-1]["val_pr_auc"])
    return trials


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s")
    config.ARTIFACT_DIR.mkdir(exist_ok=True)
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(config.FEATURES_PATH)
    train, val, test = temporal_split(df)
    log.info("split: train=%d val=%d test=%d", len(train), len(val), len(test))

    # ---------------------------------------------------------------- leakage audit (pre-fit)
    audit = leakage_audit.audit_split(train, val, test)
    aucs, screen = leakage_audit.single_feature_auc_screen(train)
    audit += screen
    audit += leakage_audit.point_in_time_check(df)

    Xtr, Xva, Xte = model_inputs(train), model_inputs(val), model_inputs(test)
    ytr, yva, yte = (p[config.TARGET].to_numpy() for p in (train, val, test))
    amt_va, amt_te = val["amount"].to_numpy(), test["amount"].to_numpy()

    # ---------------------------------------------------------------- preprocessing (fit on TRAIN only)
    pre = build_preprocessor()
    Ptr = pre.fit_transform(Xtr)
    Pva, Pte = pre.transform(Xva), pre.transform(Xte)
    feat_names = [str(n) for n in pre.named_steps["columns"].get_feature_names_out()]
    audit += leakage_audit.preprocessor_fit_check(pre, Xtr, model_inputs(df))
    failed = [a for a in audit if a["status"] == "FAIL"]
    (config.REPORT_DIR / "leakage_audit.json").write_text(json.dumps({"checks": audit, "univariate_auc": aucs}, indent=2))
    for a in audit:
        log.info("[AUDIT %s] %s -- %s", a["status"], a["check"], a["evidence"])
    if failed:
        raise SystemExit(f"Leakage audit failed: {failed}")

    # ---------------------------------------------------------------- baselines
    results, test_scores, val_scores = {}, {}, {}
    dummy = DummyClassifier(strategy="prior").fit(Ptr, ytr)
    val_scores["Dummy (prior)"] = dummy.predict_proba(Pva)[:, 1]
    test_scores["Dummy (prior)"] = dummy.predict_proba(Pte)[:, 1]

    val_scores["Heuristic rule"] = heuristic_rule_score(Xva)
    test_scores["Heuristic rule"] = heuristic_rule_score(Xte)

    lr = LogisticRegression(class_weight="balanced", C=0.5, max_iter=2000)
    lr.fit(Ptr, ytr)
    val_scores["Logistic Regression"] = lr.predict_proba(Pva)[:, 1]
    test_scores["Logistic Regression"] = lr.predict_proba(Pte)[:, 1]

    # ---------------------------------------------------------------- LightGBM tuning + imbalance ablation
    trials = tune_lightgbm(Ptr, ytr, Pva, yva, feat_names)
    best = max(trials, key=lambda t: t["val_pr_auc"])
    model = best["model"]
    log.info("best LGBM: %s", {k: v for k, v in best.items() if k != "model"})
    ablation = []
    for w in ["none (1.0)", "sqrt ratio", "full ratio"]:
        bw = max((t for t in trials if t["weighting"] == w), key=lambda t: t["val_pr_auc"])
        s_va = bw["model"].predict_proba(Pva)[:, 1]
        thr, _, _ = evaluate.cost_optimal_threshold(yva, amt_va, s_va)
        s_te = bw["model"].predict_proba(Pte)[:, 1]
        rep = evaluate.full_report(yte, amt_te, s_te, thr, with_ci=False)
        ablation.append(dict(weighting=w, scale_pos_weight=bw["scale_pos_weight"], val_pr_auc=bw["val_pr_auc"],
                             test_pr_auc=rep["pr_auc"], test_recall=rep["recall"], test_precision=rep["precision"],
                             test_cost_inr=rep["business_cost_inr"]))
    val_scores["LightGBM"] = model.predict_proba(Pva)[:, 1]
    test_scores["LightGBM"] = model.predict_proba(Pte)[:, 1]

    # ---------------------------------------------------------------- thresholds (chosen on VAL only)
    thresholds = {}
    for name, s in val_scores.items():
        if name == "Dummy (prior)":      # constant score -> equivalent to "approve everything"
            thresholds[name] = float("inf")
            continue
        thresholds[name], grid, costs = evaluate.cost_optimal_threshold(yva, amt_va, s)
        if name == "LightGBM":
            evaluate.plot_cost_curve(grid, costs, thresholds[name],
                                     evaluate.business_cost(yva, amt_va, np.zeros(len(yva), bool)),
                                     config.FIG_DIR / "fig_cost_threshold.png")
    review_thr = thresholds["LightGBM"]
    block_thr = max(review_thr, evaluate.threshold_for_precision(yva, val_scores["LightGBM"],
                                                                 config.BLOCK_TARGET_PRECISION))

    # ---------------------------------------------------------------- final test evaluation (touched once)
    for name, s in test_scores.items():
        results[name] = {"val_pr_auc": float(average_precision_score(yva, val_scores[name])),
                         **evaluate.full_report(yte, amt_te, s, thresholds[name])}
        log.info("TEST %-22s PR-AUC=%.4f P=%.3f R=%.3f F1=%.3f cost=INR %.0f", name, results[name]["pr_auc"],
                 results[name]["precision"], results[name]["recall"], results[name]["f1"],
                 results[name]["business_cost_inr"])

    s_te = test_scores["LightGBM"]
    flag = s_te >= review_thr
    by_type = {}
    for ft, grp in test[test[config.TARGET] == 1].groupby("fraud_type"):
        by_type[ft] = {"n": int(len(grp)), "recall": float(flag[grp.index].mean())}
    blocked = s_te >= block_thr
    decision_bands = {
        "ALLOW": int((~flag).sum()),
        "REVIEW": int((flag & ~blocked).sum()),
        "BLOCK": int(blocked.sum()),
        "block_precision": float(yte[blocked].mean()) if blocked.any() else None,
        "block_recall": float(blocked[yte == 1].mean()),
    }

    # ---------------------------------------------------------------- figures
    evaluate.plot_pr_curves(yte, {k: v for k, v in test_scores.items() if k != "Dummy (prior)"},
                            float(yte.mean()), config.FIG_DIR / "fig_pr_curves.png")
    evaluate.plot_importance(feat_names, model.booster_.feature_importance("gain"),
                             config.FIG_DIR / "fig_feature_importance.png")
    evaluate.plot_recall_by_type(by_type, config.FIG_DIR / "fig_recall_by_type.png")
    evaluate.plot_confusion(confusion_matrix(yte, flag), config.FIG_DIR / "fig_confusion.png")

    # ---------------------------------------------------------------- artifacts
    joblib.dump(pre, config.ARTIFACT_DIR / "preprocessor.joblib")
    joblib.dump(model, config.ARTIFACT_DIR / "model.joblib")
    profile = build_reference_profile(Xtr, val_scores["LightGBM"])
    (config.ARTIFACT_DIR / "reference_profile.json").write_text(json.dumps(profile, indent=2))
    Xtr.sample(5000, random_state=config.SEED).to_parquet(config.ARTIFACT_DIR / "reference_sample.parquet", index=False)

    version = datetime.now(timezone.utc).strftime("%Y%m%d.%H%M%S")
    numeric_ranges = {c: [float(Xtr[c].min()), float(Xtr[c].max())] for c in config.NUMERIC_INPUTS}
    metadata = {
        "model_name": config.MODEL_NAME,
        "model_version": version,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "algorithm": "LightGBM GBDT + cost-optimal decision threshold",
        "hyperparameters": {k: v for k, v in best.items() if k not in ("model", "val_pr_auc", "fit_sec")},
        "training_window": [str(train[config.TIME_COL].min()), str(train[config.TIME_COL].max())],
        "validation_window": [str(val[config.TIME_COL].min()), str(val[config.TIME_COL].max())],
        "test_window": [str(test[config.TIME_COL].min()), str(test[config.TIME_COL].max())],
        "thresholds": {"review": review_thr, "block": block_thr},
        "fallback_rule_threshold": thresholds["Heuristic rule"],
        "cost_model": {"review_cost_inr": config.COST_REVIEW_INR, "missed_fraud_cost": "transaction amount"},
        "raw_input_contract": {"categorical": config.CATEGORICAL_INPUTS, "numeric": config.NUMERIC_INPUTS,
                               "boolean": config.BOOL_INPUTS, "timestamp": config.TIME_COL},
        "training_numeric_ranges": numeric_ranges,
        "known_categories": {c: sorted(Xtr[c].dropna().astype(str).unique().tolist()) for c in config.CATEGORICAL_INPUTS},
        "model_features": feat_names,
        "test_metrics": results["LightGBM"],
        "runtime": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                    "lightgbm": lgb.__version__, "pandas": pd.__version__},
    }
    metadata["artifact_sha256"] = {f: sha256(config.ARTIFACT_DIR / f) for f in
                                   ["preprocessor.joblib", "model.joblib", "reference_profile.json"]}
    (config.ARTIFACT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))

    report = {
        "split": {n: {"rows": int(len(p)), "fraud": int(p[config.TARGET].sum()),
                      "fraud_rate": float(p[config.TARGET].mean()),
                      "start": str(p[config.TIME_COL].min()), "end": str(p[config.TIME_COL].max())}
                  for n, p in [("train", train), ("val", val), ("test", test)]},
        "models": results, "thresholds": {"review": review_thr, "block": block_thr},
        "decision_bands_test": decision_bands, "recall_by_fraud_type": by_type,
        "imbalance_ablation": ablation,
        "tuning_trials": [{k: v for k, v in t.items() if k != "model"} for t in trials],
        "model_version": version,
    }
    (config.REPORT_DIR / "metrics.json").write_text(json.dumps(report, indent=2))
    log.info("artifacts written (version %s). review_thr=%.4f block_thr=%.4f", version, review_thr, block_thr)


if __name__ == "__main__":
    main()
