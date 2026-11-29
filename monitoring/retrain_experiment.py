"""Closing the loop: weekly performance monitoring + champion/challenger retraining.

1. Weekly PR-AUC of the deployed (champion) model from June (stable) through
   Jul-Aug (drifted) -> shows when the retraining trigger fires.
2. Challenger: same pipeline + hyper-parameters, retrained on a sliding window
   that includes the newly-labelled July traffic. Both models are compared on
   August (unseen by both). Promotion gate: challenger PR-AUC must beat the
   champion by >= 0.02 AND its cost must not be higher.
3. PSI chart for the control vs drifted window.

    python -m monitoring.retrain_experiment
"""
from __future__ import annotations

import json
import logging

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from monitoring.drift import PSI_ALERT, PSI_WARN  # noqa: E402
from src import config, evaluate  # noqa: E402
from src.data_pipeline import build_preprocessor, model_inputs  # noqa: E402
from src.evaluate import C_GRAY, C_LGBM, C_LR, TEXT2, _style  # noqa: E402

log = logging.getLogger("retrain")


def weekly_pr_auc(df, scores):
    wk = df[config.TIME_COL].dt.to_period("W-SUN").dt.start_time
    out = []
    for w, idx in df.groupby(wk).groups.items():
        y = df.loc[idx, config.TARGET]
        if y.sum() >= 5:
            out.append({"week": str(w.date()), "pr_auc": float(average_precision_score(y, scores[df.index.get_indexer(idx)])),
                        "n_fraud": int(y.sum())})
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s")
    meta = json.loads((config.ARTIFACT_DIR / "metadata.json").read_text())
    pre = joblib.load(config.ARTIFACT_DIR / "preprocessor.joblib")
    champ = joblib.load(config.ARTIFACT_DIR / "model.joblib")
    base = pd.read_parquet(config.FEATURES_PATH)
    drift = pd.read_parquet(config.DRIFT_FEATURES_PATH)

    # ---------------------------------------------------------- 1. weekly monitoring timeline
    june = base[base[config.TIME_COL] >= config.VAL_END]
    timeline = pd.concat([june, drift], ignore_index=True)
    s = champ.predict_proba(pre.transform(model_inputs(timeline)))[:, 1]
    weekly = weekly_pr_auc(timeline, s)
    trigger = 0.8 * meta["test_metrics"]["pr_auc"]

    # ---------------------------------------------------------- 2. challenger retrain (sliding window)
    aug_start = "2026-08-01"
    tr = pd.concat([base[base[config.TIME_COL] >= "2026-03-01"], drift[drift[config.TIME_COL] < "2026-07-25"]],
                   ignore_index=True)
    es = drift[(drift[config.TIME_COL] >= "2026-07-25") & (drift[config.TIME_COL] < aug_start)]  # early-stopping slice
    aug = drift[drift[config.TIME_COL] >= aug_start]
    pre2 = build_preprocessor()
    Ptr = pre2.fit_transform(model_inputs(tr))
    hp = meta["hyperparameters"]
    chal = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.05, num_leaves=hp["num_leaves"],
                              min_child_samples=hp["min_child_samples"], subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, reg_lambda=1.0, scale_pos_weight=hp["scale_pos_weight"],
                              random_state=config.SEED, n_jobs=2, verbose=-1)
    chal.fit(Ptr, tr[config.TARGET], eval_X=(pre2.transform(model_inputs(es)),), eval_y=(es[config.TARGET],),
             eval_metric="average_precision", callbacks=[lgb.early_stopping(100, verbose=False)])
    y_aug, amt = aug[config.TARGET].to_numpy(), aug["amount"].to_numpy()
    s_champ = champ.predict_proba(pre.transform(model_inputs(aug)))[:, 1]
    s_chal = chal.predict_proba(pre2.transform(model_inputs(aug)))[:, 1]
    # challenger threshold re-tuned on its own early-stopping slice (never on August)
    thr_chal, _, _ = evaluate.cost_optimal_threshold(es[config.TARGET].to_numpy(), es["amount"].to_numpy(),
                                                     chal.predict_proba(pre2.transform(model_inputs(es)))[:, 1])
    r_champ = evaluate.full_report(y_aug, amt, s_champ, meta["thresholds"]["review"], with_ci=False)
    r_chal = evaluate.full_report(y_aug, amt, s_chal, thr_chal, with_ci=False)
    promote = (r_chal["pr_auc"] - r_champ["pr_auc"] >= 0.02) and (r_chal["business_cost_inr"] <= r_champ["business_cost_inr"])
    by_type = {}
    for name, sc, thr in [("champion", s_champ, meta["thresholds"]["review"]), ("challenger", s_chal, thr_chal)]:
        f = sc >= thr
        by_type[name] = {ft: float(f[(aug["fraud_type"] == ft).to_numpy()].mean())
                         for ft in ["account_takeover", "card_testing", "skimming", "stealth"]}
    res = {"weekly_champion_pr_auc": weekly, "retrain_trigger_pr_auc": trigger,
           "challenger_train_window": [str(tr[config.TIME_COL].min()), str(tr[config.TIME_COL].max())],
           "august_eval": {"champion": r_champ, "challenger": r_chal}, "recall_by_type_august": by_type,
           "promotion_gate": "challenger PR-AUC >= champion + 0.02 AND cost <= champion",
           "promote_challenger": bool(promote)}
    (config.REPORT_DIR / "retrain_experiment.json").write_text(json.dumps(res, indent=2))
    log.info("AUG champion PR-AUC=%.3f cost=%.0f | challenger PR-AUC=%.3f cost=%.0f | promote=%s",
             r_champ["pr_auc"], r_champ["business_cost_inr"], r_chal["pr_auc"], r_chal["business_cost_inr"], promote)

    # ---------------------------------------------------------- figures
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=200)
    xs = [pd.Timestamp(w["week"]) for w in weekly]
    ax.plot(xs, [w["pr_auc"] for w in weekly], marker="o", ms=5, color=C_LGBM, lw=2, label="Champion weekly PR-AUC")
    ax.axhline(trigger, color=C_LR, lw=1.2, ls="--")
    ax.text(xs[0], trigger - 0.05, f"retrain trigger (80% of test PR-AUC = {trigger:.2f})", fontsize=7.5, color=TEXT2)
    ax.axvspan(pd.Timestamp(config.DRIFT_START), xs[-1] + pd.Timedelta(days=7), color="#f2f2f2", zorder=0)
    ax.text(pd.Timestamp(config.DRIFT_START) + pd.Timedelta(days=1), 1.0, "drifted traffic (Jul-Aug)",
            fontsize=7.5, color=TEXT2, va="top")
    ax.scatter([pd.Timestamp(aug_start) + pd.Timedelta(days=14)], [r_chal["pr_auc"]], s=60, marker="D",
               color="#00b894", zorder=5, edgecolor="white", label=f"Retrained challenger on Aug ({r_chal['pr_auc']:.2f})")
    ax.set_ylim(0, 1.05)
    _style(ax, "Delayed-label performance monitoring", None, "PR-AUC (weekly)")
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "fig_weekly_pr_auc.png")
    plt.close(fig)

    ctrl = json.loads((config.REPORT_DIR / "drift_control_june.json").read_text())
    drf = json.loads((config.REPORT_DIR / "drift_drift_jul_aug.json").read_text())
    feats = [r["feature"] for r in drf["features"]] + ["model_score"]
    pc = [r["psi"] for r in ctrl["features"]] + [ctrl["score"]["psi"]]
    pd_ = [r["psi"] for r in drf["features"]] + [drf["score"]["psi"]]
    order = np.argsort(pd_)
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    yy = np.arange(len(feats))
    ax.barh(yy + 0.2, np.array(pc)[order], height=0.38, color=C_GRAY, label="Control: June (no drift)")
    ax.barh(yy - 0.2, np.array(pd_)[order], height=0.38, color=C_LGBM, label="Drifted: Jul-Aug")
    ax.set_yticks(yy, np.array(feats)[order], fontsize=8)
    for v, lab in ((PSI_WARN, "WARN 0.10"), (PSI_ALERT, "ALERT 0.25")):
        ax.axvline(v, color=C_LR, lw=1, ls="--")
        ax.text(v, len(feats) - 0.4, f" {lab}", fontsize=7.5, color=TEXT2)
    _style(ax, "Population Stability Index by feature", "PSI")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "fig_psi.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
