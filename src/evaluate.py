"""Metric calculations, business-cost analysis and evaluation plots.

Why these metrics (not accuracy)
--------------------------------
With ~0.6% fraud, a model that approves everything is 99.4% "accurate" and
worthless. We therefore report:

* **PR-AUC (average precision)** - primary ranking metric; its no-skill value is
  the prevalence (~0.006), so gains are visible, unlike ROC-AUC.
* **Recall @ Precision >= 90%** - how much fraud can be auto-blocked safely.
* **Precision / Recall / F1 (fraud class) and F1-macro** at the deployed threshold.
* **Expected business cost (INR)** - missed fraud costs its amount (chargeback),
  every flagged transaction costs a review (INR 250). The deployed threshold is
  the one minimising this cost on the validation month.
* **Fraud-amount recall** - share of fraudulent rupees intercepted.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score, brier_score_loss, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)

from src import config  # noqa: E402

# Validated categorical palette (fixed order) + text inks
C_LGBM, C_LR, C_RULE, C_GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def business_cost(y, amount, flagged, review_cost=config.COST_REVIEW_INR) -> float:
    y = np.asarray(y).astype(bool)
    flagged = np.asarray(flagged).astype(bool)
    missed = amount[y & ~flagged].sum()
    return float(missed + review_cost * flagged.sum())


def cost_curve(y, amount, scores, thresholds):
    return np.array([business_cost(y, amount, scores >= t) for t in thresholds])


def cost_optimal_threshold(y, amount, scores):
    grid = np.unique(np.quantile(scores, np.linspace(0.90, 0.99999, 600)))
    costs = cost_curve(y, amount, scores, grid)
    i = int(np.argmin(costs))
    return float(grid[i]), grid, costs


def threshold_for_precision(y, scores, target):
    p, r, t = precision_recall_curve(y, scores)
    ok = np.where(p[:-1] >= target)[0]
    if len(ok) == 0:
        return float(t[-1])
    return float(t[ok[0]])


def recall_at_precision(y, scores, target=0.90) -> float:
    p, r, _ = precision_recall_curve(y, scores)
    ok = r[p >= target]
    return float(ok.max()) if len(ok) else 0.0


def bootstrap_ci(y, scores, fn=average_precision_score, n=500, seed=0):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        vals.append(fn(y[idx], scores[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def full_report(y, amount, scores, threshold, with_ci=True) -> dict:
    y = np.asarray(y)
    flag = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, flag, labels=[0, 1]).ravel()
    fraud_amt = amount[y == 1].sum()
    out = {
        "pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "brier": float(brier_score_loss(y, np.clip(scores, 0, 1))),
        "recall_at_p90": recall_at_precision(y, scores, 0.90),
        "threshold": float(threshold),
        "precision": float(precision_score(y, flag, zero_division=0)),
        "recall": float(recall_score(y, flag, zero_division=0)),
        "f1": float(f1_score(y, flag, zero_division=0)),
        "f1_macro": float(f1_score(y, flag, average="macro", zero_division=0)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "flag_rate": float(flag.mean()),
        "fraud_amount_recall": float(amount[(y == 1) & flag].sum() / fraud_amt) if fraud_amt else 0.0,
        "business_cost_inr": business_cost(y, amount, flag),
        "cost_no_model_inr": business_cost(y, amount, np.zeros_like(flag)),
    }
    out["cost_saving_vs_no_model_pct"] = 100 * (1 - out["business_cost_inr"] / out["cost_no_model_inr"])
    if with_ci:
        lo, hi = bootstrap_ci(y, scores)
        out["pr_auc_ci95"] = [lo, hi]
    return out


# ----------------------------------------------------------------------------- plots
def _style(ax, title=None, xlabel=None, ylabel=None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", color=TEXT, fontsize=11, fontweight="bold", pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)


def plot_pr_curves(y, curves: dict, prevalence: float, path):
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    colors = {"LightGBM": C_LGBM, "Logistic Regression": C_LR, "Heuristic rule": C_RULE}
    for name, s in curves.items():
        p, r, _ = precision_recall_curve(y, s)
        ap = average_precision_score(y, s)
        ax.plot(r, p, lw=2, color=colors.get(name, C_GRAY), label=f"{name}  (PR-AUC {ap:.3f})",
                drawstyle="steps-post")
    ax.axhline(prevalence, color=C_GRAY, lw=1.2, ls="--", label=f"No-skill / dummy ({prevalence:.4f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    _style(ax, "Precision-Recall on held-out June test month", "Recall (share of fraud caught)", "Precision")
    ax.legend(frameon=False, fontsize=8, loc="lower left", labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_cost_curve(grid, costs, chosen, no_model_cost, path):
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    ax.plot(grid, costs / 1e5, color=C_LGBM, lw=2)
    ax.axhline(no_model_cost / 1e5, color=C_GRAY, lw=1.2, ls="--")
    ax.text(grid.min(), no_model_cost / 1e5, " no model (approve all)", va="bottom", color=TEXT2, fontsize=8)
    i = int(np.argmin(costs))
    ax.scatter([chosen], [costs[i] / 1e5], s=40, color=C_LGBM, zorder=5, edgecolor="white", linewidth=1.5)
    ax.annotate(f"chosen threshold {chosen:.3f}\ncost INR {costs[i] / 1e5:.2f} lakh", (chosen, costs[i] / 1e5),
                xytext=(12, 18), textcoords="offset points", fontsize=8, color=TEXT,
                arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
    ax.set_xscale("log")
    _style(ax, "Validation (May): business cost vs decision threshold", "Score threshold (log scale)",
           "Total cost (INR lakh)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_importance(names, gains, path, top=15):
    order = np.argsort(gains)[::-1][:top][::-1]
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    vals = np.asarray(gains)[order] / np.sum(gains) * 100
    ax.barh(np.asarray(names)[order], vals, color=C_LGBM, height=0.6)
    for yv, v in enumerate(vals):
        ax.text(v + 0.3, yv, f"{v:.1f}%", va="center", fontsize=7.5, color=TEXT2)
    _style(ax, "LightGBM feature importance (share of total gain)", "% of total split gain")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_recall_by_type(types: dict, path):
    fig, ax = plt.subplots(figsize=(6.4, 2.8), dpi=200)
    names = list(types.keys())
    vals = [types[k]["recall"] * 100 for k in names]
    ax.bar(names, vals, color=C_LGBM, width=0.55)
    for x, (v, k) in enumerate(zip(vals, names)):
        ax.text(x, v + 2, f"{v:.0f}%  (n={types[k]['n']})", ha="center", fontsize=8, color=TEXT)
    ax.set_ylim(0, 115)
    _style(ax, "Test recall by fraud typology (review threshold)", None, "Recall %")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_confusion(cm, path):
    fig, ax = plt.subplots(figsize=(3.6, 3.0), dpi=200)
    ax.imshow(np.log1p(cm), cmap="Blues")
    labels = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{labels[i][j]}\n{cm[i, j]:,}", ha="center", va="center", fontsize=10,
                    color="white" if np.log1p(cm[i, j]) > np.log1p(cm).max() * 0.6 else TEXT)
    ax.set_xticks([0, 1], ["Allow", "Flag"])
    ax.set_yticks([0, 1], ["Genuine", "Fraud"])
    ax.set_title("Test confusion matrix", loc="left", fontsize=10, color=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
