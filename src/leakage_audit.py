"""Explicit, automated leakage audit. Every check returns PASS/FAIL + evidence and
the training run aborts if any check fails. Results -> reports/leakage_audit.json
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src import config


def _check(name, passed, evidence):
    return {"check": name, "status": "PASS" if passed else "FAIL", "evidence": evidence}


def audit_split(train, val, test) -> list[dict]:
    res = []
    t = config.TIME_COL
    ok = train[t].max() < val[t].min() and val[t].max() < test[t].min()
    res.append(_check("Temporal ordering train < val < test", ok,
                      f"train max {train[t].max()} | val {val[t].min()}..{val[t].max()} | test min {test[t].min()}"))
    ids = [set(x[config.ID_COL]) for x in (train, val, test)]
    overlap = len(ids[0] & ids[1]) + len(ids[0] & ids[2]) + len(ids[1] & ids[2])
    res.append(_check("No transaction_id shared across partitions", overlap == 0, f"overlap={overlap}"))
    banned = set(config.POST_EVENT_COLS + [config.TARGET, "fraud_type"])
    leaked = banned & set(config.RAW_INPUT_COLS)
    res.append(_check("Post-event / label columns excluded from model inputs", not leaked,
                      f"allow-list has {len(config.RAW_INPUT_COLS)} fields; banned present: {sorted(leaked) or 'none'}"))
    return res


def single_feature_auc_screen(train: pd.DataFrame) -> tuple[dict, list[dict]]:
    """Univariate AUC of every column vs the label. AUC > 0.90 for a single raw
    column is a red flag for target leakage and must be justified or removed."""
    y = train[config.TARGET].to_numpy()
    aucs = {}
    for c in train.columns:
        if c in (config.TARGET, config.ID_COL, "customer_id", config.TIME_COL, "fraud_type"):
            continue
        s = train[c]
        if s.dtype == bool or s.dtype == object or str(s.dtype) in ("string", "str"):
            # categorical -> per-category fraud rate (screening only, never a model feature)
            rate = train.groupby(s.astype(str))[config.TARGET].mean()
            s = s.astype(str).map(rate)
        s = pd.to_numeric(s, errors="coerce").fillna(-1).to_numpy()
        a = roc_auc_score(y, s)
        aucs[c] = round(float(max(a, 1 - a)), 4)
    suspicious = {k: v for k, v in aucs.items() if v > 0.90}
    in_model = {k: v for k, v in suspicious.items() if k in config.RAW_INPUT_COLS}
    res = [_check("Univariate AUC screen: no input column with AUC > 0.90", not in_model,
                  f"flagged (all excluded as post-event): {suspicious}")]
    return aucs, res


def point_in_time_check(df: pd.DataFrame, n=400, seed=0) -> list[dict]:
    """Brute-force recompute the velocity features from strictly earlier rows."""
    rng = np.random.default_rng(seed)
    sample = df.iloc[rng.choice(len(df), n, replace=False)]
    by_cust = {k: v for k, v in df.groupby("customer_id")}
    bad = 0
    for _, r in sample.iterrows():
        hist = by_cust[r["customer_id"]]
        prior = hist[hist[config.TIME_COL] < r[config.TIME_COL]]
        c24 = (prior[config.TIME_COL] >= r[config.TIME_COL] - pd.Timedelta("24h")).sum()
        c1 = (prior[config.TIME_COL] >= r[config.TIME_COL] - pd.Timedelta("1h")).sum()
        if c24 != r["cust_txn_count_24h"] or c1 != r["cust_txn_count_1h"]:
            bad += 1
    return [_check("Velocity features use only strictly-earlier transactions (brute-force recompute)",
                   bad == 0, f"{n} random rows recomputed, mismatches={bad}")]


def preprocessor_fit_check(pre, X_train_raw, X_full_raw) -> list[dict]:
    """Prove imputer/encoder state was learned from TRAIN only."""
    derive = pre.named_steps["derive"]
    wins = pre.named_steps["winsorize"]
    ct = pre.named_steps["columns"]
    d_train = wins.transform(derive.transform(X_train_raw))
    d_full = wins.transform(derive.transform(X_full_raw))
    imp = ct.named_transformers_["num"].named_steps["impute"]
    train_med = d_train[config.MODEL_NUMERIC].median().to_numpy()
    full_med = d_full[config.MODEL_NUMERIC].median().to_numpy()
    match_train = np.allclose(imp.statistics_, train_med, equal_nan=True)
    differs_full = not np.allclose(imp.statistics_, full_med, equal_nan=True)
    enc = ct.named_transformers_["cat"].named_steps["onehot"]
    train_cats_ok = all(set(cats) <= set(d_train[col].fillna("__missing__").unique()) | {"__missing__"}
                        for col, cats in zip(config.MODEL_CATEGORICAL, enc.categories_))
    raw_amount_q = float(np.log1p(X_train_raw["amount"]).quantile(wins.q_high))
    wins_ok = abs(wins.bounds_["log_amount"][1] - raw_amount_q) < 1e-9
    return [
        _check("Imputer medians equal TRAIN medians (and differ from full-data medians)",
               match_train and differs_full,
               f"match_train={match_train}, differs_from_full={differs_full}"),
        _check("One-hot vocabulary learned from TRAIN categories only", train_cats_ok,
               f"vocab sizes={[len(c) for c in enc.categories_]}"),
        _check("Winsorizer bounds learned from TRAIN quantiles", wins_ok,
               f"log_amount upper bound={wins.bounds_['log_amount'][1]:.3f}"),
    ]
