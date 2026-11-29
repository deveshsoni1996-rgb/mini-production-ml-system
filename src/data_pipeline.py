"""Ingestion, point-in-time feature engineering, leak-free temporal split and the
(train-only) preprocessing pipeline.

Leakage safeguards implemented here
-----------------------------------
1. Behavioural aggregates (velocity, rolling spend) use ``closed="left"`` time
   windows: a row only ever sees *strictly earlier* transactions of the same
   customer - exactly what an online feature store can serve at decision time.
2. The split is by time cut-off (train < May < Jun); no shuffling.
3. Post-event columns (chargeback, review outcome) are dropped by an explicit
   allow-list of model inputs, never by "drop what looks bad".
4. Imputers / scalers / encoders / winsorizer are fitted on the train partition
   only, then merely ``transform``-ed on val / test / live traffic.

Usage:
    python -m src.data_pipeline            # builds data/transactions_features.parquet
    python -m src.data_pipeline --drift    # same for the drifted traffic
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.features import FeatureDeriver, Winsorizer

log = logging.getLogger("data_pipeline")


def load_raw(path=config.RAW_PATH) -> pd.DataFrame:
    df = pd.read_parquet(path)
    required = {config.ID_COL, config.TIME_COL, config.TARGET, "customer_id", "amount"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"raw data missing columns: {missing}")
    if df[config.ID_COL].duplicated().any():
        raise ValueError("duplicate transaction_id in raw data")
    return df


def add_point_in_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Customer behavioural aggregates computed ONLY from strictly-earlier rows."""
    df = df.sort_values(["customer_id", config.TIME_COL, config.ID_COL]).reset_index(drop=True)
    g = df.set_index(config.TIME_COL).groupby("customer_id", sort=False)["amount"]
    df["cust_txn_count_1h"] = g.rolling("1h", closed="left", min_periods=0).count().to_numpy()
    df["cust_txn_count_24h"] = g.rolling("24h", closed="left", min_periods=0).count().to_numpy()
    df["cust_avg_amount_30d"] = g.rolling("30D", closed="left", min_periods=1).mean().to_numpy()
    df["secs_since_last_txn"] = df.groupby("customer_id")[config.TIME_COL].diff().dt.total_seconds()
    return df.sort_values([config.TIME_COL, config.ID_COL]).reset_index(drop=True)


def temporal_split(df: pd.DataFrame):
    t = df[config.TIME_COL]
    train = df[t < config.TRAIN_END]
    val = df[(t >= config.TRAIN_END) & (t < config.VAL_END)]
    test = df[t >= config.VAL_END]
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def model_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Explicit allow-list: only fields available at authorisation time."""
    return df[config.RAW_INPUT_COLS].copy()


def build_preprocessor() -> Pipeline:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="__missing__")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30,
                                 sparse_output=False)),
    ])
    ct = ColumnTransformer([
        ("num", numeric, config.MODEL_NUMERIC),
        ("cat", categorical, config.MODEL_CATEGORICAL),
    ], verbose_feature_names_out=False)
    return Pipeline([
        ("derive", FeatureDeriver()),
        # clip only continuous, heavy-tailed inputs; count features are left intact
        ("winsorize", Winsorizer(columns=["log_amount", "amount_to_avg_ratio", "log_distance"],
                                 q_low=0.0001, q_high=0.9999)),
        ("columns", ct),
    ])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--drift", action="store_true")
    args = ap.parse_args()
    src, dst = (config.DRIFT_RAW_PATH, config.DRIFT_FEATURES_PATH) if args.drift else (config.RAW_PATH, config.FEATURES_PATH)
    df = add_point_in_time_features(load_raw(src))
    df.to_parquet(dst, index=False)
    log.info("wrote %s rows=%d", dst.name, len(df))
    if not args.drift:
        tr, va, te = temporal_split(df)
        for name, part in [("train", tr), ("val", va), ("test", te)]:
            log.info("%-5s rows=%7d fraud=%4d (%.3f%%) %s -> %s", name, len(part), part[config.TARGET].sum(),
                     100 * part[config.TARGET].mean(), part[config.TIME_COL].min(), part[config.TIME_COL].max())


if __name__ == "__main__":
    main()
