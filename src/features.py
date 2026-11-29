"""Feature derivation shared by training, batch scoring and the REST API.

The derivation lives *inside* the serialized sklearn pipeline, so the exact same
code path transforms training rows and live requests (no train/serve skew).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src import config


class FeatureDeriver(BaseEstimator, TransformerMixin):
    """Stateless raw-input -> model-feature mapping (row-wise, no lookups)."""

    def fit(self, X, y=None):  # noqa: D401 - sklearn API
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        # Built as a dict of numpy arrays + ONE DataFrame constructor: ~6x faster
        # on single-row requests than column-by-column pandas assignment.
        ts = pd.to_datetime(X[config.TIME_COL], errors="coerce")
        if getattr(ts.dt, "tz", None) is not None:
            ts = ts.dt.tz_convert(None)
        hour = (ts.dt.hour + ts.dt.minute / 60.0).to_numpy(dtype=float)
        dow = ts.dt.dayofweek.to_numpy(dtype=float)

        def num(c):
            return pd.to_numeric(X[c], errors="coerce").to_numpy(dtype=float)

        amount, avg = num("amount"), num("cust_avg_amount_30d")
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(avg > 0, amount / avg, np.nan)
            cols = {
                "log_amount": np.log1p(amount),
                "amount_to_avg_ratio": ratio,
                "log_distance": np.log1p(num("distance_from_home_km")),
                "account_age_days": num("account_age_days"),
                "cust_txn_count_1h": num("cust_txn_count_1h"),
                "cust_txn_count_24h": num("cust_txn_count_24h"),
                "log_secs_since_last": np.log1p(num("secs_since_last_txn")),
                "hour_sin": np.sin(2 * np.pi * hour / 24),
                "hour_cos": np.cos(2 * np.pi * hour / 24),
                "is_night": ((hour >= 0) & (hour < 6)).astype(float),
                "is_weekend": (dow >= 5).astype(float),
                "is_foreign": (X["country"].astype(str).to_numpy() != X["home_country"].astype(str).to_numpy()).astype(float),
                "card_present": X["card_present"].to_numpy(dtype=float),
                "is_new_device": X["is_new_device"].to_numpy(dtype=float),
            }
        for c in config.MODEL_CATEGORICAL:
            v = X[c].to_numpy(dtype=object).copy()
            missing = pd.isna(v)
            v[~missing] = v[~missing].astype(str)
            v[missing] = np.nan
            cols[c] = v
        return pd.DataFrame(cols, index=X.index)[config.MODEL_NUMERIC + config.MODEL_CATEGORICAL]

    def get_feature_names_out(self, input_features=None):
        return np.array(config.MODEL_NUMERIC + config.MODEL_CATEGORICAL, dtype=object)


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clips numeric columns to [q_low, q_high] learned on the TRAINING split only.

    Protects the model from extreme outliers (e.g. a 10^8 INR amount) that lie
    far outside anything seen in training.
    """

    def __init__(self, columns=None, q_low: float = 0.001, q_high: float = 0.999):
        self.columns = columns
        self.q_low = q_low
        self.q_high = q_high

    def fit(self, X: pd.DataFrame, y=None):
        cols = self.columns or list(X.select_dtypes("number").columns)
        self.bounds_ = {c: (float(X[c].quantile(self.q_low)), float(X[c].quantile(self.q_high))) for c in cols}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cols = {c: X[c].to_numpy() for c in X.columns}
        for c, (lo, hi) in self.bounds_.items():
            cols[c] = np.clip(cols[c].astype(float), lo, hi)
        return pd.DataFrame(cols, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def heuristic_rule_score(df: pd.DataFrame) -> np.ndarray:
    """Transparent rule-based risk score in [0, 1] (the interpretable baseline).

    Also used as the *fallback scorer* in production when the ML model is
    unavailable: it needs no artifacts and no fitted state, only raw fields.
    """
    amount = pd.to_numeric(df["amount"], errors="coerce").fillna(0).to_numpy()
    avg = pd.to_numeric(df["cust_avg_amount_30d"], errors="coerce").to_numpy()
    ratio = np.where(np.isfinite(avg) & (avg > 0), amount / np.where(avg > 0, avg, 1), 1.0)
    ts = pd.to_datetime(df[config.TIME_COL], errors="coerce")
    hour = ts.dt.hour.fillna(12).to_numpy()
    c1h = pd.to_numeric(df["cust_txn_count_1h"], errors="coerce").fillna(0).to_numpy()
    foreign = (df["country"].astype(str) != df["home_country"].astype(str)).to_numpy()
    new_dev = df["is_new_device"].astype(bool).to_numpy()
    online = (df["channel"].astype(str) == "online").to_numpy()

    score = (
        0.30 * (ratio > 4)
        + 0.20 * (c1h >= 3)
        + 0.20 * new_dev
        + 0.15 * foreign
        + 0.10 * (hour < 6)
        + 0.05 * online
    )
    return np.clip(score, 0, 1).astype(float)
