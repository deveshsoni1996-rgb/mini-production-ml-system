"""Central configuration: paths, split cut-offs, feature contract and business costs.

Every other module imports from here so that training, batch scoring, the REST
API and the drift monitor all agree on a single feature contract.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"

RAW_PATH = DATA_DIR / "transactions_raw.parquet"
FEATURES_PATH = DATA_DIR / "transactions_features.parquet"
DRIFT_RAW_PATH = DATA_DIR / "transactions_drift_raw.parquet"
DRIFT_FEATURES_PATH = DATA_DIR / "transactions_drift_features.parquet"

SEED = 42

# --------------------------------------------------------------------------- #
# Temporal split (strict time cut-offs -> no look-ahead bias)
#   train : 2026-01-01 .. 2026-04-30   (4 months)
#   val   : 2026-05-01 .. 2026-05-31   (1 month, threshold + early stopping)
#   test  : 2026-06-01 .. 2026-06-30   (1 month, touched exactly once)
# --------------------------------------------------------------------------- #
DATA_START = "2026-01-01"
DATA_END = "2026-07-01"          # exclusive
TRAIN_END = "2026-05-01"         # exclusive
VAL_END = "2026-06-01"           # exclusive
DRIFT_START = "2026-07-01"
DRIFT_END = "2026-09-01"

ID_COL = "transaction_id"
TIME_COL = "timestamp"
TARGET = "is_fraud"

# Columns that only exist AFTER the transaction outcome is known.
# They must never reach the model (explicitly checked by the leakage audit).
POST_EVENT_COLS = ["chargeback_received", "review_outcome"]

# Raw request fields the serving layer accepts (the online feature contract).
CATEGORICAL_INPUTS = ["merchant_category", "channel", "device_type", "country", "home_country"]
NUMERIC_INPUTS = [
    "amount",
    "distance_from_home_km",
    "account_age_days",
    "cust_txn_count_1h",
    "cust_txn_count_24h",
    "cust_avg_amount_30d",
    "secs_since_last_txn",
]
BOOL_INPUTS = ["card_present", "is_new_device"]
RAW_INPUT_COLS = [TIME_COL] + CATEGORICAL_INPUTS + NUMERIC_INPUTS + BOOL_INPUTS

# Model features produced by src.features.FeatureDeriver (inside the pipeline).
MODEL_NUMERIC = [
    "log_amount",
    "amount_to_avg_ratio",
    "log_distance",
    "account_age_days",
    "cust_txn_count_1h",
    "cust_txn_count_24h",
    "log_secs_since_last",
    "hour_sin",
    "hour_cos",
    "is_night",
    "is_weekend",
    "is_foreign",
    "card_present",
    "is_new_device",
]
MODEL_CATEGORICAL = ["merchant_category", "channel", "device_type", "country"]

# --------------------------------------------------------------------------- #
# Business cost model (INR) used for threshold selection
#   - Missed fraud (FN): the full transaction amount is lost via chargeback.
#   - Flagged transaction (TP or FP): analyst review + customer friction.
# --------------------------------------------------------------------------- #
COST_REVIEW_INR = 250.0
BLOCK_TARGET_PRECISION = 0.90     # auto-block band must be >= 90% precise on val

MODEL_NAME = "fraud-lgbm"
