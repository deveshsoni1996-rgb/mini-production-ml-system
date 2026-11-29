"""Create small, committed sample inputs for the README examples and tests.

    python -m scripts.make_samples
Writes:
    data/sample_request.json   one high-risk transaction for curl
    data/sample_batch.csv      2,000 unseen June transactions (labels removed)
                               + 5 deliberately malformed rows to show reject handling
"""
from __future__ import annotations

import json

import pandas as pd

from src import config


def main() -> None:
    df = pd.read_parquet(config.FEATURES_PATH)
    june = df[df[config.TIME_COL] >= config.VAL_END]
    cols = [config.ID_COL, "customer_id"] + config.RAW_INPUT_COLS
    batch = june.sample(2000, random_state=7)[cols].copy()
    batch[config.TIME_COL] = batch[config.TIME_COL].astype(str)
    bad = batch.head(5).copy().astype({"amount": float})
    bad[config.ID_COL] = [f"BAD{i}" for i in range(5)]
    bad.loc[bad.index[0], "amount"] = -100            # negative amount
    bad.loc[bad.index[1], config.TIME_COL] = "not-a-date"  # unparsable timestamp
    bad.loc[bad.index[2], "channel"] = "telepathy"     # invalid enum
    bad.loc[bad.index[3], "amount"] = 5e9              # absurd outlier above hard cap
    bad.loc[bad.index[4], config.ID_COL] = batch.iloc[10][config.ID_COL]  # duplicate id
    batch = pd.concat([batch, bad])
    batch.to_csv(config.DATA_DIR / "sample_batch.csv", index=False)

    req = {
        "transaction_id": "T00000000demo", "customer_id": "C00042",
        "timestamp": "2026-06-15T02:14:00+05:30", "amount": 48999.0,
        "merchant_category": "electronics", "channel": "online", "device_type": "web",
        "country": "AE", "home_country": "IN", "card_present": False, "is_new_device": True,
        "distance_from_home_km": 2650.0, "account_age_days": 41.5,
        "cust_txn_count_1h": 3, "cust_txn_count_24h": 4,
        "cust_avg_amount_30d": 1850.0, "secs_since_last_txn": 95.0,
    }
    (config.DATA_DIR / "sample_request.json").write_text(json.dumps(req, indent=2))
    print("wrote data/sample_batch.csv (2005 rows) and data/sample_request.json")


if __name__ == "__main__":
    main()
