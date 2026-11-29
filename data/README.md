# data/

Synthetic data is generated deterministically (seed 42) — no download needed:

```bash
make data      # writes transactions_raw / _features (.parquet) for Jan–Jun and drifted Jul–Aug
```

Committed here (small):
- `sample_request.json` — one high-risk transaction for `curl` examples
- `sample_batch.csv` — 2,000 unseen June transactions (labels removed) + 5 malformed rows that the batch CLI must reject

Raw schema: `transaction_id, customer_id, timestamp, amount, merchant_category, channel, device_type, country,
home_country, distance_from_home_km, is_new_device, card_present, account_age_days, is_fraud, fraud_type,
chargeback_received*, review_outcome*` (\* post-event columns: deliberately leaky, excluded by the leakage audit).
