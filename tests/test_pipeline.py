"""Leakage-prevention and pipeline-correctness tests (run on a tiny generated dataset)."""
import numpy as np
import pandas as pd

from src import config
from src.data_pipeline import build_preprocessor, model_inputs, temporal_split
from src.leakage_audit import point_in_time_check


def test_temporal_split_has_no_overlap(small_dataset):
    tr, va, te = temporal_split(small_dataset)
    assert tr[config.TIME_COL].max() < va[config.TIME_COL].min()
    assert va[config.TIME_COL].max() < te[config.TIME_COL].min()
    assert len(tr) + len(va) + len(te) == len(small_dataset)


def test_velocity_features_are_point_in_time(small_dataset):
    assert point_in_time_check(small_dataset, n=150)[0]["status"] == "PASS"


def test_first_transaction_has_no_history(small_dataset):
    first = small_dataset.sort_values(config.TIME_COL).groupby("customer_id").head(1)
    assert (first["cust_txn_count_24h"] == 0).all()
    assert first["cust_avg_amount_30d"].isna().all()


def test_post_event_columns_never_reach_model(small_dataset):
    X = model_inputs(small_dataset)
    for c in config.POST_EVENT_COLS + [config.TARGET, "fraud_type"]:
        assert c not in X.columns


def test_preprocessor_learns_only_from_train(small_dataset):
    tr, va, _ = temporal_split(small_dataset)
    pre = build_preprocessor().fit(model_inputs(tr))
    imp = pre.named_steps["columns"].named_transformers_["num"].named_steps["impute"]
    derived = pre.named_steps["winsorize"].transform(pre.named_steps["derive"].transform(model_inputs(tr)))
    np.testing.assert_allclose(imp.statistics_, derived[config.MODEL_NUMERIC].median().to_numpy())
    # transforming val must not change the fitted state
    before = imp.statistics_.copy()
    pre.transform(model_inputs(va))
    np.testing.assert_array_equal(before, imp.statistics_)


def test_preprocessor_handles_unseen_and_missing(small_dataset):
    tr, _, _ = temporal_split(small_dataset)
    pre = build_preprocessor().fit(model_inputs(tr))
    row = model_inputs(tr.head(1)).copy()
    row["merchant_category"] = "never_seen_before"
    row["distance_from_home_km"] = np.nan
    row["amount"] = 1e9
    out = pre.transform(row)
    assert np.isfinite(out).all()


def test_generator_is_deterministic():
    from src.generate_data import DEFAULT_PARAMS, generate
    p = {**DEFAULT_PARAMS, "n_customers": 50}
    pd.testing.assert_frame_equal(generate(p, 1), generate(p, 1))
