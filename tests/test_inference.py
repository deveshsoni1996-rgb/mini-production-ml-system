"""Inference-integrity tests: artifact checks, determinism, batch/online parity."""
import shutil

import numpy as np
import pandas as pd
import pytest

from serving.inference import ArtifactError, FraudScorer
from serving.predict_batch import run
from src import config


@pytest.fixture(scope="module")
def scorer():
    return FraudScorer.load()


def test_artifacts_load_with_valid_checksums(scorer):
    assert scorer.version and 0 < scorer.review_threshold <= scorer.block_threshold < 1


def test_tampered_artifact_is_rejected(tmp_path):
    for f in config.ARTIFACT_DIR.iterdir():
        shutil.copy(f, tmp_path / f.name)
    with open(tmp_path / "model.joblib", "ab") as fh:
        fh.write(b"tamper")
    with pytest.raises(ArtifactError, match="checksum"):
        FraudScorer.load(tmp_path)


def test_scores_are_deterministic_and_bounded(scorer):
    df = pd.read_csv(config.DATA_DIR / "sample_batch.csv").head(200)
    a, b = scorer.score_frame(df), scorer.score_frame(df)
    np.testing.assert_array_equal(a, b)
    assert ((a >= 0) & (a <= 1)).all()


def test_row_order_independence(scorer):
    df = pd.read_csv(config.DATA_DIR / "sample_batch.csv").head(300)
    a = scorer.score_frame(df)
    b = scorer.score_frame(df.iloc[::-1])[::-1]
    np.testing.assert_allclose(a, b)


def test_batch_cli_end_to_end(tmp_path, scorer):
    out = tmp_path / "scores.csv"
    stats = run(config.DATA_DIR / "sample_batch.csv", out, 500, config.ARTIFACT_DIR)
    assert stats["rejected"] == 5 and stats["scored"] == 2000
    res = pd.read_csv(out)
    assert res["transaction_id"].is_unique
    rej = pd.read_csv(out.with_suffix(".rejects.csv"))
    assert set(rej["reject_reason"].str.rstrip(";")) >= {"bad_timestamp", "invalid_channel", "duplicate_id"}
    # batch output == direct scorer output (online/batch parity)
    src = pd.read_csv(config.DATA_DIR / "sample_batch.csv")
    src = src[src["transaction_id"].isin(res["transaction_id"])].drop_duplicates("transaction_id").head(50)
    direct = np.round(scorer.score_frame(src), 6)
    merged = res.set_index("transaction_id").loc[src["transaction_id"], "fraud_probability"].to_numpy()
    np.testing.assert_allclose(direct, merged, atol=1e-6)
