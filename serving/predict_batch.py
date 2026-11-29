"""Production-style batch scoring CLI.

    python -m serving.predict_batch --input data/sample_batch.csv --output outputs/scores.csv

* Accepts CSV or Parquet of unseen transactions (raw input contract).
* Row-level validation: invalid rows are NOT silently dropped - they go to a
  `<output>.rejects.csv` file with a reason column.
* Vectorized, chunked inference through the same FraudScorer as the API.
* Logs execution status and throughput (records/sec); exits non-zero on failure.
* Output keeps the record ID: transaction_id, fraud_probability, decision,
  scoring_source, model_version, scored_at_utc.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from serving.inference import ArtifactError, FraudScorer, fallback_scores
from src import config

log = logging.getLogger("predict_batch")
REQUIRED = [config.ID_COL, config.TIME_COL, "amount", "merchant_category", "channel", "device_type",
            "country", "home_country", "card_present"]
CHANNELS = {"pos", "contactless", "online", "atm"}


def read_any(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix in (".csv", ".txt"):
        return pd.read_csv(path)
    raise ValueError(f"unsupported input format: {path.suffix}")


def validate(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"input missing required columns: {missing}")
    for c in config.RAW_INPUT_COLS:
        if c not in df.columns:
            df[c] = np.nan
    if "is_new_device" in df and df["is_new_device"].isna().all():
        df["is_new_device"] = False
    df[config.TIME_COL] = pd.to_datetime(df[config.TIME_COL], errors="coerce")
    amount = pd.to_numeric(df["amount"], errors="coerce")
    reasons = pd.Series("", index=df.index)
    reasons[df[config.ID_COL].isna()] += "missing_id;"
    reasons[df[config.TIME_COL].isna()] += "bad_timestamp;"
    reasons[~(amount > 0) | (amount > 10_000_000)] += "amount_out_of_bounds;"
    reasons[~df["channel"].isin(CHANNELS)] += "invalid_channel;"
    reasons[df[config.ID_COL].duplicated(keep="first")] += "duplicate_id;"
    bad = reasons != ""
    rejects = df.loc[bad, [config.ID_COL]].assign(reject_reason=reasons[bad])
    return df.loc[~bad].copy(), rejects


def run(input_path: Path, output_path: Path, chunk_size: int, artifact_dir: Path) -> dict:
    t0 = time.perf_counter()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = read_any(input_path)
    n_in = len(df)
    log.info("read %d records from %s", n_in, input_path)
    good, rejects = validate(df)
    if len(rejects):
        rej_path = output_path.with_suffix(".rejects.csv")
        rejects.to_csv(rej_path, index=False)
        log.warning("%d invalid rows written to %s", len(rejects), rej_path)

    try:
        scorer = FraudScorer.load(artifact_dir)
        version, source = scorer.version, "model"
    except ArtifactError as exc:
        log.error("model unavailable (%s) - scoring with fallback rule", exc)
        scorer, version, source = None, "fallback", "fallback_rule"

    t_score = time.perf_counter()
    outs = []
    for start in range(0, len(good), chunk_size):
        chunk = good.iloc[start:start + chunk_size]
        if scorer is not None:
            p = scorer.score_frame(chunk)
            d = scorer.decide(p)
        else:
            p = fallback_scores(chunk)
            d = np.where(p >= 0.45, "REVIEW", "ALLOW")
        outs.append(pd.DataFrame({config.ID_COL: chunk[config.ID_COL].to_numpy(),
                                  "fraud_probability": np.round(p, 6), "decision": d}))
        log.info("scored chunk %d-%d", start, start + len(chunk))
    score_sec = time.perf_counter() - t_score
    out = pd.concat(outs, ignore_index=True) if outs else pd.DataFrame(columns=[config.ID_COL])
    out["scoring_source"] = source
    out["model_version"] = version
    out["scored_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix == ".parquet":
        out.to_parquet(output_path, index=False)
    else:
        out.to_csv(output_path, index=False)
    total = time.perf_counter() - t0
    stats = {"records_in": n_in, "scored": len(out), "rejected": len(rejects),
             "scoring_sec": round(score_sec, 4), "total_sec": round(total, 4),
             "records_per_sec_scoring": round(len(out) / score_sec, 1) if score_sec else None,
             "records_per_sec_end_to_end": round(len(out) / total, 1),
             "decisions": out["decision"].value_counts().to_dict() if len(out) else {}}
    log.info("DONE %s", stats)
    return stats


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--chunk-size", type=int, default=50_000)
    ap.add_argument("--artifact-dir", type=Path, default=config.ARTIFACT_DIR)
    a = ap.parse_args()
    if not a.input.exists():
        log.error("input file not found: %s", a.input)
        return 2
    try:
        run(a.input, a.output, a.chunk_size, a.artifact_dir)
    except Exception as exc:  # noqa: BLE001
        log.exception("batch scoring FAILED: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
