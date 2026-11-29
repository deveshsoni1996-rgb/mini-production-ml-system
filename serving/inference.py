"""Model loading (once, with integrity checks) and scoring (many times).

Loading and scoring are deliberately separate:
    scorer = FraudScorer.load("artifacts/")   # startup: verify hashes, deserialize, warm up
    probs  = scorer.score_frame(df)           # hot path: vectorized, no I/O
Both the REST API and the batch CLI use this same class, so online and batch
predictions are bit-for-bit identical (asserted in tests/test_inference.py).
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config
from src.features import heuristic_rule_score

log = logging.getLogger("inference")


class ArtifactError(RuntimeError):
    """Raised when artifacts are missing, corrupted or incompatible."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class FraudScorer:
    preprocessor: object
    model: object
    metadata: dict

    @classmethod
    def load(cls, artifact_dir: Path | str = config.ARTIFACT_DIR, verify: bool = True) -> "FraudScorer":
        d = Path(artifact_dir)
        meta_path = d / "metadata.json"
        if not meta_path.exists():
            raise ArtifactError(f"metadata.json not found in {d}")
        meta = json.loads(meta_path.read_text())
        if verify:
            for fname, expected in meta["artifact_sha256"].items():
                p = d / fname
                if not p.exists():
                    raise ArtifactError(f"missing artifact {fname}")
                if _sha256(p) != expected:
                    raise ArtifactError(f"checksum mismatch for {fname} (corrupted or tampered)")
        scorer = cls(joblib.load(d / "preprocessor.joblib"), joblib.load(d / "model.joblib"), meta)
        scorer._warm_up()
        log.info("loaded %s v%s from %s", meta["model_name"], meta["model_version"], d)
        return scorer

    # ------------------------------------------------------------------ properties
    @property
    def version(self) -> str:
        return self.metadata["model_version"]

    @property
    def review_threshold(self) -> float:
        return float(self.metadata["thresholds"]["review"])

    @property
    def block_threshold(self) -> float:
        return float(self.metadata["thresholds"]["block"])

    # ------------------------------------------------------------------ hot path
    def score_frame(self, df: pd.DataFrame) -> np.ndarray:
        X = df.reindex(columns=config.RAW_INPUT_COLS)
        return self.model.predict_proba(self.preprocessor.transform(X))[:, 1]

    def decide(self, probs: np.ndarray) -> np.ndarray:
        return np.where(probs >= self.block_threshold, "BLOCK",
                        np.where(probs >= self.review_threshold, "REVIEW", "ALLOW"))

    def input_warnings(self, rec: dict) -> list[str]:
        """Explain how the pipeline handled unusual-but-valid input."""
        w = []
        known = self.metadata["known_categories"]
        for c in ("merchant_category", "device_type", "country"):
            if rec.get(c) is not None and str(rec[c]) not in known[c]:
                w.append(f"unseen_category:{c}={rec[c]} (mapped to 'infrequent' bucket)")
        for c in config.NUMERIC_INPUTS:
            v = rec.get(c)
            if v is None:
                w.append(f"missing:{c} (imputed with training median)")
                continue
            lo, hi = self.metadata["training_numeric_ranges"][c]
            if v > hi * 1.0001:
                w.append(f"out_of_range:{c}={v:g} > training max {hi:g} (extrapolated)")
        return w

    def _warm_up(self) -> None:
        row = {c: np.nan for c in config.RAW_INPUT_COLS}
        row.update(timestamp=pd.Timestamp("2026-06-01 12:00"), amount=1000.0, merchant_category="grocery",
                   channel="pos", device_type="pos_terminal", country="IN", home_country="IN",
                   card_present=True, is_new_device=False)
        self.score_frame(pd.DataFrame([row]))


def fallback_scores(df: pd.DataFrame) -> np.ndarray:
    """Artifact-free heuristic used when the model path is unavailable."""
    return heuristic_rule_score(df.reindex(columns=config.RAW_INPUT_COLS))
