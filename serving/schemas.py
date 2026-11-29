"""Pydantic v2 request/response contracts for the fraud-scoring API.

Design rule: reject what is *structurally* wrong (types, impossible values,
unknown fields), but accept what is *statistically* new (unseen merchant
categories, missing optional features, outliers) and handle it in the model
pipeline with an explicit warning - a payment must never fail just because a
new merchant category appeared.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

IST = ZoneInfo("Asia/Kolkata")
MAX_BATCH = 1000


class Transaction(BaseModel):
    model_config = ConfigDict(
        extra="forbid",                     # typos in field names -> 422, never silently ignored
        str_strip_whitespace=True,
        json_schema_extra={"example": {
            "transaction_id": "T00000000demo", "customer_id": "C00042",
            "timestamp": "2026-06-15T02:14:00+05:30", "amount": 48999.0,
            "merchant_category": "electronics", "channel": "online", "device_type": "web",
            "country": "AE", "home_country": "IN", "card_present": False, "is_new_device": True,
            "distance_from_home_km": 2650.0, "account_age_days": 41.5,
            "cust_txn_count_1h": 3, "cust_txn_count_24h": 4,
            "cust_avg_amount_30d": 1850.0, "secs_since_last_txn": 95.0,
        }},
    )

    transaction_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_\-]+$")
    customer_id: Optional[str] = Field(default=None, max_length=64)
    timestamp: datetime
    amount: float = Field(gt=0, le=10_000_000, description="INR; hard cap 1 crore per transaction")
    merchant_category: str = Field(min_length=1, max_length=40)
    channel: Literal["pos", "contactless", "online", "atm"]
    device_type: str = Field(min_length=1, max_length=40)
    country: str = Field(pattern=r"^[A-Z]{2}$", description="ISO-3166 alpha-2")
    home_country: str = Field(pattern=r"^[A-Z]{2}$")
    card_present: bool
    is_new_device: bool = False

    # Feature-store aggregates (optional: imputed if the feature store is degraded)
    distance_from_home_km: Optional[float] = Field(default=None, ge=0, le=20_100)
    account_age_days: Optional[float] = Field(default=None, ge=0, le=36_500)
    cust_txn_count_1h: Optional[int] = Field(default=None, ge=0, le=10_000)
    cust_txn_count_24h: Optional[int] = Field(default=None, ge=0, le=100_000)
    cust_avg_amount_30d: Optional[float] = Field(default=None, gt=0, le=10_000_000)
    secs_since_last_txn: Optional[float] = Field(default=None, ge=0)

    @field_validator("merchant_category", "device_type")
    @classmethod
    def _lower(cls, v: str) -> str:
        return v.lower()

    @field_validator("timestamp")
    @classmethod
    def _to_ist_naive(cls, v: datetime) -> datetime:
        # training data is in IST wall-clock time; normalise tz-aware inputs
        return v.astimezone(IST).replace(tzinfo=None) if v.tzinfo else v

    @model_validator(mode="after")
    def _consistency(self):
        if (self.cust_txn_count_1h is not None and self.cust_txn_count_24h is not None
                and self.cust_txn_count_1h > self.cust_txn_count_24h):
            raise ValueError("cust_txn_count_1h cannot exceed cust_txn_count_24h")
        return self


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transactions: list[Transaction] = Field(min_length=1)


Decision = Literal["ALLOW", "REVIEW", "BLOCK"]


class Prediction(BaseModel):
    transaction_id: str
    fraud_probability: float = Field(ge=0, le=1)
    decision: Decision
    scoring_source: Literal["model", "fallback_rule"]
    model_version: str
    warnings: list[str] = []


class PredictionResponse(Prediction):
    latency_ms: float


class BatchResponse(BaseModel):
    predictions: list[Prediction]
    n: int
    latency_ms: float


class ErrorDetail(BaseModel):
    field: str
    message: str


class ErrorResponse(BaseModel):
    error: str
    message: str
    request_id: str
    details: list[ErrorDetail] = []


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: Optional[str]
    circuit_state: Literal["closed", "open", "half_open"]
    uptime_sec: float
