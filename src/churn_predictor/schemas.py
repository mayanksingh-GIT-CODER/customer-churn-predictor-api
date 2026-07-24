"""Versioned API schemas."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recency_days: int = Field(ge=0, le=3650)
    frequency_180d: int = Field(ge=0, le=1000)
    monetary_180d: float = Field(ge=0, le=100_000_000)
    tenure_days: int = Field(ge=0, le=7300)
    avg_order_value: float = Field(ge=0, le=10_000_000)


class PredictionResponse(BaseModel):
    request_id: str
    model_version: str
    churn_probability: float = Field(ge=0, le=1)
    risk_band: Literal["low", "medium", "high"]
    decision: Literal["standard_journey", "retention_review"]
    reason_codes: list[str]
