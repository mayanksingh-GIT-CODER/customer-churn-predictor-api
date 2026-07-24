"""Model artifact loading and inference."""

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from churn_predictor.features import FEATURE_COLUMNS
from churn_predictor.schemas import PredictionRequest


class ChurnService:
    """Validated inference facade around a versioned artifact."""

    def __init__(self, path: Path) -> None:
        artifact: dict[str, Any] = joblib.load(path)
        required = {"pipeline", "threshold", "version", "feature_columns", "medians"}
        if not required.issubset(artifact):
            raise ValueError(f"Invalid model artifact; missing {sorted(required - set(artifact))}")
        if artifact["feature_columns"] != FEATURE_COLUMNS:
            raise ValueError("Model feature contract does not match service")
        self.pipeline = artifact["pipeline"]
        self.threshold = float(artifact["threshold"])
        self.version = str(artifact["version"])
        self.medians: dict[str, float] = artifact["medians"]

    def predict(self, request: PredictionRequest) -> dict[str, object]:
        row = request.model_dump()
        probability = float(self.pipeline.predict_proba(pd.DataFrame([row]))[0, 1])
        risk_band = "high" if probability >= self.threshold else "medium" if probability >= 0.35 else "low"
        reasons: list[str] = []
        if row["recency_days"] > self.medians["recency_days"]:
            reasons.append("RECENCY_ABOVE_COHORT_MEDIAN")
        if row["frequency_180d"] < self.medians["frequency_180d"]:
            reasons.append("FREQUENCY_BELOW_COHORT_MEDIAN")
        if row["monetary_180d"] < self.medians["monetary_180d"]:
            reasons.append("SPEND_BELOW_COHORT_MEDIAN")
        return {
            "model_version": self.version,
            "churn_probability": round(probability, 6),
            "risk_band": risk_band,
            "decision": "retention_review" if probability >= self.threshold else "standard_journey",
            "reason_codes": reasons or ["NO_PRIMARY_RFM_WARNING"],
        }
