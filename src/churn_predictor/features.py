"""Point-in-time RFM feature engineering."""

from datetime import timedelta

import pandas as pd

FEATURE_COLUMNS = [
    "recency_days",
    "frequency_180d",
    "monetary_180d",
    "tenure_days",
    "avg_order_value",
]
REQUIRED_COLUMNS = {"customer_id", "order_id", "order_date", "amount"}


def validate_transactions(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize transaction data."""
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    clean = frame.copy()
    clean["order_date"] = pd.to_datetime(clean["order_date"], errors="raise", utc=True)
    clean["amount"] = pd.to_numeric(clean["amount"], errors="raise")
    if clean.empty:
        raise ValueError("Transactions cannot be empty")
    if clean[["customer_id", "order_id", "order_date", "amount"]].isna().any().any():
        raise ValueError("Required values cannot be null")
    if (clean["amount"] <= 0).any():
        raise ValueError("Order amounts must be positive")
    if clean["order_id"].duplicated().any():
        raise ValueError("order_id must be unique")
    return clean


def build_training_table(
    transactions: pd.DataFrame,
    cutoff: pd.Timestamp,
    lookback_days: int = 180,
    label_window_days: int = 90,
) -> pd.DataFrame:
    """Create leakage-safe features and future-inactivity label."""
    data = validate_transactions(transactions)
    cutoff = pd.Timestamp(cutoff)
    cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
    history = data[data.order_date <= cutoff]
    if history.empty:
        raise ValueError("No orders exist at or before cutoff")
    recent = history[history.order_date > cutoff - timedelta(days=lookback_days)]
    lifetime = history.groupby("customer_id").order_date.agg(first_order="min", last_order="max")
    aggregate = recent.groupby("customer_id").agg(
        frequency_180d=("order_id", "nunique"),
        monetary_180d=("amount", "sum"),
    )
    features = lifetime.join(aggregate, how="left").fillna({"frequency_180d": 0, "monetary_180d": 0})
    features["recency_days"] = (cutoff - features.last_order).dt.days
    features["tenure_days"] = (cutoff - features.first_order).dt.days.clip(lower=0)
    features["avg_order_value"] = (
        features.monetary_180d / features.frequency_180d.where(features.frequency_180d > 0, 1)
    )
    label_end = cutoff + timedelta(days=label_window_days)
    future_buyers = set(
        data.loc[
            (data.order_date > cutoff) & (data.order_date <= label_end), "customer_id"
        ].astype(str)
    )
    features["churned"] = (~features.index.astype(str).isin(future_buyers)).astype(int)
    return features.reset_index()[["customer_id", *FEATURE_COLUMNS, "churned"]]
