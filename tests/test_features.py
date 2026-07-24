import pandas as pd
import pytest

from churn_predictor.features import build_training_table, validate_transactions


def sample() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"customer_id": "a", "order_id": "1", "order_date": "2026-01-01", "amount": 100},
            {"customer_id": "a", "order_id": "2", "order_date": "2026-04-01", "amount": 200},
            {"customer_id": "b", "order_id": "3", "order_date": "2026-03-01", "amount": 50},
        ]
    )


def test_features_do_not_use_future_order_in_rfm() -> None:
    table = build_training_table(sample(), pd.Timestamp("2026-03-15"), label_window_days=30)
    customer = table.set_index("customer_id").loc["a"]
    assert customer["frequency_180d"] == 1
    assert customer["monetary_180d"] == 100
    assert customer["churned"] == 0


def test_duplicate_orders_are_rejected() -> None:
    data = sample()
    data.loc[1, "order_id"] = "1"
    with pytest.raises(ValueError, match="unique"):
        validate_transactions(data)
