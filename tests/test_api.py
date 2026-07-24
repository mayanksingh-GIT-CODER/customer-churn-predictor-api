from fastapi.testclient import TestClient

from churn_predictor.api import app


def test_live_health_does_not_require_model() -> None:
    with TestClient(app) as client:
        assert client.get("/health/live").json() == {"status": "ok"}


def test_invalid_payload_returns_422() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/predict",
            json={"recency_days": -1, "frequency_180d": 1, "monetary_180d": 2, "tenure_days": 3, "avg_order_value": 2},
        )
        assert response.status_code == 422
