# Customer Churn Predictor & API

A reproducible D2C retention decision-support system: transaction events become leakage-safe RFM features, a calibrated gradient-boosting classifier produces churn risk, and FastAPI serves versioned predictions with reason codes.

[![CI](https://github.com/mayanksingh-GIT-CODER/customer-churn-predictor-api/actions/workflows/ci.yml/badge.svg)](https://github.com/mayanksingh-GIT-CODER/customer-churn-predictor-api/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-teal)
![License](https://img.shields.io/badge/License-MIT-green)

## Verified results

The checked-in demonstration artifact was trained on **6,030 synthetic orders from 800 pseudonymous customers**. Synthetic data proves the engineering path; it is not evidence of performance on a real business population.

| Metric | Held-out result |
|---|---:|
| ROC-AUC | **0.8005** |
| PR-AUC | **0.8994** |
| Brier score | **0.1644** |
| Precision | **0.7048** |
| Recall | **0.9213** |
| F1 | **0.7986** |
| Test customers | 200 |

![ROC curve](results/roc_curve.png)
![Precision-recall curve](results/precision_recall_curve.png)
![Calibration plot](results/calibration_plot.png)
![Confusion matrix](results/confusion_matrix.png)
![Permutation feature importance](results/feature_importance.png)

## Problem and decision policy

Retention teams need to prioritise outreach without treating a probability as certainty. This model estimates whether an eligible customer will become inactive in a future 90-day window. The saved demonstration threshold maximizes held-out F1 and routes customers to either `standard_journey` or `retention_review`.

It must not be used for automatic denial of service, personalized price increases, vulnerability targeting, or coercive messaging.

## Architecture

```text
completed orders → schema validation → point-in-time RFM table
                                            ↓
customer split → gradient boosting → probability calibration → evaluation
                                            ↓
                                      versioned artifact
                                            ↓
client → gateway → FastAPI validation → risk + reason codes → human review
```

See [docs/architecture.md](docs/architecture.md), [docs/api.md](docs/api.md), and [MODEL_CARD.md](MODEL_CARD.md).

## Features

- Point-in-time recency, frequency, monetary value, tenure, and average order value
- Customer-level split, cross-validated probability calibration, and explicit threshold policy
- ROC-AUC, PR-AUC, Brier score, precision, recall, F1, confusion matrix, and classification report
- Model-agnostic permutation importance
- Strict FastAPI request contract, request IDs, readiness/liveness probes, and safe errors
- Versioned `models/churn_model.pkl`
- Synthetic data generator, tests, CI, Docker, Docker Compose, Dependabot, and governance files

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python scripts/generate_demo_data.py
python -m churn_predictor.train \
  --input data/raw/transactions.csv \
  --output artifacts \
  --results results \
  --models models
set CHURN_MODEL_PATH=models/churn_model.pkl
uvicorn churn_predictor.api:app --host 127.0.0.1 --port 8000
```

Open:

- Swagger UI: `http://127.0.0.1:8000/docs`
- Liveness: `http://127.0.0.1:8000/health/live`
- Readiness: `http://127.0.0.1:8000/health/ready`

![Swagger overview](docs/screenshots/swagger-overview.png)
![Readiness response](docs/screenshots/swagger-health-ready.png)
![Prediction response](docs/screenshots/swagger-prediction.png)

## Prediction example

```bash
curl -X POST http://127.0.0.1:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"recency_days":75,"frequency_180d":2,"monetary_180d":1499,"tenure_days":400,"avg_order_value":749.5}'
```

The response contains the request ID, immutable model version, calibrated probability, risk band, workflow decision, and cohort-relative reason codes.

## Docker

```bash
docker build -t customer-churn-predictor-api:v1.0.0 .
docker run --rm -p 8000:8000 customer-churn-predictor-api:v1.0.0
# or
docker compose up --build
```

Docker Desktop on Windows requires WSL 2. The repository contains a non-root image and a Compose health check.

![Verified Docker build and healthy container](docs/screenshots/docker-verification.png)

## Data contract

| Column | Type | Meaning |
|---|---|---|
| `customer_id` | string | Stable pseudonymous ID |
| `order_id` | string | Unique completed order |
| `order_date` | ISO date | Completed-order timestamp |
| `amount` | positive number | Net order value |
| `region` | optional string | Audit only; excluded from training |

The cutoff defaults to 90 days before the latest order. Features use only information at or before cutoff. The label uses the following 90-day observation window.

## Testing and quality

```bash
pytest --cov=churn_predictor
ruff check .
mypy src
```

## Deployment status

The API is deployed on Railway and its public health and Swagger endpoints were verified on 25 July 2026.

- Live API: https://customer-churn-predictor-api-production.up.railway.app
- Swagger UI: https://customer-churn-predictor-api-production.up.railway.app/docs
- Readiness: https://customer-churn-predictor-api-production.up.railway.app/health/ready

The deployed service uses Railway TLS and the checked-in Docker image. Before production use with real customer data, add authentication, rate limiting, secrets management, privacy review, and an observability destination.

## License

MIT.
