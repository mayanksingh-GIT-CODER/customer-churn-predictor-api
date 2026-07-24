# API contract

## `POST /api/v1/predict`

Accepts non-negative RFM/tenure values. Unknown fields are rejected. Returns probability, risk band, workflow decision, non-causal reason codes, model version, and request ID.

Status codes: `200` success, `422` invalid contract, `503` artifact unavailable.

## Health

- `GET /health/live`: process is alive.
- `GET /health/ready`: model artifact is loaded.

Authentication belongs at the gateway or should be added before public exposure. The interactive OpenAPI contract is at `/docs`.
