"""FastAPI application."""

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from churn_predictor.config import get_settings
from churn_predictor.schemas import PredictionRequest, PredictionResponse
from churn_predictor.service import ChurnService

LOGGER = logging.getLogger(__name__)
settings = get_settings()
logging.basicConfig(level=settings.log_level)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    try:
        app.state.model = ChurnService(settings.model_path)
        LOGGER.info("model_loaded path=%s", settings.model_path)
    except (FileNotFoundError, ValueError) as exc:
        app.state.model = None
        LOGGER.warning("model_not_ready reason=%s", exc)
    yield


app = FastAPI(title="Customer Churn Predictor", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-Request-ID"],
)


@app.get("/health/live")
def live() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/health/ready")
def ready(request: Request) -> dict[str, str]:
    if request.app.state.model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    return {"status": "ready"}


@app.post("/api/v1/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, request: Request) -> dict[str, object]:
    model: ChurnService | None = request.app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    request_id = request.headers.get("X-Request-ID", str(uuid4()))[:128]
    result = model.predict(payload)
    LOGGER.info("prediction request_id=%s model=%s decision=%s", request_id, result["model_version"], result["decision"])
    return {"request_id": request_id, **result}
