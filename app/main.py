from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Literal, Optional
from uuid import uuid4

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(ROOT / "models" / "candidate_logistic_c1.joblib")))
MODEL_METADATA_PATH = Path(os.getenv("MODEL_METADATA_PATH", str(ROOT / "models" / "candidate_logistic_c1.metadata.json")))
PREDICTION_THRESHOLD = float(os.getenv("PREDICTION_THRESHOLD", "0.50"))

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("customer-churn-api")


def load_metadata() -> dict:
    if not MODEL_METADATA_PATH.is_file():
        raise FileNotFoundError(f"No existe metadata del modelo: {MODEL_METADATA_PATH}. Ejecutá python scripts/write_model_metadata.py")
    metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    if not metadata.get("model_version"):
        raise ValueError("La metadata del modelo no contiene model_version.")
    return metadata


def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"No se encontró el modelo en {MODEL_PATH}. Ejecutá 'python -m src.training.train'.")
    model = joblib.load(MODEL_PATH)
    if not hasattr(model, "predict_proba"):
        raise TypeError("El artefacto cargado no expone predict_proba().")
    return model


class CustomerFeatures(BaseModel):
    """Entrada con las 19 columnas predictoras del pipeline."""
    model_config = ConfigDict(extra="forbid")
    gender: Literal["Female", "Male"]
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(ge=0, le=120)
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: Optional[float] = Field(default=None, ge=0)


class PredictionResponse(BaseModel):
    prediction: Literal["CHURN", "NO_CHURN"]
    probability: float = Field(ge=0, le=1)
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]
    model_version: str
    request_id: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Fail-fast: si falta modelo o metadata, la aplicación no debe iniciar como si estuviera sana.
    app.state.metadata = load_metadata()
    app.state.model = load_model()
    logger.info("service_started model_version=%s model_path=%s", app.state.metadata["model_version"], MODEL_PATH)
    yield
    app.state.model = None
    logger.info("service_stopped")


app = FastAPI(title="Customer Churn Prediction API", description="API de inferencia para estimar abandono de clientes.", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def request_logging(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID", str(uuid4()))
    request.state.request_id = request_id
    started = perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        elapsed_ms = round((perf_counter() - started) * 1000, 2)
        logger.exception("request_failed request_id=%s method=%s path=%s latency_ms=%.2f", request_id, request.method, request.url.path, elapsed_ms)
        raise
    elapsed_ms = round((perf_counter() - started) * 1000, 2)
    response.headers["X-Request-ID"] = request_id
    logger.info("request_completed request_id=%s method=%s path=%s status_code=%s latency_ms=%.2f", request_id, request.method, request.url.path, response.status_code, elapsed_ms)
    return response


@app.get("/health", tags=["operación"])
def health(request: Request):
    model = getattr(request.app.state, "model", None)
    metadata = getattr(request.app.state, "metadata", {})
    if model is None:
        raise HTTPException(status_code=503, detail="El modelo no está cargado.")
    return {"status": "ok", "model_version": metadata.get("model_version", "unknown")}


@app.post("/predict", response_model=PredictionResponse, tags=["inferencia"])
def predict(payload: CustomerFeatures, request: Request):
    model = getattr(request.app.state, "model", None)
    metadata = getattr(request.app.state, "metadata", {})
    if model is None:
        raise HTTPException(status_code=503, detail="El modelo no está cargado.")
    request_id = request.state.request_id
    started = perf_counter()
    try:
        row = payload.model_dump()
        if row["TotalCharges"] is None:
            row["TotalCharges"] = float("nan")
        probability = float(model.predict_proba(pd.DataFrame([row]))[0][1])
    except Exception as exc:
        logger.exception("prediction_failed request_id=%s model_version=%s", request_id, metadata.get("model_version", "unknown"))
        raise HTTPException(status_code=500, detail="No se pudo ejecutar la predicción.") from exc
    prediction = "CHURN" if probability >= PREDICTION_THRESHOLD else "NO_CHURN"
    risk_level = "LOW" if probability < 0.30 else "MEDIUM" if probability < 0.60 else "HIGH"
    elapsed_ms = round((perf_counter() - started) * 1000, 2)
    version = metadata["model_version"]
    logger.info("inference_completed request_id=%s model_version=%s probability=%.6f prediction=%s latency_ms=%.2f", request_id, version, probability, prediction, elapsed_ms)
    return PredictionResponse(prediction=prediction, probability=probability, risk_level=risk_level, model_version=version, request_id=request_id)
