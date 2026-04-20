from __future__ import annotations

from fastapi import FastAPI, HTTPException

from src.schemas import HealthResponse, PredictionResponse, TransactionInput
from src.service import FraudService

app = FastAPI(
    title="Credit Card Fraud Detector API",
    version="1.0.0",
    description="Production API for fraud prediction with probability and risk interpretation.",
)
service = FraudService()


@app.on_event("startup")
def warmup_model() -> None:
    try:
        _ = service.bundle
    except Exception:
        # Keep API startup alive; health endpoint reports model state.
        pass


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    try:
        bundle = service.bundle
        return HealthResponse(status="ok", model_loaded=True, model_name=bundle.selected_model_name)
    except Exception:
        return HealthResponse(status="ok", model_loaded=False, model_name="unavailable")


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: TransactionInput) -> PredictionResponse:
    try:
        return service.predict(payload)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"Model artifacts not found: {exc}") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failure: {exc}") from exc

