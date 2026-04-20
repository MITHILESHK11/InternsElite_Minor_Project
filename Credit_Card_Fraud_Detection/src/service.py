from __future__ import annotations

from typing import Optional

from .predict import ModelBundle, load_model, run_inference
from .schemas import PredictionResponse, TransactionInput


class FraudService:
    def __init__(self) -> None:
        self._bundle: Optional[ModelBundle] = None

    @property
    def bundle(self) -> ModelBundle:
        if self._bundle is None:
            self._bundle = load_model()
        return self._bundle

    def refresh(self) -> None:
        self._bundle = load_model()

    def predict(self, tx: TransactionInput) -> PredictionResponse:
        result = run_inference(self.bundle, tx.model_dump())
        return PredictionResponse(
            prediction=result["prediction"],
            prediction_label=result["prediction_label"],
            probability=result["probability"],
            risk_level=result["risk_level"],
            decision_threshold=result["decision_threshold"],
            model_used=result["model_used"],
            trained_at_utc=result["trained_at_utc"],
        )

