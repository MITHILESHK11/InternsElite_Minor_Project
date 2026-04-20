from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TransactionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step: int = Field(..., ge=0, le=743)
    type: Literal["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]
    amount: float = Field(..., ge=0)
    nameOrig: str = Field(..., min_length=1)
    oldbalanceOrg: float = Field(..., ge=0)
    newbalanceOrig: float = Field(..., ge=0)
    nameDest: str = Field(..., min_length=1)
    oldbalanceDest: float = Field(..., ge=0)
    newbalanceDest: float = Field(..., ge=0)
    isFlaggedFraud: int = Field(default=0, ge=0, le=1)


class PredictionResponse(BaseModel):
    prediction: Literal[0, 1]
    prediction_label: Literal["Fraud", "Not Fraud"]
    probability: float = Field(..., ge=0, le=1)
    risk_level: Literal["Low", "Medium", "High"]
    decision_threshold: float = Field(..., ge=0, le=1)
    model_used: str
    trained_at_utc: str


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_loaded: bool
    model_name: str

