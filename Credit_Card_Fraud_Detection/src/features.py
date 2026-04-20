from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from .config import BASE_FEATURE_COLUMNS

TYPE_MAP = {
    "CASH_IN": 0,
    "CASH_OUT": 1,
    "DEBIT": 2,
    "PAYMENT": 3,
    "TRANSFER": 4,
}


def _to_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["type"] = out["type"].astype(str).str.upper()
    out["nameOrig"] = out["nameOrig"].astype(str)
    out["nameDest"] = out["nameDest"].astype(str)

    numeric_cols = [
        "step",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "isFlaggedFraud",
    ]
    for col in numeric_cols:
        if col not in out.columns:
            out[col] = 0.0
    out = _to_numeric(out, numeric_cols)

    out["type_encoded"] = out["type"].map(TYPE_MAP).fillna(-1).astype(int)
    out["is_merchant_dest"] = out["nameDest"].str.startswith("M").astype(int)
    out["is_merchant_orig"] = out["nameOrig"].str.startswith("M").astype(int)
    out["amount_log"] = np.log1p(out["amount"].clip(lower=0))
    out["step_day"] = (out["step"] // 24).astype(float)
    out["step_hour"] = (out["step"] % 24).astype(float)

    # Balance consistency/error features are useful signals in PaySim-style fraud data.
    out["orig_delta"] = out["oldbalanceOrg"] - out["newbalanceOrig"] - out["amount"]
    out["dest_delta"] = out["newbalanceDest"] - out["oldbalanceDest"] - out["amount"]
    out["orig_error"] = out["newbalanceOrig"] + out["amount"] - out["oldbalanceOrg"]
    out["dest_error"] = out["oldbalanceDest"] + out["amount"] - out["newbalanceDest"]
    return out


def validate_payload(payload: Mapping[str, object]) -> None:
    missing = [col for col in BASE_FEATURE_COLUMNS if col not in payload]
    if missing:
        raise ValueError(f"Missing required fields: {missing}")


def build_feature_row(payload: Mapping[str, object], expected_columns: list[str]) -> pd.DataFrame:
    validate_payload(payload)
    base_row = {}
    for col in BASE_FEATURE_COLUMNS:
        if col == "isFlaggedFraud":
            base_row[col] = float(payload.get(col, 0) or 0)
        else:
            base_row[col] = payload[col]

    df = pd.DataFrame([base_row], columns=BASE_FEATURE_COLUMNS)
    df = add_engineered_features(df)
    missing_after = [col for col in expected_columns if col not in df.columns]
    for col in missing_after:
        df[col] = 0.0
    return df[expected_columns]

