from __future__ import annotations

from typing import Tuple

import pandas as pd

from .config import OPTIONAL_COLUMNS, REQUIRED_COLUMNS, TARGET_COLUMN
from .features import add_engineered_features


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing_cols = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing_cols:
        raise ValueError(
            f"Dataset missing required columns: {missing_cols}. "
            "Expected PaySim/Fraud.csv schema."
        )
    for optional in OPTIONAL_COLUMNS:
        if optional not in df.columns:
            df[optional] = 0
    return df


def preprocess_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    clean_df = df.copy()
    clean_df = clean_df.dropna().drop_duplicates()
    clean_df = add_engineered_features(clean_df)

    selected_features = [
        "step",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "isFlaggedFraud",
        "type_encoded",
        "is_merchant_dest",
        "is_merchant_orig",
        "amount_log",
        "step_day",
        "step_hour",
        "orig_delta",
        "dest_delta",
        "orig_error",
        "dest_error",
    ]
    X = clean_df[selected_features]
    y = clean_df[TARGET_COLUMN].astype(int)
    return X, y
