from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


TARGET_COLUMN = "isFraud"
REQUIRED_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    TARGET_COLUMN,
]
OPTIONAL_COLUMNS = ["isFlaggedFraud"]
BASE_FEATURE_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFlaggedFraud",
]
ENGINEERED_COLUMNS = [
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


@dataclass(frozen=True)
class Settings:
    project_root: Path = Path(__file__).resolve().parents[1]
    data_filename: str = os.getenv("FRAUD_DATA_FILENAME", "Fraud.csv")
    artifacts_dirname: str = os.getenv("FRAUD_ARTIFACTS_DIR", "artifacts")
    model_filename: str = os.getenv("FRAUD_MODEL_FILENAME", "fraud_model.joblib")
    metrics_filename: str = os.getenv("FRAUD_METRICS_FILENAME", "metrics.json")
    default_threshold: float = float(os.getenv("FRAUD_DEFAULT_THRESHOLD", "0.5"))
    min_precision_guard: float = float(os.getenv("FRAUD_MIN_PRECISION_GUARD", "0.1"))
    test_size: float = float(os.getenv("FRAUD_TEST_SIZE", "0.2"))
    random_seed: int = int(os.getenv("FRAUD_RANDOM_SEED", "42"))

    @property
    def data_path(self) -> Path:
        return self.project_root / "data" / self.data_filename

    @property
    def artifacts_path(self) -> Path:
        return self.project_root / self.artifacts_dirname

    @property
    def model_path(self) -> Path:
        return self.artifacts_path / self.model_filename

    @property
    def metrics_path(self) -> Path:
        return self.artifacts_path / self.metrics_filename


settings = Settings()
