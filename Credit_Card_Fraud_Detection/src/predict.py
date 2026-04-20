from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, Mapping

import joblib
import sklearn
import warnings
from sklearn.exceptions import InconsistentVersionWarning

from .config import settings
from .features import build_feature_row
from .model import predict_transaction


@dataclass
class ModelBundle:
    pipeline: object
    feature_columns: list[str]
    selected_model_name: str
    decision_threshold: float
    all_metrics: Dict[str, Dict[str, float]]
    best_params: Dict[str, Dict[str, object]]
    trained_at_utc: str
    training_rows: int


def load_model(path: str | None = None) -> ModelBundle:
    model_path = path or str(settings.model_path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", InconsistentVersionWarning)
        bundle = joblib.load(model_path)

    mismatch = None
    for warning_obj in caught:
        if isinstance(warning_obj.message, InconsistentVersionWarning):
            mismatch = str(warning_obj.message)
            break
    if mismatch:
        raise RuntimeError(
            "Model version mismatch detected while loading artifacts. "
            f"Local scikit-learn: {sklearn.__version__}. "
            f"Details: {mismatch}. "
            "Fix: `python -m pip install --upgrade scikit-learn==1.6.1 imbalanced-learn==0.12.4` "
            "or retrain model locally with current package versions."
        )

    return ModelBundle(
        pipeline=bundle["pipeline"],
        feature_columns=bundle["feature_columns"],
        selected_model_name=bundle["selected_model_name"],
        decision_threshold=float(bundle["decision_threshold"]),
        all_metrics=bundle["all_metrics"],
        best_params=bundle.get("best_params", {}),
        trained_at_utc=bundle.get("trained_at_utc", datetime.now(timezone.utc).isoformat()),
        training_rows=int(bundle.get("training_rows", 0)),
    )


def run_inference(bundle: ModelBundle, payload: Mapping[str, float]) -> Dict[str, object]:
    input_df = build_feature_row(payload, bundle.feature_columns)
    result = predict_transaction(bundle.pipeline, input_df, threshold=bundle.decision_threshold)
    result["model_used"] = bundle.selected_model_name
    result["trained_at_utc"] = bundle.trained_at_utc
    return result
