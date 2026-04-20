from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from .config import settings


@dataclass
class TrainedModel:
    model_name: str
    pipeline: ImbPipeline
    threshold: float
    metrics: Dict[str, float]
    best_params: Dict[str, object]


def _classification_metrics(y_true, y_pred, y_prob) -> Dict[str, float]:
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def find_best_threshold(
    y_true,
    y_prob,
    min_precision: float = settings.min_precision_guard,
) -> Tuple[float, Dict[str, float]]:
    best_threshold = settings.default_threshold
    best_metrics = _classification_metrics(y_true, (y_prob >= best_threshold).astype(int), y_prob)

    candidate_thresholds = np.linspace(0.05, 0.95, 37)
    for threshold in candidate_thresholds:
        y_pred = (y_prob >= threshold).astype(int)
        current = _classification_metrics(y_true, y_pred, y_prob)
        if current["precision"] < min_precision:
            continue
        better = (
            current["recall"] > best_metrics["recall"]
            or (
                np.isclose(current["recall"], best_metrics["recall"])
                and current["f1"] > best_metrics["f1"]
            )
        )
        if better:
            best_threshold = float(threshold)
            best_metrics = current
    return best_threshold, best_metrics


def _build_pipelines() -> Dict[str, GridSearchCV]:
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=settings.random_seed)
    shared_steps = [
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=settings.random_seed)),
        ("undersample", RandomUnderSampler(random_state=settings.random_seed)),
    ]

    lr_pipe = ImbPipeline(
        steps=[
            *shared_steps,
            ("model", LogisticRegression(max_iter=2500, class_weight="balanced")),
        ]
    )
    rf_pipe = ImbPipeline(
        steps=[
            *shared_steps,
            (
                "model",
                RandomForestClassifier(
                    random_state=settings.random_seed,
                    n_jobs=-1,
                    class_weight="balanced_subsample",
                ),
            ),
        ]
    )

    lr_grid = GridSearchCV(
        estimator=lr_pipe,
        param_grid={"model__C": [0.1, 0.5, 1.0, 2.0]},
        scoring="recall",
        cv=cv,
        n_jobs=-1,
        verbose=0,
    )
    rf_grid = GridSearchCV(
        estimator=rf_pipe,
        param_grid={
            "model__n_estimators": [250, 350],
            "model__max_depth": [None, 12, 24],
            "model__min_samples_leaf": [1, 2],
            "model__min_samples_split": [2, 6],
        },
        scoring="recall",
        cv=cv,
        n_jobs=-1,
        verbose=0,
    )
    return {"logistic_regression": lr_grid, "random_forest": rf_grid}


def train_models(X_train, y_train, X_test, y_test) -> Dict[str, TrainedModel]:
    trained: Dict[str, TrainedModel] = {}
    for name, grid in _build_pipelines().items():
        grid.fit(X_train, y_train)
        best_pipe = grid.best_estimator_
        y_prob = best_pipe.predict_proba(X_test)[:, 1]
        threshold, tuned_metrics = find_best_threshold(y_test, y_prob)
        trained[name] = TrainedModel(
            model_name=name,
            pipeline=best_pipe,
            threshold=threshold,
            metrics=tuned_metrics,
            best_params=dict(grid.best_params_),
        )
    return trained


def pick_best_model(models: Dict[str, TrainedModel]) -> Tuple[str, TrainedModel]:
    best_name, best_model = sorted(
        models.items(),
        key=lambda item: (
            item[1].metrics["recall"],
            item[1].metrics["f1"],
            item[1].metrics["roc_auc"],
        ),
        reverse=True,
    )[0]
    return best_name, best_model


def risk_level(prob: float) -> str:
    if prob < 0.3:
        return "Low"
    if prob < 0.7:
        return "Medium"
    return "High"


def predict_transaction(pipeline: ImbPipeline, input_df, threshold: float) -> Dict[str, object]:
    prob = float(pipeline.predict_proba(input_df)[0, 1])
    pred = int(prob >= threshold)
    return {
        "prediction_label": "Fraud" if pred == 1 else "Not Fraud",
        "prediction": pred,
        "probability": round(prob, 6),
        "risk_level": risk_level(prob),
        "decision_threshold": round(float(threshold), 6),
    }

