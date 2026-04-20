from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import settings
from src.data import load_data, preprocess_data
from src.model import pick_best_model, train_models


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train transaction fraud detection model.")
    parser.add_argument(
        "--data-path",
        type=str,
        default=str(settings.data_path),
        help="Path to input CSV dataset (default: data/Fraud.csv).",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=800000,
        help="Maximum number of rows to use for training pool (default: 800000).",
    )
    parser.add_argument(
        "--legit-to-fraud-ratio",
        type=int,
        default=20,
        help="Maximum legit rows per fraud row before train/test split (default: 20).",
    )
    return parser.parse_args()


def build_training_pool(df: pd.DataFrame, max_rows: int, legit_to_fraud_ratio: int) -> pd.DataFrame:
    fraud_df = df[df["isFraud"] == 1]
    legit_df = df[df["isFraud"] == 0]

    if fraud_df.empty:
        raise ValueError("No fraud records found in dataset; cannot train fraud detector.")

    max_legit = min(len(legit_df), len(fraud_df) * legit_to_fraud_ratio)
    legit_sample = legit_df.sample(n=max_legit, random_state=settings.random_seed, replace=False)
    pool = pd.concat([fraud_df, legit_sample], axis=0).sample(frac=1.0, random_state=settings.random_seed)

    if len(pool) > max_rows:
        # Keep all fraud rows whenever possible, then fill remaining budget with legit rows.
        budget_for_legit = max(0, max_rows - len(fraud_df))
        if budget_for_legit > 0:
            legit_trim = legit_sample.sample(
                n=min(budget_for_legit, len(legit_sample)),
                random_state=settings.random_seed,
                replace=False,
            )
            pool = pd.concat([fraud_df, legit_trim], axis=0).sample(
                frac=1.0, random_state=settings.random_seed
            )
        else:
            pool = fraud_df.sample(n=max_rows, random_state=settings.random_seed, replace=False)
    return pool


def main() -> None:
    args = parse_args()
    dataset_path = args.data_path

    df = load_data(dataset_path)
    df = build_training_pool(df, max_rows=args.max_rows, legit_to_fraud_ratio=args.legit_to_fraud_ratio)
    X, y = preprocess_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=settings.test_size,
        random_state=settings.random_seed,
        stratify=y,
    )

    trained_models = train_models(X_train, y_train, X_test, y_test)
    selected_name, selected_model = pick_best_model(trained_models)
    metrics = {name: model.metrics for name, model in trained_models.items()}
    best_params = {name: model.best_params for name, model in trained_models.items()}

    settings.artifacts_path.mkdir(parents=True, exist_ok=True)
    payload = {
        "pipeline": selected_model.pipeline,
        "selected_model_name": selected_name,
        "decision_threshold": selected_model.threshold,
        "feature_columns": list(X.columns),
        "all_metrics": metrics,
        "best_params": best_params,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_rows": int(len(X_train)),
        "pool_rows": int(len(df)),
    }
    joblib.dump(payload, settings.model_path)

    metrics_payload = {
        "selected_model": selected_name,
        "decision_threshold": selected_model.threshold,
        "metrics": metrics,
        "best_params": best_params,
        "trained_at_utc": payload["trained_at_utc"],
        "pool_rows": payload["pool_rows"],
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }
    with open(settings.metrics_path, "w", encoding="utf-8") as fp:
        json.dump(metrics_payload, fp, indent=2)

    print("Training completed.")
    print(f"Selected model: {selected_name}")
    print(f"Threshold: {selected_model.threshold:.4f}")
    print(f"Pool rows used: {len(df)}")
    print(f"Model artifact: {settings.model_path}")
    print(f"Metrics report: {settings.metrics_path}")
    print(json.dumps(metrics_payload, indent=2))


if __name__ == "__main__":
    main()
