"""MLflow Project training entrypoint for Automated CI Retraining (Kriteria 3)."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

TARGET_COL = "Revenue"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Online Shoppers RF model via MLflow Project.")
    parser.add_argument("--n_estimators", type=int, default=250)
    parser.add_argument("--max_depth", type=int, default=16)
    parser.add_argument("--min_samples_split", type=int, default=6)
    parser.add_argument("--data_dir", type=str, default="online_shoppers_preprocessing")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = base_dir / data_dir

    train_df = pd.read_csv(data_dir / "train_preprocessed.csv")
    test_df = pd.read_csv(data_dir / "test_preprocessed.csv")

    # Cast features to float64 so JSON serving payloads pass MLflow schema checks cleanly
    X_train = train_df.drop(columns=[TARGET_COL]).astype(float)
    y_train = train_df[TARGET_COL].astype(int)
    X_test = test_df.drop(columns=[TARGET_COL]).astype(float)
    y_test = test_df[TARGET_COL].astype(int)

    if "MLFLOW_RUN_ID" not in os.environ:
        mlflow.set_experiment("Online_Shoppers_CI")

    with mlflow.start_run() as run:
        model = RandomForestClassifier(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            min_samples_split=args.min_samples_split,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        metrics = {
            "test_accuracy": float(accuracy_score(y_test, y_pred)),
            "test_precision": float(precision_score(y_test, y_pred)),
            "test_recall": float(recall_score(y_test, y_pred)),
            "test_f1_score": float(f1_score(y_test, y_pred)),
            "test_roc_auc": float(roc_auc_score(y_test, y_prob)),
            "test_pr_auc": float(average_precision_score(y_test, y_prob)),
        }
        mlflow.log_params(
            {
                "n_estimators": args.n_estimators,
                "max_depth": args.max_depth,
                "min_samples_split": args.min_samples_split,
                "class_weight": "balanced",
            }
        )
        mlflow.log_metrics(metrics)

        signature = infer_signature(X_train.head(10), model.predict(X_train.head(10)))
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
            input_example=X_test.head(3),
            pip_requirements=[
                "mlflow==2.19.0",
                "sqlalchemy<2.1",
                "alembic<1.16",
                "scikit-learn==1.5.2",
                "pandas==2.3.3",
                "numpy==2.5.5",
                "cloudpickle",
            ],
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            summary_path = Path(tmp_dir) / "metrics_summary.json"
            summary_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(summary_path))

        run_id_file = base_dir / "latest_run_id.txt"
        run_id_file.write_text(run.info.run_id, encoding="utf-8")

        print(f"MLflow Project Run ID: {run.info.run_id}")
        print(
            f"CI Model -> Acc: {metrics['test_accuracy']:.4f} | "
            f"F1: {metrics['test_f1_score']:.4f} | ROC-AUC: {metrics['test_roc_auc']:.4f}"
        )


if __name__ == "__main__":
    main()
