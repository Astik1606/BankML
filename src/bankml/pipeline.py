import glob
import json
import logging
import os
from pathlib import Path

import dask.dataframe as dd
import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score

from bankml.config import TrainingConfig
from bankml.features import (
    PAYMENT_COLUMNS,
    aggregate_numeric_history,
    build_payment_features,
    categorical_columns,
    combine_features,
    ensure_numeric_finite,
    split_by_id,
)
from bankml.model import predict_ensemble, train_ensemble

logger = logging.getLogger(__name__)


def run_training(config: TrainingConfig) -> dict:
    files = sorted(glob.glob(config.data_glob))
    if not files:
        raise FileNotFoundError(f"No parquet files match: {config.data_glob}")
    logger.info("Loading %d parquet partitions", len(files))

    history = dd.read_parquet(config.data_glob)
    numeric_features = aggregate_numeric_history(history)
    payment_history = history[["id", "rn", *PAYMENT_COLUMNS]].compute()
    payment_features = build_payment_features(payment_history)
    target = pd.read_csv(config.target_path)
    dataset = combine_features(target, numeric_features, payment_features)

    train, valid, test = split_by_id(dataset, config.valid_fraction, config.test_fraction)
    features = [column for column in train.columns if column not in ["id", "flag"]]
    categorical = categorical_columns(train, features)
    ensure_numeric_finite(train, features)
    logger.info(
        "Split sizes: train=%d valid=%d test=%d; features=%d",
        len(train),
        len(valid),
        len(test),
        len(features),
    )

    models = train_ensemble(train, valid, features, categorical, config)
    valid_predictions = predict_ensemble(models, valid[features])
    test_predictions = predict_ensemble(models, test[features])
    metrics = {
        "validation_roc_auc": float(roc_auc_score(valid["flag"], valid_predictions)),
        "test_roc_auc": float(roc_auc_score(test["flag"], test_predictions)),
        "train_rows": len(train),
        "validation_rows": len(valid),
        "test_rows": len(test),
        "feature_count": len(features),
        "model_count": len(models),
        "split_strategy": "sorted_client_id",
    }

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact = {
        "format_version": 1,
        "models": models,
        "features": features,
        "categorical": categorical,
        "config": config,
    }
    joblib.dump(artifact, output_dir / "model.joblib")
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    pd.DataFrame(
        {"id": test["id"], "target": test["flag"], "prediction": test_predictions}
    ).to_csv(output_dir / "test_predictions.csv", index=False)
    _log_to_mlflow(config, metrics, output_dir)
    logger.info("Validation ROC-AUC: %.6f", metrics["validation_roc_auc"])
    logger.info("Test ROC-AUC: %.6f", metrics["test_roc_auc"])
    return metrics


def _log_to_mlflow(config, metrics, output_dir):
    if not os.getenv("MLFLOW_TRACKING_URI"):
        return
    try:
        import mlflow
    except ImportError as exc:
        raise RuntimeError("Install bankml[mlflow] to use MLflow tracking") from exc

    with mlflow.start_run():
        mlflow.log_params(
            {
                "seeds": list(config.seeds),
                "learning_rates": list(config.learning_rates),
                "num_boost_round": config.num_boost_round,
                "valid_fraction": config.valid_fraction,
                "test_fraction": config.test_fraction,
            }
        )
        mlflow.log_metrics(
            {key: value for key, value in metrics.items() if isinstance(value, (int, float))}
        )
        mlflow.log_artifact(str(output_dir / "metrics.json"))
        mlflow.log_artifact(str(output_dir / "model.joblib"))
