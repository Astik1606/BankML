import numpy as np
import pandas as pd

from bankml.config import TrainingConfig
from bankml.inference import CreditDefaultPredictor
from bankml.model import predict_ensemble, train_ensemble


def test_model_training_and_artifact_round_trip(tmp_path):
    rng = np.random.default_rng(42)
    size = 240
    frame = pd.DataFrame(
        {
            "feature_a": rng.normal(size=size),
            "feature_b": rng.normal(size=size),
        }
    )
    frame["flag"] = (frame["feature_a"] + rng.normal(scale=0.5, size=size) > 0).astype(int)
    train = frame.iloc[:160]
    valid = frame.iloc[160:]
    config = TrainingConfig(
        data_glob="unused",
        target_path="unused",
        output_dir=tmp_path,
        seeds=(42, 123),
        learning_rates=(0.05, 0.05),
        num_boost_round=30,
        early_stopping_rounds=5,
        n_jobs=1,
    )

    models = train_ensemble(train, valid, ["feature_a", "feature_b"], [], config)
    predictions = predict_ensemble(models, valid[["feature_a", "feature_b"]])
    assert len(models) == 2
    assert np.all((predictions >= 0) & (predictions <= 1))

    import joblib

    artifact_path = tmp_path / "model.joblib"
    joblib.dump(
        {"models": models, "features": ["feature_a", "feature_b"], "categorical": []},
        artifact_path,
    )
    predictor = CreditDefaultPredictor(artifact_path)
    restored = predictor.predict_proba(valid[["feature_a", "feature_b"]])
    np.testing.assert_allclose(predictions, restored)
