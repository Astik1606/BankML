from pathlib import Path

import joblib


class CreditDefaultPredictor:
    def __init__(self, artifact_path: str | Path):
        artifact = joblib.load(artifact_path)
        self.models = artifact["models"]
        self.features = artifact["features"]
        self.categorical = artifact["categorical"]

    def predict_proba(self, engineered_frame):
        missing = sorted(set(self.features) - set(engineered_frame.columns))
        if missing:
            raise ValueError(f"Missing model features: {missing[:10]}")
        from bankml.model import predict_ensemble

        return predict_ensemble(self.models, engineered_frame[self.features])
