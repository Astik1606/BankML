# Model artifacts

Trained artifacts are intentionally not committed. Run the training pipeline to create
`artifacts/model.joblib`, `artifacts/metrics.json`, and test predictions.

The model artifact contains the LightGBM ensemble, feature order, and categorical feature list.
Only load Joblib artifacts produced by a trusted training run.
