# Credit Default Prediction and Training Pipeline

Credit-risk machine learning project built around payment histories from 3 million clients. It combines Dask-based feature engineering, a LightGBM ensemble, a reproducible command-line training pipeline, artifact persistence, optional MLflow tracking, and tests.

## Original results

| Dataset | ROC-AUC |
|---|---:|
| Validation | 0.7417 |
| Hold-out test | 0.7272 |

The source data contains 3,000,000 clients, with defaults representing 3.55% of the target values. These metrics come from the executed legacy notebook `itog.ipynb` and are stored in `reports/original_notebook_metrics.json`. New pipeline runs write separate metrics and must not be assumed to match the original run without identical data and dependencies.

## Project architecture

```mermaid
flowchart LR
    A[Parquet payment histories] --> B[Dask aggregation]
    C[Client targets] --> D[Combined client dataset]
    B --> D
    E[Last and trend payment features] --> D
    D --> F[Deterministic split]
    F --> G[LightGBM ensemble]
    G --> H[Metrics and test predictions]
    G --> I[Versioned model artifact]
    I --> J[Batch inference API]
```

## Training pipeline

The Python package in `src/bankml` implements the same main stages as the exploratory notebook:

1. Validate and load partitioned parquet histories.
2. Aggregate numeric attributes by client.
3. Build last-value and last-change features for 25 payment periods.
4. Combine and impute client-level features.
5. Split train, validation, and test subsets without shuffling.
6. Train three LightGBM models with different seeds and learning rates.
7. Evaluate ROC-AUC and save the model, metadata, metrics, and predictions.

Configuration lives in `configs/train.yaml`; training does not require editing source code.

## Quick start

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -q
ruff check src tests scripts
```

To reproduce the legacy analysis, install `.[notebook]` and open `itog.ipynb`.

## Data

Raw data is not included. Place the source files in the repository root:

```text
train_data/
  train_data_0.pq
  ...
  train_data_11.pq
train_target.csv
```

`train_target.csv` must contain unique `id` values and a binary `flag` target. `description.xlsx` contains the available feature description.

## Train

```bash
python scripts/train.py --config configs/train.yaml
# or, after installation
bankml-train --config configs/train.yaml
```

Outputs are written to `artifacts/`:

```text
model.joblib          LightGBM ensemble and feature metadata
metrics.json          Metrics and dataset split information
test_predictions.csv  IDs, targets, and ensemble probabilities
```

The inference wrapper accepts an already engineered client-level frame:

```python
import pandas as pd
from bankml.inference import CreditDefaultPredictor

predictor = CreditDefaultPredictor("artifacts/model.joblib")
features = pd.read_parquet("engineered_clients.parquet")
probabilities = predictor.predict_proba(features)
```

Only load Joblib artifacts from trusted training runs.

## Optional MLflow tracking

```bash
pip install -e ".[mlflow]"
export MLFLOW_TRACKING_URI=file:./mlruns
python scripts/train.py --config configs/train.yaml
```

When `MLFLOW_TRACKING_URI` is set, parameters, numeric metrics, metrics JSON, and the model artifact are logged.

## Repository structure

```text
src/bankml/           Reusable training and inference package
configs/train.yaml   Data paths, split ratios, and model configurations
scripts/train.py     Command-line entry point
tests/               Feature, split, model, and artifact tests
itog.ipynb           Original executed analysis and training notebook
reports/             Historical metrics from the original notebook
models/              Artifact documentation
```

## Limitations and next steps

- The split is based on sorted client IDs. An out-of-time split is preferable when timestamps are available.
- ROC-AUC measures ranking quality, not calibration or fairness. Threshold selection requires business costs and a calibrated probability assessment.
- The full 3-million-client dataset is not available in CI; tests use small synthetic data and the original metrics are kept separately.
- Raw-data validation, model monitoring, data drift detection, and subgroup fairness analysis are still required before any real-world use.
- See `MODEL_CARD.md` for intended use and model-risk limitations.

## Tech stack

Python, pandas, NumPy, Dask, LightGBM, scikit-learn, PyArrow, Joblib, PyYAML, MLflow, pytest, Ruff, Jupyter.

## License

MIT
