# Model card: Credit Default Ensemble

## Intended use

Educational and portfolio use for binary credit-default ranking on historical client data.
This is not a deployed credit decisioning system and must not be used as the sole basis for
lending decisions.

## Training data

The original notebook used 3,000,000 anonymized client IDs and payment-history records.
Raw data is not distributed with this repository.

## Evaluation

The original executed notebook reports validation ROC-AUC 0.741677 and hold-out ROC-AUC
0.727245. The split is based on sorted client IDs, not time. New training runs write their own
metrics to `artifacts/metrics.json`; results should not be assumed to match the original run
without identical data and software versions.

## Limitations

- ROC-AUC does not measure probability calibration or fairness.
- Sorted-ID splitting may not represent future applicants.
- No stability, fairness, explainability, or regulatory assessment is included.
- Median imputation and engineered aggregates may behave differently under data drift.

## Required next steps before real-world use

Use out-of-time validation, assess calibration and decision thresholds, evaluate subgroup
fairness, add data quality controls, and complete an independent model risk review.
