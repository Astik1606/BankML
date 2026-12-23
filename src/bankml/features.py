import numpy as np
import pandas as pd

PAYMENT_COLUMNS = [f"enc_paym_{index}" for index in range(25)]


def _require_columns(columns, required, frame_name):
    missing = sorted(set(required) - set(columns))
    if missing:
        raise ValueError(f"{frame_name} is missing columns: {missing}")


def aggregate_numeric_history(history):
    """Aggregate a Dask history frame into one numeric row per client."""
    _require_columns(history.columns, ["id", "rn"], "History")
    numeric_columns = [
        column for column in history.columns if column not in ["id", "rn", *PAYMENT_COLUMNS]
    ]
    if not numeric_columns:
        raise ValueError("No numeric history columns found")

    aggregated = history.groupby("id")[numeric_columns].agg(["mean", "std", "max", "min"]).compute()
    aggregated.columns = ["_".join(column).strip() for column in aggregated.columns]
    aggregated = aggregated.reset_index()

    record_stats = history.groupby("id")["rn"].agg(["max", "mean"]).compute()
    record_stats.columns = ["rn_max", "rn_mean"]
    record_stats = record_stats.reset_index()
    return aggregated.merge(record_stats, on="id", how="left", validate="one_to_one")


def build_payment_features(history: pd.DataFrame) -> pd.DataFrame:
    """Create last-value and last-change features from ordered payment histories."""
    _require_columns(history.columns, ["id", "rn", *PAYMENT_COLUMNS], "History")
    if history.empty:
        raise ValueError("Payment history cannot be empty")

    ordered = history.sort_values(["id", "rn"])
    grouped = ordered.groupby("id", sort=False)
    last = grouped[PAYMENT_COLUMNS].last().add_prefix("last_")
    previous_by_row = grouped[PAYMENT_COLUMNS].shift(1)
    last_row_mask = ordered["id"].ne(ordered["id"].shift(-1))
    previous = previous_by_row.loc[last_row_mask].copy()
    previous.index = ordered.loc[last_row_mask, "id"]
    trend_values = last.values - previous.reindex(last.index).values
    trend = pd.DataFrame(trend_values, index=last.index, columns=PAYMENT_COLUMNS).fillna(0)
    trend.columns = [f"trend_{column}" for column in PAYMENT_COLUMNS]
    return last.join(trend).reset_index()


def combine_features(
    target: pd.DataFrame,
    numeric_features: pd.DataFrame,
    payment_features: pd.DataFrame,
) -> pd.DataFrame:
    _require_columns(target.columns, ["id", "flag"], "Target")
    if target["id"].duplicated().any():
        raise ValueError("Target IDs must be unique")

    combined = target.merge(numeric_features, on="id", how="inner", validate="one_to_one")
    combined = combined.merge(payment_features, on="id", how="left", validate="one_to_one")
    for column in combined.columns:
        if not combined[column].isna().any():
            continue
        if column.endswith("_std"):
            combined[column] = combined[column].fillna(0)
        elif pd.api.types.is_numeric_dtype(combined[column]):
            combined[column] = combined[column].fillna(combined[column].median())
    return combined


def split_by_id(frame: pd.DataFrame, valid_fraction: float, test_fraction: float):
    """Reproduce the original deterministic split without shuffling client IDs."""
    ordered = frame.sort_values("id").reset_index(drop=True).copy()
    maximum_id = ordered["id"].max()
    ordered["id_scaled"] = ordered["id"] / maximum_id if maximum_id else 0.0

    size = len(ordered)
    train_end = int(size * (1 - valid_fraction - test_fraction))
    valid_end = int(size * (1 - test_fraction))
    if min(train_end, valid_end - train_end, size - valid_end) <= 0:
        raise ValueError("Dataset is too small for the requested split")
    return (
        ordered.iloc[:train_end].copy(),
        ordered.iloc[train_end:valid_end].copy(),
        ordered.iloc[valid_end:].copy(),
    )


def categorical_columns(frame: pd.DataFrame, features: list[str]) -> list[str]:
    return [
        column
        for column in features
        if "enc_" in column and pd.api.types.is_integer_dtype(frame[column])
    ]


def ensure_numeric_finite(frame: pd.DataFrame, features: list[str]) -> None:
    values = frame[features].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Model features contain infinite values")
