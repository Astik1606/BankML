import pandas as pd
import pytest

from bankml.config import TrainingConfig
from bankml.features import build_payment_features, split_by_id


def payment_row(client_id, record_number, first, last):
    return {
        "id": client_id,
        "rn": record_number,
        **{f"enc_paym_{index}": first for index in range(24)},
        "enc_paym_24": last,
    }


def test_payment_features_use_only_last_two_records():
    history = pd.DataFrame(
        [
            payment_row(1, 2, 3, 5),
            payment_row(1, 1, 1, 1),
            payment_row(1, 3, 4, 8),
            payment_row(2, 1, 2, 2),
        ]
    )

    result = build_payment_features(history).set_index("id")

    assert result.loc[1, "last_enc_paym_24"] == 8
    assert result.loc[1, "trend_enc_paym_24"] == 3
    assert result.loc[2, "trend_enc_paym_24"] == 0


def test_split_is_deterministic_and_disjoint():
    frame = pd.DataFrame({"id": [3, 1, 2, 4, 5, 6, 7, 8, 9, 10], "flag": [0, 1] * 5})

    train, valid, test = split_by_id(frame, 0.2, 0.2)

    assert train["id"].tolist() == [1, 2, 3, 4, 5, 6]
    assert valid["id"].tolist() == [7, 8]
    assert test["id"].tolist() == [9, 10]
    assert set(train["id"]).isdisjoint(valid["id"])


def test_config_rejects_invalid_fractions(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        "data_glob: data/*.pq\ntarget_path: target.csv\noutput_dir: artifacts\n"
        "valid_fraction: 0.7\ntest_fraction: 0.5\n"
    )

    with pytest.raises(ValueError):
        TrainingConfig.from_yaml(path)
