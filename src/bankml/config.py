from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class TrainingConfig:
    data_glob: str
    target_path: str
    output_dir: Path
    valid_fraction: float = 0.15
    test_fraction: float = 0.15
    seeds: tuple[int, ...] = (42, 123, 456)
    learning_rates: tuple[float, ...] = (0.01, 0.015, 0.008)
    num_boost_round: int = 5000
    early_stopping_rounds: int = 150
    n_jobs: int = -1

    def __post_init__(self):
        if not 0 < self.valid_fraction < 1 or not 0 < self.test_fraction < 1:
            raise ValueError("Validation and test fractions must be between 0 and 1")
        if self.valid_fraction + self.test_fraction >= 1:
            raise ValueError("Validation and test fractions must leave a training subset")
        if len(self.seeds) != len(self.learning_rates) or not self.seeds:
            raise ValueError("Seeds and learning rates must be non-empty and have equal lengths")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainingConfig":
        with Path(path).open(encoding="utf-8") as file:
            raw = yaml.safe_load(file)
        raw["output_dir"] = Path(raw["output_dir"])
        raw["seeds"] = tuple(raw.get("seeds", cls.seeds))
        raw["learning_rates"] = tuple(raw.get("learning_rates", cls.learning_rates))
        return cls(**raw)
