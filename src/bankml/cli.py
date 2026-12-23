import argparse
import logging

from bankml.config import TrainingConfig
from bankml.pipeline import run_training


def main():
    parser = argparse.ArgumentParser(description="Train the credit default ensemble")
    parser.add_argument("--config", default="configs/train.yaml", help="Path to YAML config")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    config = TrainingConfig.from_yaml(args.config)
    run_training(config)


if __name__ == "__main__":
    main()
