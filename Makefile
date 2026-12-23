.PHONY: setup test lint train

setup:
	python -m pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check src tests scripts

train:
	python scripts/train.py --config configs/train.yaml
