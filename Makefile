.PHONY: install test lint format
install:
	pip install -e ".[dev]" && pre-commit install
test:
	pytest
lint:
	ruff check .
format:
	ruff format .
