.PHONY: help install test lint format typecheck docs clean build release

help:
	@echo "LLM Forge - Development Commands"
	@echo ""
	@echo "Installation:"
	@echo "  install        Install package in development mode"
	@echo "  install-dev    Install with development dependencies"
	@echo "  install-all    Install with all optional dependencies"
	@echo ""
	@echo "Code Quality:"
	@echo "  lint           Run ruff linter"
	@echo "  format         Format code with ruff"
	@echo "  typecheck      Run mypy type checker"
	@echo "  check          Run all code quality checks"
	@echo ""
	@echo "Testing:"
	@echo "  test           Run all tests"
	@echo "  test-unit      Run unit tests only"
	@echo "  test-integration Run integration tests"
	@echo "  test-cov       Run tests with coverage"
	@echo ""
	@echo "Documentation:"
	@echo "  docs           Build documentation"
	@echo "  docs-serve     Serve documentation locally"
	@echo ""
	@echo "Building:"
	@echo "  build          Build package"
	@echo "  clean          Clean build artifacts"
	@echo ""
	@echo "Training:"
	@echo "  train          Run training with default config"
	@echo "  train-test     Run quick test training"
	@echo ""
	@echo "Docker:"
	@echo "  docker-build   Build Docker image"
	@echo "  docker-train   Run training in Docker"

install:
	pip install -e .

install-dev:
	pip install -e ".[dev]"

install-all:
	pip install -e ".[dev,distributed,quantization,docs]"

lint:
	ruff check .

format:
	ruff format .

typecheck:
	mypy src/

check: lint format typecheck

test:
	pytest tests/ -v

test-unit:
	pytest tests/unit -v

test-integration:
	pytest tests/integration -v -m "not gpu"

test-cov:
	pytest --cov=llm_forge --cov-report=html --cov-report=term tests/

docs:
	mkdocs build

docs-serve:
	mkdocs serve

build:
	python -m build

clean:
	rm -rf dist build *.egg-info
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	rm -rf htmlcov .coverage
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete

train:
	llm-forge train --config configs/train_7b.yaml

train-test:
	llm-forge train --config configs/train_1b_test.yaml

docker-build:
	docker build -t llm-forge:latest .

docker-train:
	docker compose run --rm llm-forge-train

pre-commit:
	pre-commit run --all-files

release-patch:
	bumpversion patch

release-minor:
	bumpversion minor

release-major:
	bumpversion major