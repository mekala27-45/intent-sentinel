# IntentSentinel — one-command workflows.
# On a machine WITH Python: `make setup && make all`.
# On any machine with Docker (recommended, incl. Windows/ARM): use the docker-* targets.

.DEFAULT_GOAL := help
IMAGE := intent-sentinel:latest

.PHONY: help
help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
	  awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

# ---- Local (host Python) -------------------------------------------------
.PHONY: setup
setup:  ## Install dev dependencies into the current environment
	python -m pip install -U pip
	python -m pip install -r requirements-dev.txt
	python -m pip install -e .

.PHONY: data
data:  ## Download + verify the dataset
	python -m intent_sentinel.data.loader

.PHONY: train
train:  ## Train the model, log to MLflow, write artifacts/
	python -m intent_sentinel.models.train

.PHONY: drift
drift:  ## Generate the drift report (train vs. production traffic)
	python scripts/generate_drift_report.py

.PHONY: serve
serve:  ## Run the FastAPI server locally
	uvicorn intent_sentinel.serving.api:app --host 0.0.0.0 --port 8000

.PHONY: test
test:  ## Run the full test suite with coverage
	pytest --cov --cov-report=term-missing

.PHONY: lint
lint:  ## ruff + black --check + mypy
	ruff check src tests
	black --check src tests
	mypy

.PHONY: format
format:  ## Auto-format with ruff + black
	ruff check --fix src tests
	black src tests

.PHONY: all
all: data train drift test  ## Full pipeline: data -> train -> drift -> test

# ---- Docker (no host Python needed) --------------------------------------
.PHONY: docker-build
docker-build:  ## Build the Docker image
	docker build -t $(IMAGE) .

.PHONY: docker-train
docker-train: docker-build  ## Run the full pipeline inside Docker
	docker run --rm -v "$(CURDIR)":/app $(IMAGE) make all

.PHONY: docker-serve
docker-serve: docker-build  ## Serve the API from Docker on :8000
	docker run --rm -p 8000:8000 -v "$(CURDIR)/artifacts":/app/artifacts $(IMAGE) \
	  uvicorn intent_sentinel.serving.api:app --host 0.0.0.0 --port 8000

.PHONY: up
up:  ## docker compose: mlflow UI + trained API
	docker compose up --build
