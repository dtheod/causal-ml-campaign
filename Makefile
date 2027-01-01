# Pareanight uplift pipeline:
#   raw CSV -> checks and features -> ATE -> train -> score val -> holdout -> results/
# Run `make help` for the targets. A step only re-runs when one of its inputs changed.

PY := uv run python
RAW := data/raw/pareanight_lapsed_host_winback.csv
FEATURES := outputs/features/train.parquet
ATE := outputs/ate/ate.parquet
PREDICTIONS := outputs/predictions/val/decision_x_learner.parquet
VAL_SCORES := outputs/scores/val/policy_value.parquet
HOLDOUT_SCORES := outputs/scores/holdout/policy.parquet
TRACKED := outputs/mlflow_run_id.txt
RESULTS := results/metrics.json
OPE := outputs/ope/summary.json
LINT_PATHS := src scripts tests api dashboard

.DEFAULT_GOAL := help
.PHONY: help install data features ate train score holdout track results ope all mlflow test lint clean

help: ## Show the targets
	@grep -E '^[a-z]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "} {printf "  %-9s %s\n", $$1, $$2}'

install: ## Install dependencies, including dev tools
	uv sync --extra dev

data: $(RAW) ## Generate the synthetic campaign CSV if it is missing

features: $(FEATURES) ## Check the CSV and write train/val/holdout feature files

ate: $(ATE) ## Write average-effect tables

train: $(PREDICTIONS) ## Train uplift models and write predictions

score: $(VAL_SCORES) ## Score validation predictions and freeze the champion

holdout: $(HOLDOUT_SCORES) ## Score the frozen champion on the holdout months

track: $(TRACKED) ## Log validation metrics, params, and models to MLflow

results: $(RESULTS) ## Write results/: metrics and chart of the current champion

ope: $(OPE) ## Optional SNIPW/DM/DR policy values; does not change the champion

all: features ate train score holdout track results ## Run everything

mlflow: ## Open the MLflow UI at http://127.0.0.1:5000
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

test: ## Run the tests
	uv run --extra dev pytest -q

lint: ## Ruff lint and format check
	uvx ruff check $(LINT_PATHS)
	uvx ruff format --check $(LINT_PATHS)

clean: ## Delete generated pipeline outputs
	rm -rf outputs

$(RAW):
	$(PY) scripts/generate_pareanight_host_data.py

$(FEATURES): $(RAW) src/data.py src/features.py
	$(PY) -m src.data

$(ATE): $(RAW) src/ate.py src/data.py
	$(PY) -m src.ate

$(PREDICTIONS): $(FEATURES) src/train_model.py src/features.py
	$(PY) -m src.train_model

$(VAL_SCORES): $(PREDICTIONS) src/score.py src/policy.py
	$(PY) -m src.score val

$(HOLDOUT_SCORES): $(VAL_SCORES) src/score.py
	$(PY) -m src.score holdout

$(TRACKED): $(VAL_SCORES) src/track.py
	$(PY) -m src.track

$(RESULTS): $(HOLDOUT_SCORES) $(TRACKED) src/results.py
	$(PY) -m src.results

$(OPE): $(VAL_SCORES) src/ope.py src/policy.py scripts/generate_pareanight_host_data.py
	$(PY) -m src.ope
