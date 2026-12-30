.PHONY: help install lint test data features ate refute train evaluate policy results register monitor all api dashboard prefect-ui gcp-setup clean

UV ?= uv
PYTHON ?= $(UV) run python
PYTEST ?= $(UV) run pytest
RUFF ?= $(UV) run ruff
PREFECT_HOME ?= $(CURDIR)/.prefect
export PREFECT_HOME
export PREFECT_SERVER_ALLOW_EPHEMERAL_MODE := true

help:
	@echo "Targets: install lint test data features ate refute train evaluate policy results register monitor all api dashboard prefect-ui gcp-setup clean"

install:
	$(UV) sync --all-extras

lint:
	$(RUFF) check src api dashboard tests scripts
	$(RUFF) format --check src api dashboard tests scripts

format:
	$(RUFF) check --fix src api dashboard tests scripts
	$(RUFF) format src api dashboard tests scripts

test:
	$(PYTEST) -q

define prefect_hint
	@echo "Prefect recorded this run. Start the UI with: make prefect-ui"
	@echo "Then open http://127.0.0.1:4200"
endef

data:
	$(PYTHON) -m uplift.data

features:
	$(PYTHON) -m uplift.features

ate:
	$(PYTHON) -m uplift.ate

refute:
	$(PYTHON) -m uplift.refute

train:
	$(PYTHON) -m uplift.train

evaluate:
	$(PYTHON) -m uplift.evaluate

policy:
	$(PYTHON) -m uplift.policy

results: evaluate policy

register:
	$(PYTHON) -m uplift.flows register
	$(prefect_hint)

monitor:
	$(PYTHON) -m uplift.flows monitor
	$(prefect_hint)

all: data features ate train evaluate policy

api:
	$(UV) run uvicorn api.main:app --reload --host 0.0.0.0 --port 8080

dashboard:
	$(UV) run streamlit run dashboard/app.py --server.port 8501

prefect-ui:
	@echo "Prefect UI: http://127.0.0.1:4200"
	$(UV) run prefect server start

gcp-setup:
	bash infra/gcp_setup.sh

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov
	find . -type d -name __pycache__ -exec rm -rf {} +
