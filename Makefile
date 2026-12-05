# Works locally (make test PYTHON=.venv/Scripts/python) and inside the app container
# (docker compose exec app make test / make train).
PYTHON ?= python
export PYTHONPATH := src
export MLFLOW_DISABLE_AGENT_HINT := 1

.PHONY: test train smoke compare export-mlflow data up down logs

test:            ## run the full test suite
	$(PYTHON) -m pytest

train:           ## train + gate + promote/reject on the currently visible data (DATASET_PATH or replay history)
	$(PYTHON) -m nvda.train

smoke:           ## end-to-end replay against the in-process mock (no network)
	$(PYTHON) scripts/smoke_replay.py

compare:         ## walk-forward model comparison -> evidence/model_selection.json
	$(PYTHON) scripts/compare_models.py

export-mlflow:   ## export MLflow runs -> evidence/mlflow_runs.json
	$(PYTHON) scripts/export_mlflow.py

RAW ?= data/raw/all_stocks_5yr.csv
data:            ## rebuild data/nvda.csv from the raw multi-ticker file (committed at data/raw/all_stocks_5yr.csv)
	$(PYTHON) scripts/extract_nvda.py $(RAW)

up:
	docker compose up --build -d

down:
	docker compose down

logs:
	docker compose logs -f app
