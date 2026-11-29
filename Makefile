PY ?= python

.PHONY: help install data train serve test batch benchmark robustness drift all clean docker-build docker-run

help:            ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*## "}{printf "  %-13s %s\n", $$1, $$2}'

install:         ## install pinned dependencies
	$(PY) -m pip install -r requirements.txt

data:            ## generate synthetic data + point-in-time features (seeded, deterministic)
	$(PY) -m src.generate_data
	$(PY) -m src.generate_data --drift
	$(PY) -m src.data_pipeline
	$(PY) -m src.data_pipeline --drift
	$(PY) -m scripts.make_samples

train:           ## leakage audit + baselines + LightGBM + thresholds + artifacts
	$(PY) -m src.train

serve:           ## start the REST API on :8000
	uvicorn serving.app:app --host 0.0.0.0 --port 8000

batch:           ## score the sample batch file with the CLI
	$(PY) -m serving.predict_batch --input data/sample_batch.csv --output outputs/scores.csv

benchmark:       ## p50/p95/p99 latency + throughput profiling
	$(PY) -m serving.benchmark --requests 1000

robustness:      ## edge-case matrix against the live app
	$(PY) -m serving.robustness

drift:           ## PSI/KS drift reports + champion/challenger retrain experiment
	$(PY) -m monitoring.drift --input data/transactions_features.parquet --window test --name control_june
	$(PY) -m monitoring.drift --input data/transactions_drift_features.parquet --name drift_jul_aug
	$(PY) -m monitoring.retrain_experiment

test:            ## run unit + integration tests
	$(PY) -m pytest -q

all: data train test batch robustness drift benchmark  ## full reproducible run

docker-build:    ## build the serving image
	docker build -t fraud-api:latest .

docker-run:      ## run the serving image on :8000
	docker run --rm -p 8000:8000 fraud-api:latest

clean:
	rm -rf outputs .pytest_cache **/__pycache__
