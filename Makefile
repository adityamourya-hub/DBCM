.PHONY: install lint typecheck test test-fast cov examples serve worker docker-build compose-up compose-down k8s-render clean

PY ?= python3

install:            ## editable install with all extras
	$(PY) -m pip install -e ".[all]"

lint:
	ruff check src tests

typecheck:
	mypy src/dbcm

test:
	pytest

cov:
	pytest --cov=dbcm --cov-report=term-missing

check: lint typecheck test   ## everything CI runs on every PR

examples:           ## regenerate docs/images
	$(PY) examples/01_dirac_bracket_basics.py
	$(PY) examples/02_topology_optimizers.py
	$(PY) examples/03_generative_portfolio.py cantilever_bracket
	$(PY) examples/03_generative_portfolio.py battery_cooling_plate
	$(PY) examples/04_robust_minimax.py
	$(PY) examples/05_constrained_md_surrogate.py

serve:              ## dev API with 2 in-process workers on SQLite
	DBCM_INLINE_WORKERS=2 DBCM_LOG_JSON=false DBCM_API_KEYS_FILE=deploy/dev/api_keys.json dbcm serve --port 8000

worker:
	dbcm worker --metrics-port 9100

docker-build:
	docker build -t dbcm-platform:local --build-arg GIT_SHA=$$(git rev-parse --short HEAD 2>/dev/null || echo local) .

compose-up:
	docker compose up -d --build

compose-down:
	docker compose down -v

k8s-render:
	kubectl kustomize deploy/k8s/overlays/dev

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist *.egg-info dbcm-output* *.db
