.PHONY: setup setup-all init-dirs check-env test lint ingest-gee ingest-nwp-gee

PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,uv run --extra dev python)
REGION ?= r1_us

setup:
	bash scripts/bootstrap_env.sh

setup-all:
	bash scripts/bootstrap_env.sh --all

init-dirs:
	$(PYTHON) -c "from configs.paths import ensure_project_dirs; ensure_project_dirs(); print('Directories ready.')"

check-env:
	$(PYTHON) -c "import torch, lightgbm, zarr, rasterio, pyproj, xarray; from configs.paths import summary; print(summary()); print('Torch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'MPS:', torch.backends.mps.is_available())"

test:
	$(PYTHON) -m pytest src/tests

lint:
	$(PYTHON) -m ruff check configs src

ingest-gee:
	$(PYTHON) -m src.data.ingest_gee --region $(REGION)

ingest-nwp-gee:
	$(PYTHON) -m src.data.ingest_nwp_gee --region $(REGION)
