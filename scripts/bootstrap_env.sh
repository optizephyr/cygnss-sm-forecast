#!/usr/bin/env bash
# 新机器一键初始化脚本：自动检测 uv / python，创建隔离环境并生成 .env
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

EXTRAS="dev"
if [[ "${1:-}" == "--all" ]]; then
  EXTRAS="download,viz,dev"
fi

echo "==> [1/4] Project root: $ROOT_DIR"

if [[ ! -f ".env" && -f ".env.example" ]]; then
  cp .env.example .env
  echo "==> Created .env from .env.example (edit CYGNSS_DATA_ROOT / credentials as needed)"
fi

if command -v uv >/dev/null 2>&1; then
  echo "==> [2/4] Using uv ($(uv --version)) with Python $(cat .python-version)"
  uv venv --python "$(cat .python-version)" .venv
  if [[ "$EXTRAS" == "dev" ]]; then
    uv pip install --python .venv/bin/python -e ".[dev]"
  else
    uv pip install --python .venv/bin/python -e ".[download,viz,dev]"
  fi
  PY=".venv/bin/python"
elif command -v conda >/dev/null 2>&1; then
  echo "==> [2/4] uv not found; falling back to conda environment.yml"
  echo "Run: conda env create -f environment.yml && conda activate cygnss-sm"
  exit 0
else
  echo "==> [2/4] Creating standard python3 venv"
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -e ".[$EXTRAS]"
  PY=".venv/bin/python"
fi

echo "==> [3/4] Ensuring data/outputs directories exist"
"$PY" -c "from configs.paths import ensure_project_dirs, summary; ensure_project_dirs(); print(summary())"

echo "==> [4/4] Running contract gate tests"
"$PY" -m pytest src/tests/test_contracts.py

echo "==> Bootstrap complete! Activate via: source .venv/bin/activate"
