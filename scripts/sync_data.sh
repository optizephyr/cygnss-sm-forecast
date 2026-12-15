#!/usr/bin/env bash
# 跨机数据同步脚本（断点续传 + 保留目录结构）
# 示例：
#   bash scripts/sync_data.sh push user@gpu-server:/data/cygnss-sm-forecast processed
#   bash scripts/sync_data.sh pull user@gpu-server:/data/cygnss-sm-forecast outputs
set -euo pipefail

MODE="${1:-}"
REMOTE_ROOT="${2:-}"
SUBSET="${3:-processed}" # processed | raw | stats | insitu | outputs | all

if [[ -z "$MODE" || -z "$REMOTE_ROOT" ]]; then
  echo "Usage: $0 <push|pull> <user@host:/path/to/cygnss-sm-forecast> [processed|raw|stats|insitu|outputs|all]"
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RSYNC_FLAGS=(-avh --partial --progress --info=stats2)

sync_path() {
  local rel="$1"
  if [[ "$MODE" == "push" ]]; then
    rsync "${RSYNC_FLAGS[@]}" "$ROOT_DIR/$rel/" "$REMOTE_ROOT/$rel/"
  elif [[ "$MODE" == "pull" ]]; then
    mkdir -p "$ROOT_DIR/$rel"
    rsync "${RSYNC_FLAGS[@]}" "$REMOTE_ROOT/$rel/" "$ROOT_DIR/$rel/"
  else
    echo "Invalid mode: $MODE (expected push or pull)"
    exit 1
  fi
}

case "$SUBSET" in
  processed) sync_path "data/processed" ;;
  raw)       sync_path "data/raw" ;;
  stats)     sync_path "data/stats" ;;
  insitu)    sync_path "data/insitu" ;;
  outputs)   sync_path "outputs" ;;
  all)
    sync_path "data/raw"
    sync_path "data/weights"
    sync_path "data/processed"
    sync_path "data/stats"
    sync_path "data/insitu"
    ;;
  *)
    echo "Unknown subset: $SUBSET"
    exit 1
    ;;
esac
