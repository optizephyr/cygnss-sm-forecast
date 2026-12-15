"""Standardized training controller for PyTorch and LightGBM runs.

Writes artifacts under `outputs/runs/{run_id}/`:
  - config_resolved.yaml
  - model.pt / model.txt
  - train_log.csv
  - preds_test.zarr
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from configs.constants import (
    SEED_DEFAULT,
    TRAIN_BATCH_SIZE,
    TRAIN_EARLY_STOP_PATIENCE,
    TRAIN_GRAD_CLIP_NORM,
    TRAIN_LR,
    TRAIN_MAX_SAMPLES_PER_EPOCH,
    TRAIN_WEIGHT_DECAY,
)
from configs.paths import run_dir
from src.utils.seed import set_seed


@dataclass
class TrainConfig:
    run_id: str
    lr: float = TRAIN_LR
    weight_decay: float = TRAIN_WEIGHT_DECAY
    grad_clip_norm: float = TRAIN_GRAD_CLIP_NORM
    patience: int = TRAIN_EARLY_STOP_PATIENCE
    batch_size: int = TRAIN_BATCH_SIZE
    max_samples_per_epoch: int = TRAIN_MAX_SAMPLES_PER_EPOCH
    max_epochs: int = 80
    seed: int = SEED_DEFAULT


def prepare_run_dir(cfg: TrainConfig, extra_meta: dict[str, Any] | None = None) -> Path:
    """Create run directory, fix random seed, and persist resolved YAML config."""
    import yaml

    set_seed(cfg.seed)
    out = run_dir(cfg.run_id)
    out.mkdir(parents=True, exist_ok=True)
    payload = asdict(cfg)
    if extra_meta:
        payload.update(extra_meta)
    (out / "config_resolved.yaml").write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return out


def pinball_loss(pred_q, target, quantiles: tuple[float, ...]):
    """Multi-quantile Pinball loss for probabilistic head (`pred_q: (B, T, Q)`)."""
    import torch

    q = torch.tensor(quantiles, dtype=pred_q.dtype, device=pred_q.device).view(1, 1, -1)
    err = target.unsqueeze(-1) - pred_q
    return torch.maximum(q * err, (q - 1.0) * err).mean()
