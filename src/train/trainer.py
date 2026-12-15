"""Standardized training controller with full SHA-256 config digest & directory collision guard.

Writes artifacts under `outputs/runs/{run_id}__cfg{sha[:8]}/`:
  - config_resolved.yaml (contains full 64-char `cfg_sha256` digest)
  - model.pt / model.txt
  - train_log.csv
  - preds_test.zarr
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from configs.constants import (
    HIST_LEN,
    SAT_MAX_AGE_DAYS,
    SEED_DEFAULT,
    TRAIN_BATCH_SIZE,
    TRAIN_EARLY_STOP_PATIENCE,
    TRAIN_GRAD_CLIP_NORM,
    TRAIN_LR,
    TRAIN_MAX_SAMPLES_PER_EPOCH,
    TRAIN_WEIGHT_DECAY,
    build_run_dir_name,
    compute_config_sha256,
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
    # Experiment variant disambiguators (folded into full SHA-256 config digest)
    hist_len: int = HIST_LEN
    max_age_days: int = SAT_MAX_AGE_DAYS
    latency_cyg: int = 0
    latency_smap: int = 0
    hist_met_mode: str = "reanalysis"
    val_mode: str = "full"
    rad_mode: str = "ssrd"
    sub_step_days: int = 1
    sub_phase: int = 0
    variant: str = "default"


def _dump_config_text(payload: dict[str, Any]) -> str:
    try:
        import yaml

        return yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    except ImportError:
        return json.dumps(payload, indent=2, ensure_ascii=False)


def _load_config_text(text: str) -> dict[str, Any]:
    try:
        import yaml

        loaded = yaml.safe_load(text)
        return loaded if isinstance(loaded, dict) else {}
    except ImportError:
        loaded = json.loads(text)
        return loaded if isinstance(loaded, dict) else {}


def prepare_run_dir(
    cfg: TrainConfig,
    extra_meta: dict[str, Any] | None = None,
    base_runs_dir: Path | None = None,
) -> tuple[Path, str]:
    """Create collision-safe run directory, fix random seed, and persist resolved config + full SHA-256.

    Refuses to overwrite an existing directory whose recorded full 64-char `cfg_sha256` differs.
    Returns `(run_directory_path, full_cfg_sha256)`.
    """
    set_seed(cfg.seed)
    payload = asdict(cfg)
    if extra_meta:
        payload.update(extra_meta)
    payload.pop("cfg_sha256", None)

    cfg_sha256 = compute_config_sha256(payload)
    dir_name = build_run_dir_name(cfg.run_id, cfg_sha256)
    out = (base_runs_dir / dir_name) if base_runs_dir is not None else run_dir(dir_name)
    cfg_path = out / "config_resolved.yaml"

    if cfg_path.is_file():
        existing = _load_config_text(cfg_path.read_text(encoding="utf-8"))
        existing_sha = existing.get("cfg_sha256")
        if existing_sha is not None and existing_sha != cfg_sha256:
            raise FileExistsError(
                f"Config SHA-256 collision / mismatch in {out}: "
                f"existing={existing_sha} vs new={cfg_sha256}. Refusing to overwrite."
            )

    out.mkdir(parents=True, exist_ok=True)
    to_write = dict(payload)
    to_write["cfg_sha256"] = cfg_sha256
    cfg_path.write_text(_dump_config_text(to_write), encoding="utf-8")
    return out, cfg_sha256


def pinball_loss(pred_q, target, quantiles: tuple[float, ...]):
    """Multi-quantile Pinball loss for probabilistic head (`pred_q: (B, T, Q)`)."""
    import torch

    q = torch.tensor(quantiles, dtype=pred_q.dtype, device=pred_q.device).view(1, 1, -1)
    err = target.unsqueeze(-1) - pred_q
    return torch.maximum(q * err, (q - 1.0) * err).mean()
