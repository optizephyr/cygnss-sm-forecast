"""Experiment 5A (frozen-model temporal sensitivity) & 5B (controlled subsampling for retraining).

Exp 5A (`slice_type = "cf_mode"`, zero-retrain sensitivity analysis on frozen models):
  - cf0_orig      : original daily CYGNSS 5-channel sequence
  - cf1_smap_freq : intersection mask (CYGNSS valid & SMAP valid); reflects both orbit & QC overlap
  - cf2_no_age    : replace `cyg_age` channel (index 2) with training-set mean constant
  - cf3_shuffle   : randomly permute T_in history steps (run across multiple seeds)

Exp 5B (`slice_type = "cf_retrain_mode"`, controlled subsampling applied on FULL calendar BEFORE
splitting samples, followed by full model retraining):
  - apply_fixed_phase_subsampling     : keep every `step_days` starting at `phase_offset` on full axis
  - apply_latest_matched_sparse_hist  : preserve latest valid obs & its age while sparsifying earlier steps
"""

from __future__ import annotations

from configs.constants import SAT_MAX_AGE_DAYS, SEED_DEFAULT
from src.data.sat_encoding import encode_satellite_5ch


def apply_cf1_smap_freq(
    cyg_z_anom,
    smap_valid_mask,
    valid_land_mask,
    max_age_days: int = SAT_MAX_AGE_DAYS,
):
    """Exp 5A (frozen sensitivity): intersect CYGNSS with SMAP valid mask and recompute 5 channels."""
    import numpy as np

    masked_cyg = np.where(np.asarray(smap_valid_mask, dtype=bool), cyg_z_anom, np.nan)
    return encode_satellite_5ch(masked_cyg, valid_land_mask, max_age_days=max_age_days)


def apply_cf2_no_age(x_hist_sat, age_mean_const: float, age_channel_idx: int = 2):
    """Exp 5A (frozen sensitivity): replace satellite age channel with training-set mean constant."""
    import numpy as np

    out = np.array(x_hist_sat, copy=True)
    out[..., age_channel_idx] = float(age_mean_const)
    return out


def apply_cf3_shuffle(x_hist_sat, seed: int = SEED_DEFAULT):
    """Exp 5A (frozen sensitivity): shuffle temporal axis (`axis=1` for `(B, T_in, C)`) per sample."""
    import numpy as np

    rng = np.random.default_rng(seed)
    out = np.array(x_hist_sat, copy=True)
    if out.ndim != 3:
        raise ValueError(f"Expected (B, T_in, C), got {out.shape}")
    for b in range(out.shape[0]):
        perm = rng.permutation(out.shape[1])
        out[b] = out[b, perm]
    return out


def apply_fixed_phase_subsampling(
    z_anom_full,
    valid_land_mask,
    step_days: int,
    phase_offset: int = 0,
    max_age_days: int = SAT_MAX_AGE_DAYS,
):
    """Exp 5B (retrain control): subsample on the FULL calendar axis before slicing windows.

    Keeps observations only on calendar indices `t` where `(t - phase_offset) % step_days == 0`,
    then recomputes all 5 channels consistently (avoiding per-window phase resets).
    """
    import numpy as np

    if step_days < 1:
        raise ValueError(f"step_days must be >= 1, got {step_days}")
    arr = np.asarray(z_anom_full, dtype=np.float32)
    t_len = arr.shape[0]
    keep_t = ((np.arange(t_len) - phase_offset) % step_days) == 0
    sub = np.where(keep_t[:, None, None], arr, np.nan)
    return encode_satellite_5ch(sub, valid_land_mask, max_age_days=max_age_days)


def apply_latest_matched_sparse_hist(
    z_anom_window,
    valid_land_mask,
    step_days: int = 3,
    phase_offset: int = 0,
    max_age_days: int = SAT_MAX_AGE_DAYS,
):
    """Exp 5B control separating observation freshness from historical sampling density.

    Preserves each pixel's most recent valid observation (and thus identical final `val` and `age`
    at `t_0`) while subsampling all earlier timesteps by `step_days`.
    """
    import numpy as np

    if step_days < 1:
        raise ValueError(f"step_days must be >= 1, got {step_days}")
    arr = np.asarray(z_anom_window, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D (T, H, W) array, got {arr.shape}")
    t_len, h, w = arr.shape
    land = np.asarray(valid_land_mask, dtype=bool)
    valid = np.isfinite(arr) & land[None, :, :]

    keep_t = ((np.arange(t_len) - phase_offset) % step_days) == 0
    keep_mask = np.broadcast_to(keep_t[:, None, None], (t_len, h, w)).copy()

    # Force-retain the latest valid observation for every pixel so final freshness/age is unchanged
    has_any = valid.any(axis=0)
    rev_first = np.argmax(valid[::-1], axis=0)
    last_idx = (t_len - 1) - rev_first
    rr, cc = np.nonzero(has_any)
    keep_mask[last_idx[rr, cc], rr, cc] = True

    sub = np.where(keep_mask, arr, np.nan)
    return encode_satellite_5ch(sub, valid_land_mask, max_age_days=max_age_days)
