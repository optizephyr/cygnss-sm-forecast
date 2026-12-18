"""Experiment 5A (frozen-model temporal sensitivity) & 5B (controlled global-calendar subsampling).

Exp 5A (`slice_type = "cf_mode"`, zero-retrain sensitivity analysis on frozen models):
  - Covers `g1_cyg` (single-sat) and `g4_cyg_smap` (dual-sat: quantifies frozen dual-sat model
    sensitivity to CYGNSS temporal perturbations with SMAP & meteorology held fixed).
  - Resolves channel indices strictly by `FeatureSchema` channel names (refuses to operate on
    disabled/zeroed slots and never mutates SMAP or meteorology columns).

Exp 5B (`slice_type = "cf_retrain_mode"`, controlled subsampling using GLOBAL calendar indices):
  - apply_fixed_phase_subsampling     : keep every `step_days` starting at `phase_offset` on full axis
  - apply_latest_matched_sparse_hist  : base subsampling uses global calendar index + lookback history
                                        reservation, then restores each pixel's latest valid observation
                                        on or before `ref_idx` (strictly zero lookahead past `ref_idx`).
"""

from __future__ import annotations

from configs.constants import HIST_LEN, SAT_MAX_AGE_DAYS, SEED_DEFAULT, sat_channel_names
from src.data.dataset import FeatureSchema
from src.data.sat_encoding import encode_satellite_5ch


def apply_cf1_smap_freq(
    cyg_z_anom,
    smap_valid_mask,
    valid_land_mask,
    max_age_days: int = SAT_MAX_AGE_DAYS,
    exclude_center_3x3: bool = False,
):
    """Exp 5A (frozen sensitivity): intersect CYGNSS with SMAP valid mask and recompute 5 channels."""
    import numpy as np

    masked_cyg = np.where(np.asarray(smap_valid_mask, dtype=bool), cyg_z_anom, np.nan)
    return encode_satellite_5ch(
        masked_cyg,
        valid_land_mask,
        max_age_days=max_age_days,
        exclude_center_3x3=exclude_center_3x3,
    )


def _resolve_target_sat_indices(schema: FeatureSchema, sat: str) -> list[int]:
    if sat not in schema.active_satellites:
        raise ValueError(
            f"Satellite {sat!r} is disabled/zeroed in group={schema.group!r} "
            f"(active={schema.active_satellites}); refusing to apply Exp 5A perturbation."
        )
    target_names = sat_channel_names(sat)
    return [schema.hist_channels.index(name) for name in target_names]


def apply_cf2_no_age(
    x_hist,
    age_mean_const: float,
    *,
    schema: FeatureSchema | None = None,
    sat: str = "cyg",
    age_channel_idx: int | None = None,
):
    """Exp 5A (frozen sensitivity): replace ONLY the target satellite's age channel with a constant.

    When `schema` is provided, locates `f"{sat}_age"` by exact channel name (e.g., index 7 in
    Stage 2/3 fixed dual-satellite slots, index 2 in Stage 1 single-satellite) and refuses to
    operate on a disabled satellite slot. Without `schema`, refuses tensors wider than 5 channels
    unless `age_channel_idx` is explicitly supplied.
    """
    import numpy as np

    out = np.array(x_hist, copy=True)
    if schema is not None:
        if out.shape[-1] != len(schema.hist_channels):
            raise ValueError(
                f"x_hist channel width {out.shape[-1]} != schema hist_channels {len(schema.hist_channels)}"
            )
        _resolve_target_sat_indices(schema, sat)
        idx = schema.hist_channels.index(f"{sat}_age")
    elif age_channel_idx is not None:
        idx = int(age_channel_idx)
    else:
        if out.shape[-1] != 5:
            raise ValueError(
                f"Ambiguous age channel for width {out.shape[-1]} != 5: pass `schema` (preferred) "
                "or explicit `age_channel_idx` to avoid overwriting SMAP channels."
            )
        idx = 2

    out[..., idx] = float(age_mean_const)
    return out


def apply_cf3_shuffle(
    x_hist,
    seed: int = SEED_DEFAULT,
    *,
    schema: FeatureSchema | None = None,
    sat: str = "cyg",
    target_channel_indices: list[int] | tuple[int, ...] | None = None,
):
    """Exp 5A (frozen sensitivity): permute ONLY the target satellite's 5 channels with ONE shared order.

    Leaves all non-target columns (e.g., SMAP 5 channels and historical meteorology) bit-for-bit intact.
    """
    import numpy as np

    out = np.array(x_hist, copy=True)
    if out.ndim != 3:
        raise ValueError(f"Expected (B, T_in, C), got {out.shape}")

    if schema is not None:
        if out.shape[-1] != len(schema.hist_channels):
            raise ValueError(
                f"x_hist channel width {out.shape[-1]} != schema hist_channels {len(schema.hist_channels)}"
            )
        cols = _resolve_target_sat_indices(schema, sat)
    elif target_channel_indices is not None:
        cols = list(target_channel_indices)
    else:
        if out.shape[-1] != 5:
            raise ValueError(
                f"Refusing to shuffle all {out.shape[-1]} channels without `schema` or "
                "`target_channel_indices` (would corrupt SMAP & meteorology columns)."
            )
        cols = list(range(5))

    rng = np.random.default_rng(seed)
    n_batch, t_in = out.shape[0], out.shape[1]
    perms = np.argsort(rng.random((n_batch, t_in)), axis=1)
    target_view = out[:, :, cols]
    out[:, :, cols] = np.take_along_axis(target_view, perms[:, :, None], axis=1)
    return out


def apply_fixed_phase_subsampling(
    z_anom_full,
    valid_land_mask,
    step_days: int,
    phase_offset: int = 0,
    max_age_days: int = SAT_MAX_AGE_DAYS,
    exclude_center_3x3: bool = False,
):
    """Exp 5B (retrain control): subsample on the FULL calendar axis before slicing windows."""
    import numpy as np

    if step_days < 1:
        raise ValueError(f"step_days must be >= 1, got {step_days}")
    arr = np.asarray(z_anom_full, dtype=np.float32)
    t_len = arr.shape[0]
    keep_t = ((np.arange(t_len) - phase_offset) % step_days) == 0
    sub = np.where(keep_t[:, None, None], arr, np.nan)
    return encode_satellite_5ch(
        sub,
        valid_land_mask,
        max_age_days=max_age_days,
        exclude_center_3x3=exclude_center_3x3,
    )


def apply_latest_matched_sparse_hist(
    z_anom_full,
    valid_land_mask,
    ref_idx: int,
    hist_len: int = HIST_LEN,
    step_days: int = 3,
    phase_offset: int = 0,
    max_age_days: int = SAT_MAX_AGE_DAYS,
    exclude_center_3x3: bool = False,
):
    """Exp 5B freshness-matched control using GLOBAL calendar base subsampling & lookback reservation."""
    import numpy as np

    if step_days < 1:
        raise ValueError(f"step_days must be >= 1, got {step_days}")
    arr = np.asarray(z_anom_full, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D (T, H, W) array, got {arr.shape}")
    if ref_idx < hist_len - 1 or ref_idx >= arr.shape[0]:
        raise ValueError(
            f"ref_idx={ref_idx} out of valid range [{hist_len - 1}, {arr.shape[0] - 1}]"
        )

    lookback_start = max(0, ref_idx - (hist_len - 1) - max_age_days)
    causal_slice = arr[lookback_start : ref_idx + 1]  # strictly <= ref_idx
    t_sub, h, w = causal_slice.shape
    land = np.asarray(valid_land_mask, dtype=bool)
    valid = np.isfinite(causal_slice) & land[None, :, :]

    global_t = np.arange(lookback_start, ref_idx + 1)
    keep_t = ((global_t - phase_offset) % step_days) == 0
    keep_mask = np.broadcast_to(keep_t[:, None, None], (t_sub, h, w)).copy()

    has_any = valid.any(axis=0)
    rev_first = np.argmax(valid[::-1], axis=0)
    last_local_idx = (t_sub - 1) - rev_first
    rr, cc = np.nonzero(has_any)
    keep_mask[last_local_idx[rr, cc], rr, cc] = True

    sub = np.where(keep_mask, causal_slice, np.nan)
    enc = encode_satellite_5ch(
        sub,
        valid_land_mask,
        max_age_days=max_age_days,
        exclude_center_3x3=exclude_center_3x3,
    )
    return enc[-hist_len:]
