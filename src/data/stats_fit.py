"""Strictly training-only climatology, standardization, and dry/wet quantile fitting.

Zero-leakage contract (Contract Test #2):
  - All statistics MUST be fit exclusively on dates <= TRAIN_END ("2023-07-31").
  - Accumulation uses float64; persisted outputs are cast to float32.
  - Every output bundle carries metadata `fit_end_date == TRAIN_END`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from configs.constants import (
    CLIM_WINDOW_DAYS,
    DRY_QUANTILE,
    STD_EPS,
    TRAIN_END,
    TRAIN_START,
    WET_QUANTILE,
    ZSCORE_CLIP,
)
from src.utils.time_utils import doy_clim_idx, parse_date


@dataclass
class PixelTrainStats:
    """Training-only per-pixel statistics for one variable."""

    clim: object  # np.ndarray float32 (365, H, W)
    std: object  # np.ndarray float32 (H, W)
    q20: object  # np.ndarray float32 (H, W)
    q80: object  # np.ndarray float32 (H, W)
    fit_start_date: str
    fit_end_date: str


def fit_train_stats(
    data: object,
    dates: list[date] | list[str],
    window_days: int = CLIM_WINDOW_DAYS,
) -> PixelTrainStats:
    """Fit 31-day circular daily climatology, anomaly std, and q20/q80 strictly on TRAIN split."""
    import numpy as np

    parsed_dates = [parse_date(d) for d in dates]
    train_s = parse_date(TRAIN_START)
    train_e = parse_date(TRAIN_END)

    train_idx = [i for i, d in enumerate(parsed_dates) if train_s <= d <= train_e]
    if not train_idx:
        raise ValueError("No dates within training window [TRAIN_START, TRAIN_END].")
    if max(parsed_dates[i] for i in train_idx) > train_e:
        raise AssertionError("Leakage detected: date exceeds TRAIN_END.")

    arr = np.asarray(data, dtype=np.float64)[train_idx]  # (T_train, H, W)
    _, h, w = arr.shape
    doy_indices = np.array([doy_clim_idx(parsed_dates[i]) for i in train_idx], dtype=np.int32)

    half_w = window_days // 2
    clim = np.full((365, h, w), np.nan, dtype=np.float64)
    for target_doy in range(365):
        dist = np.abs(doy_indices - target_doy)
        circ_dist = np.minimum(dist, 365 - dist)
        in_win = circ_dist <= half_w
        if np.any(in_win):
            with np.errstate(all="ignore"):
                clim[target_doy] = np.nanmean(arr[in_win], axis=0)

    anomalies = arr - clim[doy_indices]
    with np.errstate(all="ignore"):
        std = np.nanstd(anomalies, axis=0)
        q20 = np.nanpercentile(arr, DRY_QUANTILE * 100.0, axis=0)
        q80 = np.nanpercentile(arr, WET_QUANTILE * 100.0, axis=0)

    std = np.where(np.isfinite(std), np.maximum(std, STD_EPS), np.nan)

    return PixelTrainStats(
        clim=clim.astype(np.float32),
        std=std.astype(np.float32),
        q20=q20.astype(np.float32),
        q80=q80.astype(np.float32),
        fit_start_date=TRAIN_START,
        fit_end_date=TRAIN_END,
    )


def apply_standardize(
    data: object,
    dates: list[date] | list[str],
    stats: PixelTrainStats,
    clip_val: float = ZSCORE_CLIP,
):
    """Apply (X - clim[doy]) / max(std, STD_EPS) clipped to [-5, 5]."""
    import numpy as np

    if stats.fit_end_date != TRAIN_END:
        raise AssertionError(
            f"Leakage guard failed: stats.fit_end_date={stats.fit_end_date!r} != {TRAIN_END!r}"
        )

    arr = np.asarray(data, dtype=np.float64)
    doy_indices = np.array([doy_clim_idx(d) for d in dates], dtype=np.int32)
    denom = np.maximum(np.asarray(stats.std, dtype=np.float64), STD_EPS)
    z = (arr - np.asarray(stats.clim, dtype=np.float64)[doy_indices]) / denom[None, :, :]
    z = np.clip(z, -clip_val, clip_val)
    return z.astype(np.float32)
