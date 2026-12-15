"""Strictly training-only climatology, standardization, seasonal quantiles, and baseline fitting.

Zero-leakage contract (Contract Test #2):
  - All statistics MUST be fit exclusively on dates <= TRAIN_END ("2023-07-31").
  - Accumulation uses float64; persisted outputs are cast to float32.
  - Primary extreme dry/wet thresholds use 31-day circular seasonal quantiles (`q20_doy`, `q80_doy`)
    to measure anomalies relative to the same calendar period (annual quantiles retained for reference).
  - Every output bundle carries metadata `fit_end_date == TRAIN_END`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from configs.constants import (
    CLIM_WINDOW_DAYS,
    DRY_QUANTILE,
    SM_MAX_VALID,
    SM_MIN_VALID,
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
    q20_doy: object  # np.ndarray float32 (365, H, W) - primary 31d circular seasonal 20% threshold
    q80_doy: object  # np.ndarray float32 (365, H, W) - primary 31d circular seasonal 80% threshold
    q20_annual: object  # np.ndarray float32 (H, W) - reference annual raw 20% quantile
    q80_annual: object  # np.ndarray float32 (H, W) - reference annual raw 80% quantile
    fit_start_date: str
    fit_end_date: str

    @property
    def q20(self):
        """Backwards-compatible alias pointing to primary seasonal q20_doy."""
        return self.q20_doy

    @property
    def q80(self):
        """Backwards-compatible alias pointing to primary seasonal q80_doy."""
        return self.q80_doy


def convert_amsr2_sm_to_volumetric(raw_sm, units_attr: str | None = None):
    """Safely convert AMSR2 LPRM soil moisture from percent (0-100) to volumetric (m^3/m^3).

    Per NASA LPRM README section 3.4, `soil_moisture_x` is stored in `percent` with
    `scale_factor = 1`. Guards against double-scaling when input is already volumetric.
    """
    import numpy as np

    arr = np.asarray(raw_sm, dtype=np.float64)
    finite = np.isfinite(arr)
    if not finite.any():
        return arr.astype(np.float32)

    unit_norm = (units_attr or "").strip().lower()
    in_pct_range = finite & (arr >= 0.0) & (arr <= 100.0)
    if not in_pct_range.any():
        return np.full(arr.shape, np.nan, dtype=np.float32)
    p95_val = float(np.nanpercentile(arr[in_pct_range], 95.0))

    is_percent = unit_norm in {"%", "percent", "percentage"}
    is_volumetric = unit_norm in {"m3/m3", "m^3/m^3", "cm3/cm3", "cm^3/cm^3", "fraction"}

    if is_percent:
        # Guard against already-converted volumetric values carrying stale metadata
        if p95_val > 1.0:
            arr = arr / 100.0
    elif not is_volumetric and p95_val > 1.0:
        arr = arr / 100.0

    arr = np.where((arr >= SM_MIN_VALID) & (arr <= SM_MAX_VALID), arr, np.nan)
    return arr.astype(np.float32)


def fit_train_stats(
    data: object,
    dates: list[date] | list[str],
    window_days: int = CLIM_WINDOW_DAYS,
) -> PixelTrainStats:
    """Fit 31-day circular daily climatology, anomaly std, and seasonal q20/q80 strictly on TRAIN split."""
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
    q20_doy = np.full((365, h, w), np.nan, dtype=np.float64)
    q80_doy = np.full((365, h, w), np.nan, dtype=np.float64)

    for target_doy in range(365):
        dist = np.abs(doy_indices - target_doy)
        circ_dist = np.minimum(dist, 365 - dist)
        in_win = circ_dist <= half_w
        if np.any(in_win):
            win_arr = arr[in_win]
            with np.errstate(all="ignore"):
                clim[target_doy] = np.nanmean(win_arr, axis=0)
                q20_doy[target_doy] = np.nanpercentile(win_arr, DRY_QUANTILE * 100.0, axis=0)
                q80_doy[target_doy] = np.nanpercentile(win_arr, WET_QUANTILE * 100.0, axis=0)

    anomalies = arr - clim[doy_indices]
    with np.errstate(all="ignore"):
        std = np.nanstd(anomalies, axis=0)
        q20_annual = np.nanpercentile(arr, DRY_QUANTILE * 100.0, axis=0)
        q80_annual = np.nanpercentile(arr, WET_QUANTILE * 100.0, axis=0)

    std = np.where(np.isfinite(std), np.maximum(std, STD_EPS), np.nan)

    return PixelTrainStats(
        clim=clim.astype(np.float32),
        std=std.astype(np.float32),
        q20_doy=q20_doy.astype(np.float32),
        q80_doy=q80_doy.astype(np.float32),
        q20_annual=q20_annual.astype(np.float32),
        q80_annual=q80_annual.astype(np.float32),
        fit_start_date=TRAIN_START,
        fit_end_date=TRAIN_END,
    )


def apply_standardize(
    data: object,
    dates: list[date] | list[str],
    stats: PixelTrainStats,
    clip_val: float | None = ZSCORE_CLIP,
):
    """Apply (X - clim[doy]) / max(std, STD_EPS). Pass clip_val=None to preserve unclipped targets."""
    import numpy as np

    if stats.fit_end_date != TRAIN_END:
        raise AssertionError(
            f"Leakage guard failed: stats.fit_end_date={stats.fit_end_date!r} != {TRAIN_END!r}"
        )

    arr = np.asarray(data, dtype=np.float64)
    doy_indices = np.array([doy_clim_idx(d) for d in dates], dtype=np.int32)
    denom = np.maximum(np.asarray(stats.std, dtype=np.float64), STD_EPS)
    z = (arr - np.asarray(stats.clim, dtype=np.float64)[doy_indices]) / denom[None, :, :]
    if clip_val is not None:
        z = np.clip(z, -clip_val, clip_val)
    return z.astype(np.float32)


def fit_per_lead_linear_decay(y0_oof, y_future_by_lead: dict[int, object]) -> dict[int, float]:
    """Fit per-lead zero-intercept linear decay coefficients alpha_tau on training OOF initial estimates.

    Predicts y_hat(t0 + tau) = alpha_tau * y0_hat(t0). Use time-blocked out-of-fold initial estimates
    from the training split to avoid optimistic in-sample Lead-0 bias.
    """
    import numpy as np

    h = np.asarray(y0_oof, dtype=np.float64)
    coeffs: dict[int, float] = {}
    for lead, y_fut in y_future_by_lead.items():
        b = np.asarray(y_fut, dtype=np.float64)
        m = np.isfinite(h) & np.isfinite(b)
        if not m.any():
            coeffs[lead] = 0.0
            continue
        denom = float(np.sum(h[m] * h[m]))
        coeffs[lead] = float(np.sum(h[m] * b[m]) / denom) if denom > 0.0 else 0.0
    return coeffs


def fit_ar1_phi(series_train) -> float:
    """Fit centered 1-day lag AR(1) parameter phi strictly on training anomalies (multi-step uses phi^tau)."""
    import numpy as np

    arr = np.asarray(series_train, dtype=np.float64)
    if arr.shape[0] < 2:
        return 0.0
    x = arr[:-1]
    y = arr[1:]
    m = np.isfinite(x) & np.isfinite(y)
    if not m.any():
        return 0.0
    denom = float(np.sum(x[m] * x[m]))
    return float(np.clip(np.sum(x[m] * y[m]) / denom, -0.999, 0.999)) if denom > 0.0 else 0.0
