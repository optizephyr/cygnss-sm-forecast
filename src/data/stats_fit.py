"""Strictly training-only climatology, deterministic unit conversion, seasonal quantiles, and baselines.

Zero-leakage contract (Contract Test #2):
  - All statistics MUST be fit exclusively on dates <= TRAIN_END ("2023-07-31").
  - Accumulation uses float64; persisted outputs are cast to float32.
  - Climatology (`clim`) supports explicit minimum sample count & pre-registered fallback
    (`none` | `expand_61` | `expand_61_then_annual`) with per-DOY fallback codes recorded.
  - Primary seasonal extreme thresholds (`q20_doy`, `q80_doy`) NEVER silently fall back to
    annual quantiles when seasonal coverage is below `min_valid_samples` (remain NaN).
  - Every output bundle carries metadata `fit_end_date == TRAIN_END`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from datetime import date

from configs.constants import (
    CLIM_MIN_VALID_SAMPLES,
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

VALID_CLIM_FALLBACKS: tuple[str, ...] = ("none", "expand_61", "expand_61_then_annual")
PERCENT_UNITS: frozenset[str] = frozenset({"%", "percent", "percentage"})
VOLUMETRIC_UNITS: frozenset[str] = frozenset({"m3/m3", "m^3/m^3", "cm3/cm3", "cm^3/cm^3", "fraction"})


@dataclass
class PixelTrainStats:
    """Training-only per-pixel statistics for one variable."""

    clim: object  # np.ndarray float32 (365, H, W)
    std: object  # np.ndarray float32 (H, W)
    q20_doy: object  # np.ndarray float32 (365, H, W) - 31d seasonal 20% threshold (no silent annual fallback)
    q80_doy: object  # np.ndarray float32 (365, H, W) - 31d seasonal 80% threshold (no silent annual fallback)
    q20_annual: object  # np.ndarray float32 (H, W) - reference annual raw 20% quantile
    q80_annual: object  # np.ndarray float32 (H, W) - reference annual raw 80% quantile
    clim_fallback_code: object  # np.ndarray uint8 (365, H, W): 0=31d, 1=61d, 2=annual, 3=missing
    fit_start_date: str
    fit_end_date: str

    @property
    def q20(self):
        return self.q20_doy

    @property
    def q80(self):
        return self.q80_doy


def convert_amsr2_sm_to_volumetric(
    raw_sm,
    units_attr: str | None,
    *,
    fill_value: float | None = None,
    scale_factor: float = 1.0,
    add_offset: float = 0.0,
) -> tuple[object, str]:
    """Deterministically convert AMSR2 LPRM soil moisture to volumetric (m^3/m^3) & return updated unit.

    Per NASA LPRM README section 3.4, `soil_moisture_x` is stored in `percent` (`scale_factor=1`).
    Rules:
      1. Decode `fill_value` and apply `scale_factor` / `add_offset` first.
      2. Known percent unit (`%` / `percent` / `percentage`) ALWAYS divides by 100.0 (chunk-invariant).
      3. Known volumetric unit (`m^3/m^3` / `cm^3/cm^3` / etc.) NEVER divides.
      4. Missing or unknown `units_attr` ALWAYS raises `ValueError` (never guessed silently).
      5. Value distribution is used ONLY to emit a `UserWarning`, never to override explicit units.
    """
    import numpy as np

    unit_norm = (units_attr or "").strip().lower()
    if unit_norm not in PERCENT_UNITS and unit_norm not in VOLUMETRIC_UNITS:
        raise ValueError(
            f"Unknown or missing AMSR2 soil moisture units_attr={units_attr!r}; "
            f"expected percent ({sorted(PERCENT_UNITS)}) or volumetric ({sorted(VOLUMETRIC_UNITS)})."
        )

    arr = np.asarray(raw_sm, dtype=np.float64)
    if fill_value is not None:
        if np.isnan(fill_value):
            arr = np.where(np.isnan(arr), np.nan, arr)
        else:
            arr = np.where(arr == float(fill_value), np.nan, arr)

    arr = arr * float(scale_factor) + float(add_offset)
    finite = np.isfinite(arr)

    if unit_norm in PERCENT_UNITS:
        if finite.any():
            p95 = float(np.nanpercentile(arr[finite], 95.0))
            if p95 <= 1.0:
                warnings.warn(
                    f"units_attr={units_attr!r} specifies percent, but decoded p95={p95:.4f} <= 1.0; "
                    "dividing deterministically by 100.0 — verify input was not already volumetric.",
                    UserWarning,
                    stacklevel=2,
                )
        arr = arr / 100.0
    else:
        if finite.any():
            p95 = float(np.nanpercentile(arr[finite], 95.0))
            if p95 > 1.0:
                warnings.warn(
                    f"units_attr={units_attr!r} specifies volumetric, but decoded p95={p95:.4f} > 1.0; "
                    "values > 0.70 will be masked — verify source units are not percent.",
                    UserWarning,
                    stacklevel=2,
                )

    arr = np.where((arr >= SM_MIN_VALID) & (arr <= SM_MAX_VALID), arr, np.nan)
    return arr.astype(np.float32), "m^3/m^3"


def _window_quantiles(values, counts):
    """Vectorized linear nanquantiles along time, including ragged satellite samples."""
    import numpy as np

    ordered = np.sort(np.moveaxis(values, 0, -1), axis=-1)
    for q in (DRY_QUANTILE, WET_QUANTILE):
        rank = np.maximum(counts - 1, 0) * q
        left = np.floor(rank).astype(int)
        right = np.ceil(rank).astype(int)
        a = np.take_along_axis(ordered, left[..., None], -1)[..., 0]
        b = np.take_along_axis(ordered, right[..., None], -1)[..., 0]
        yield a + (rank - left) * (b - a)


def fit_train_stats(
    data: object,
    dates: list[date] | list[str],
    window_days: int = CLIM_WINDOW_DAYS,
    min_valid_samples: int = CLIM_MIN_VALID_SAMPLES,
    clim_fallback: str = "expand_61_then_annual",
) -> PixelTrainStats:
    """Fit 31-day circular daily climatology, anomaly std, and seasonal q20/q80 strictly on TRAIN split."""
    import numpy as np

    if clim_fallback not in VALID_CLIM_FALLBACKS:
        raise ValueError(
            f"Unknown clim_fallback={clim_fallback!r}; expected one of {VALID_CLIM_FALLBACKS}"
        )
    if min_valid_samples < 1:
        raise ValueError(f"min_valid_samples must be >= 1, got {min_valid_samples}")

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
    half_w_61 = 30
    clim = np.full((365, h, w), np.nan, dtype=np.float64)
    q20_doy = np.full((365, h, w), np.nan, dtype=np.float64)
    q80_doy = np.full((365, h, w), np.nan, dtype=np.float64)
    # 0 = primary 31d window, 1 = expanded 61d window, 2 = annual mean fallback, 3 = missing
    fb_code = np.full((365, h, w), 3, dtype=np.uint8)

    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        annual_count = np.sum(np.isfinite(arr), axis=0)
        annual_mean = np.where(annual_count >= min_valid_samples, np.nanmean(arr, axis=0), np.nan)
        q20_annual = np.where(
            annual_count >= min_valid_samples, np.nanpercentile(arr, DRY_QUANTILE * 100.0, axis=0), np.nan
        )
        q80_annual = np.where(
            annual_count >= min_valid_samples, np.nanpercentile(arr, WET_QUANTILE * 100.0, axis=0), np.nan
        )

    for target_doy in range(365):
        dist = np.abs(doy_indices - target_doy)
        circ_dist = np.minimum(dist, 365 - dist)

        in_win = circ_dist <= half_w
        if np.any(in_win):
            win_arr = arr[in_win]
            cnt = np.sum(np.isfinite(win_arr), axis=0)
            ok = cnt >= min_valid_samples
            if np.any(ok):
                with np.errstate(all="ignore"):
                    w_mean = np.nansum(win_arr, axis=0) / np.maximum(cnt, 1)
                    w_q20, w_q80 = _window_quantiles(win_arr, cnt)
                clim[target_doy] = np.where(ok, w_mean, clim[target_doy])
                q20_doy[target_doy] = np.where(ok, w_q20, q20_doy[target_doy])
                q80_doy[target_doy] = np.where(ok, w_q80, q80_doy[target_doy])
                fb_code[target_doy] = np.where(ok, 0, fb_code[target_doy])

        # Pre-registered fallback applies ONLY to `clim`, NEVER silently to primary event quantiles
        need_fb = ~np.isfinite(clim[target_doy])
        if np.any(need_fb) and clim_fallback in ("expand_61", "expand_61_then_annual"):
            in_win61 = circ_dist <= half_w_61
            if np.any(in_win61):
                win61 = arr[in_win61]
                cnt61 = np.sum(np.isfinite(win61), axis=0)
                ok61 = need_fb & (cnt61 >= min_valid_samples)
                if np.any(ok61):
                    with np.errstate(all="ignore"):
                        m61 = np.nansum(win61, axis=0) / np.maximum(cnt61, 1)
                    clim[target_doy] = np.where(ok61, m61, clim[target_doy])
                    fb_code[target_doy] = np.where(ok61, 1, fb_code[target_doy])

        need_ann = ~np.isfinite(clim[target_doy])
        if np.any(need_ann) and clim_fallback == "expand_61_then_annual":
            ok_ann = need_ann & np.isfinite(annual_mean)
            if np.any(ok_ann):
                clim[target_doy] = np.where(ok_ann, annual_mean, clim[target_doy])
                fb_code[target_doy] = np.where(ok_ann, 2, fb_code[target_doy])

    anomalies = arr - clim[doy_indices]
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        std = np.nanstd(anomalies, axis=0)
    std = np.where(np.isfinite(std), np.maximum(std, STD_EPS), np.nan)

    return PixelTrainStats(
        clim=clim.astype(np.float32),
        std=std.astype(np.float32),
        q20_doy=q20_doy.astype(np.float32),
        q80_doy=q80_doy.astype(np.float32),
        q20_annual=q20_annual.astype(np.float32),
        q80_annual=q80_annual.astype(np.float32),
        clim_fallback_code=fb_code,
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
    """Fit per-lead zero-intercept linear decay coefficients alpha_tau on training OOF initial estimates."""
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
