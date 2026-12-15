"""Strict causal 5-channel satellite swath-gap encoding and fixed-calendar latency masking.

Fixed channel order per satellite ({sat} in {cyg, smap, amsr2}):
  0. {sat}_val            : standardized anomaly with causal forward-fill (>max_age -> 0.0)
  1. {sat}_mask           : 1.0 if valid observation today else 0.0
  2. {sat}_age            : min(days_since_last_obs, max_age) / max_age in [0.0, 1.0]
  3. {sat}_val_3x3        : 3x3 valid land nanmean (causal forward-fill, >max_age -> 0.0)
  4. {sat}_valid_frac_3x3 : (# valid obs in 3x3) / (# valid_land_mask pixels in 3x3)
"""

from __future__ import annotations

from configs.constants import HIST_LEN, SAT_MAX_AGE_DAYS


def encode_satellite_5ch(
    z_anom,
    valid_land_mask,
    max_age_days: int = SAT_MAX_AGE_DAYS,
):
    """Encode `(T, H, W)` standardized anomaly (NaN = missing) into `(T, 5, H, W)` float32."""
    import numpy as np

    arr = np.asarray(z_anom, dtype=np.float32)
    land = np.asarray(valid_land_mask, dtype=bool)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D (T, H, W) array, got shape {arr.shape}")
    t_len, h, w = arr.shape

    obs_valid = np.isfinite(arr) & land[None, :, :]
    mask_ch = obs_valid.astype(np.float32)

    val_ch = np.zeros((t_len, h, w), dtype=np.float32)
    age_ch = np.ones((t_len, h, w), dtype=np.float32)
    val3_ch = np.zeros((t_len, h, w), dtype=np.float32)
    frac3_ch = np.zeros((t_len, h, w), dtype=np.float32)

    # Precompute 3x3 land denominator via zero-padded shift sum
    land_pad = np.pad(land.astype(np.float32), 1, mode="constant", constant_values=0.0)
    land_3x3_count = np.zeros((h, w), dtype=np.float32)
    for dr in range(3):
        for dc in range(3):
            land_3x3_count += land_pad[dr : dr + h, dc : dc + w]

    last_val = np.zeros((h, w), dtype=np.float32)
    days_since = np.full((h, w), max_age_days + 1, dtype=np.int32)

    last_val3 = np.zeros((h, w), dtype=np.float32)
    days_since3 = np.full((h, w), max_age_days + 1, dtype=np.int32)

    for t in range(t_len):
        valid_t = obs_valid[t]
        vals_t = np.where(valid_t, arr[t], 0.0)

        # Pointwise causal forward-fill
        days_since = np.where(valid_t, 0, np.minimum(days_since + 1, max_age_days + 1))
        last_val = np.where(valid_t, vals_t, last_val)
        active = days_since <= max_age_days
        val_ch[t] = np.where(active, last_val, 0.0)
        age_ch[t] = np.minimum(days_since, max_age_days).astype(np.float32) / float(max_age_days)

        # 3x3 neighborhood valid sum & count
        vals_pad = np.pad(vals_t, 1, mode="constant", constant_values=0.0)
        cnt_pad = np.pad(valid_t.astype(np.float32), 1, mode="constant", constant_values=0.0)
        sum3 = np.zeros((h, w), dtype=np.float32)
        cnt3 = np.zeros((h, w), dtype=np.float32)
        for dr in range(3):
            for dc in range(3):
                sum3 += vals_pad[dr : dr + h, dc : dc + w]
                cnt3 += cnt_pad[dr : dr + h, dc : dc + w]

        has3 = (cnt3 > 0.0) & land
        mean3 = np.where(has3, sum3 / np.maximum(cnt3, 1.0), 0.0)
        days_since3 = np.where(has3, 0, np.minimum(days_since3 + 1, max_age_days + 1))
        last_val3 = np.where(has3, mean3, last_val3)
        val3_ch[t] = np.where(days_since3 <= max_age_days, last_val3, 0.0)
        frac3_ch[t] = np.where(land_3x3_count > 0.0, cnt3 / np.maximum(land_3x3_count, 1.0), 0.0)

    return np.stack([val_ch, mask_ch, age_ch, val3_ch, frac3_ch], axis=1).astype(np.float32)


def mask_for_release_latency(
    z_anom_full,
    ref_idx: int,
    latency_days: int,
    hist_len: int = HIST_LEN,
    max_age_days: int = SAT_MAX_AGE_DAYS,
):
    """Extract lookback slice for ref_idx on a FIXED calendar axis, masking days > ref_idx - latency_days.

    Unlike shifting the history window backward (which would falsely display age=0 at the final step),
    this preserves exact alignment with meteorology on [ref_idx - hist_len + 1 .. ref_idx] while setting
    not-yet-available satellite observations to NaN so age increases naturally through the latency gap.
    """
    import numpy as np

    if latency_days < 0:
        raise ValueError(f"latency_days must be >= 0, got {latency_days}")
    arr = np.asarray(z_anom_full, dtype=np.float32)
    if ref_idx < hist_len - 1 or ref_idx >= arr.shape[0]:
        raise ValueError(f"ref_idx={ref_idx} out of valid range [{hist_len - 1}, {arr.shape[0] - 1}]")

    lookback_start = max(0, ref_idx - (hist_len - 1) - max_age_days - latency_days)
    sub = np.array(arr[lookback_start : ref_idx + 1], copy=True)
    if latency_days > 0:
        cutoff_local = max(0, sub.shape[0] - latency_days)
        sub[cutoff_local:] = np.nan
    return sub


def encode_window_with_latency(
    z_anom_full,
    valid_land_mask,
    ref_idx: int,
    latency_days: int = 0,
    hist_len: int = HIST_LEN,
    max_age_days: int = SAT_MAX_AGE_DAYS,
):
    """Encode a single sample's fixed-calendar `(hist_len, 5, H, W)` tensor under assumed satellite latency."""
    sub = mask_for_release_latency(
        z_anom_full,
        ref_idx=ref_idx,
        latency_days=latency_days,
        hist_len=hist_len,
        max_age_days=max_age_days,
    )
    enc = encode_satellite_5ch(sub, valid_land_mask, max_age_days=max_age_days)
    return enc[-hist_len:]
