"""Deterministic, physical/anomaly tendency, precipitation-error, and extreme-event metrics.

Strictly enforces v2.2 evaluation conventions:
  - Separate reporting of future state, physical tendency (theta_{t+tau} - theta_t), and
    relative-to-climatology anomaly tendency (Y'_{t+tau} - Y'_t).
  - Unclipped raw physical truth for KGE and physical direction hit rate.
  - Identical valid-station subset at both endpoints when computing co-located pixel-average tendency.
  - Valid masks constructed BEFORE threshold comparisons & boolean conversion (NaN never becomes True/False).
  - Consecutive multi-day event extraction with 1-valid-normal-day merging, boundary censoring, and
    Lead-k Hit Rate.
"""

from __future__ import annotations

from configs.constants import (
    EVENT_MAX_MERGE_GAP_DAYS,
    EVENT_MIN_CONSEC_DAYS,
    SIG_DELTA_THRESH,
)


def pearson_r(pred, obs, min_samples: int = 2) -> float:
    import numpy as np

    p = np.asarray(pred, dtype=np.float64)
    o = np.asarray(obs, dtype=np.float64)
    m = np.isfinite(p) & np.isfinite(o)
    if int(m.sum()) < min_samples:
        return float("nan")
    p, o = p[m], o[m]
    sp, so = np.std(p), np.std(o)
    if sp == 0.0 or so == 0.0:
        return float("nan")
    return float(np.corrcoef(p, o)[0, 1])


def mae(pred, obs) -> float:
    import numpy as np

    p = np.asarray(pred, dtype=np.float64)
    o = np.asarray(obs, dtype=np.float64)
    m = np.isfinite(p) & np.isfinite(o)
    return float(np.mean(np.abs(p[m] - o[m]))) if m.any() else float("nan")


def rmse(pred, obs) -> float:
    import numpy as np

    p = np.asarray(pred, dtype=np.float64)
    o = np.asarray(obs, dtype=np.float64)
    m = np.isfinite(p) & np.isfinite(o)
    return float(np.sqrt(np.mean((p[m] - o[m]) ** 2))) if m.any() else float("nan")


def ubrmse(pred, obs) -> float:
    import numpy as np

    p = np.asarray(pred, dtype=np.float64)
    o = np.asarray(obs, dtype=np.float64)
    m = np.isfinite(p) & np.isfinite(o)
    if not m.any():
        return float("nan")
    p, o = p[m], o[m]
    return float(np.sqrt(np.mean(((p - np.mean(p)) - (o - np.mean(o))) ** 2)))


def reconstruct_physical_sm(z_anom, clim_doy, std_pixel):
    """Reconstruct physical volumetric soil moisture: theta = z * std + clim[doy]."""
    import numpy as np

    return (
        np.asarray(z_anom, dtype=np.float64) * np.asarray(std_pixel, dtype=np.float64)
        + np.asarray(clim_doy, dtype=np.float64)
    )


def physical_tendency_from_states(z_fut, clim_fut, z_init, clim_init, std_pixel):
    """Derive physical change (theta_hat(t0+tau) - theta_hat(t0)) using target & ref climatologies.

    IMPORTANT: Pass the forecast-time initial state estimate `z_init = y0_hat(t0)`, NEVER the
    unavailable true target state `Y'(t0)`, when reconstructing model tendency predictions.
    """
    theta_fut = reconstruct_physical_sm(z_fut, clim_fut, std_pixel)
    theta_init = reconstruct_physical_sm(z_init, clim_init, std_pixel)
    return theta_fut - theta_init


def direction_hit_rate(pred_delta, obs_delta, min_abs_obs: float = 0.0) -> float:
    """Fraction of samples where sign(pred_delta) == sign(obs_delta), optionally on |obs| > thresh."""
    import numpy as np

    p = np.asarray(pred_delta, dtype=np.float64)
    o = np.asarray(obs_delta, dtype=np.float64)
    m = np.isfinite(p) & np.isfinite(o) & (np.abs(o) > min_abs_obs)
    if not m.any():
        return float("nan")
    return float(np.mean(np.sign(p[m]) == np.sign(o[m])))


def kge(pred_abs, obs_abs, min_samples: int = 2) -> float:
    """Kling-Gupta Efficiency against UNCLIPPED raw physical volumetric soil moisture (m^3/m^3)."""
    import numpy as np

    p = np.asarray(pred_abs, dtype=np.float64)
    o = np.asarray(obs_abs, dtype=np.float64)
    m = np.isfinite(p) & np.isfinite(o)
    if int(m.sum()) < min_samples:
        return float("nan")
    p, o = p[m], o[m]
    r = pearson_r(p, o, min_samples=min_samples)
    so = np.std(o)
    mo = np.mean(o)
    if not np.isfinite(r) or so == 0.0 or mo == 0.0:
        return float("nan")
    alpha = np.std(p) / so
    beta = np.mean(p) / mo
    return float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))


def threshold_event_with_mask(values, threshold, op: str = "<"):
    """Construct `(event_bool, valid_mask)` BEFORE threshold comparison so NaN never turns into False."""
    import numpy as np

    v = np.asarray(values, dtype=np.float64)
    th = np.asarray(threshold, dtype=np.float64)
    valid = np.isfinite(v) & np.isfinite(th)
    if op == "<":
        ev = np.where(valid, v < th, False)
    elif op == "<=":
        ev = np.where(valid, v <= th, False)
    elif op == ">":
        ev = np.where(valid, v > th, False)
    elif op == ">=":
        ev = np.where(valid, v >= th, False)
    else:
        raise ValueError(f"Unsupported op={op!r}; expected one of '<', '<=', '>', '>='")
    return ev.astype(bool), valid.astype(bool)


def _coerce_binary_with_valid_mask(pred_event, obs_event, valid_mask=None):
    """Safely extract paired boolean arrays & finite mask without turning NaN floats into True."""
    import numpy as np

    p_raw = np.asarray(pred_event)
    o_raw = np.asarray(obs_event)
    if p_raw.shape != o_raw.shape:
        raise ValueError(f"Shape mismatch: {p_raw.shape} vs {o_raw.shape}")

    p_valid = np.ones(p_raw.shape, dtype=bool) if p_raw.dtype == bool else np.isfinite(p_raw.astype(np.float64))
    o_valid = np.ones(o_raw.shape, dtype=bool) if o_raw.dtype == bool else np.isfinite(o_raw.astype(np.float64))
    m = p_valid & o_valid
    if valid_mask is not None:
        m = m & np.asarray(valid_mask, dtype=bool)

    p_bool = p_raw[m].astype(bool) if p_raw.dtype == bool else (p_raw[m].astype(np.float64) != 0.0)
    o_bool = o_raw[m].astype(bool) if o_raw.dtype == bool else (o_raw[m].astype(np.float64) != 0.0)
    return p_bool, o_bool, m


def csi_binary(pred_event, obs_event, valid_mask=None) -> float:
    """Critical Success Index = TP / (TP + FP + FN) on jointly valid entries only."""
    return binary_event_metrics(pred_event, obs_event, valid_mask=valid_mask)["csi"]


def binary_event_metrics(pred_event, obs_event, valid_mask=None) -> dict[str, float]:
    """Return TPR, FPR, and CSI on jointly valid entries (excludes NaNs before boolean conversion)."""
    import numpy as np

    p, o, m = _coerce_binary_with_valid_mask(pred_event, obs_event, valid_mask=valid_mask)
    if not m.any():
        return {"tpr": float("nan"), "fpr": float("nan"), "csi": float("nan"), "n_valid": 0}

    tp = int(np.sum(p & o))
    fp = int(np.sum(p & ~o))
    fn = int(np.sum(~p & o))
    tn = int(np.sum(~p & ~o))

    tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else float("nan")
    csi = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else float("nan")
    return {"tpr": tpr, "fpr": fpr, "csi": csi, "n_valid": int(m.sum())}


def extract_consecutive_events(
    event_bool_1d,
    valid_mask_1d,
    opposite_anom_1d=None,
    min_consec_days: int = EVENT_MIN_CONSEC_DAYS,
    max_merge_gap: int = EVENT_MAX_MERGE_GAP_DAYS,
) -> list[tuple[int, int]]:
    """Extract `(start_idx, end_idx)` inclusive runs of >=min_consec_days valid anomaly days.

    Merges adjacent eligible runs separated by at most `max_merge_gap` VALID NORMAL days (missing
    days and opposite-sign anomaly days NEVER bridge two runs).
    """
    import numpy as np

    ev = np.asarray(event_bool_1d, dtype=bool)
    val = np.asarray(valid_mask_1d, dtype=bool)
    opp = np.zeros_like(ev) if opposite_anom_1d is None else np.asarray(opposite_anom_1d, dtype=bool)
    n = len(ev)

    # Step 1: extract raw qualifying runs of >= min_consec_days
    runs: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if val[i] and ev[i]:
            j = i
            while j + 1 < n and val[j + 1] and ev[j + 1]:
                j += 1
            if (j - i + 1) >= min_consec_days:
                runs.append((i, j))
            i = j + 1
        else:
            i += 1

    if not runs or max_merge_gap <= 0:
        return runs

    # Step 2: merge runs separated only by <= max_merge_gap valid, non-opposite normal days
    merged: list[tuple[int, int]] = [runs[0]]
    for s, e in runs[1:]:
        prev_s, prev_e = merged[-1]
        gap_len = s - prev_e - 1
        if 0 < gap_len <= max_merge_gap:
            gap_slice = slice(prev_e + 1, s)
            if bool(np.all(val[gap_slice] & ~ev[gap_slice] & ~opp[gap_slice])):
                merged[-1] = (prev_s, e)
                continue
        merged.append((s, e))
    return merged


def lead_k_hit_rate(event_lead_days, n_eligible_events: int, k_days: int) -> float:
    """Fraction of ALL eligible true events warned at least `k_days` ahead (unhit = NaN/None)."""
    if n_eligible_events <= 0:
        return float("nan")
    hits = sum(
        1
        for ld in event_lead_days
        if ld is not None and ld == ld and float(ld) >= float(k_days)
    )
    return float(hits / n_eligible_events)


def daily_abs_precip_error_sum(tp_nwp_daily, tp_ref_daily, axis: int = -1):
    """Sum of daily absolute precipitation errors (mm) avoiding opposite-sign timing cancellation."""
    import numpy as np

    nwp = np.asarray(tp_nwp_daily, dtype=np.float64)
    ref = np.asarray(tp_ref_daily, dtype=np.float64)
    return np.sum(np.abs(nwp - ref), axis=axis)


def signed_precip_bias_sum(tp_nwp_daily, tp_ref_daily, axis: int = -1):
    """Signed cumulative precipitation bias (mm) over the window (positive = wet bias / false alarm)."""
    import numpy as np

    nwp = np.asarray(tp_nwp_daily, dtype=np.float64)
    ref = np.asarray(tp_ref_daily, dtype=np.float64)
    return np.sum(nwp - ref, axis=axis)


def pixel_site_aggregate_tendency(site_series_init, site_series_fut):
    """Compute co-located pixel-average tendency using the EXACT same valid station subset at both dates."""
    import numpy as np

    s0 = np.asarray(site_series_init, dtype=np.float64)
    s1 = np.asarray(site_series_fut, dtype=np.float64)
    if s0.shape != s1.shape:
        raise ValueError(f"Shape mismatch: {s0.shape} vs {s1.shape}")
    both_valid = np.isfinite(s0) & np.isfinite(s1)
    diff = np.where(both_valid, s1 - s0, 0.0)
    cnt = np.sum(both_valid, axis=-1)
    out = np.full(cnt.shape, np.nan, dtype=np.float64)
    ok = cnt > 0
    out[ok] = np.sum(diff, axis=-1)[ok] / cnt[ok]
    return out


def summarize_tendency_metrics(
    pred_delta,
    obs_delta,
    sig_thresh: float = SIG_DELTA_THRESH,
) -> dict[str, float]:
    return {
        "r_delta": pearson_r(pred_delta, obs_delta),
        "mae_delta": mae(pred_delta, obs_delta),
        "rmse_delta": rmse(pred_delta, obs_delta),
        "dir_hit_all": direction_hit_rate(pred_delta, obs_delta, min_abs_obs=0.0),
        "dir_hit_sig": direction_hit_rate(pred_delta, obs_delta, min_abs_obs=sig_thresh),
    }
