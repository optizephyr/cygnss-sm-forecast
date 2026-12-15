"""Deterministic, physical/anomaly tendency, precipitation-error, and extreme-event metrics.

Strictly enforces v2.1 evaluation conventions:
  - Separate reporting of future state, physical tendency (theta_{t+tau} - theta_t), and
    relative-to-climatology anomaly tendency (Y'_{t+tau} - Y'_t).
  - Unclipped raw physical truth for KGE and physical direction hit rate.
  - Identical valid-station subset at both endpoints when computing co-located pixel-average tendency.
  - Daily sum of absolute precipitation errors (mm) rather than net 5-day sum difference.
"""

from __future__ import annotations

from configs.constants import SIG_DELTA_THRESH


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


def csi_binary(pred_event, obs_event) -> float:
    """Critical Success Index = TP / (TP + FP + FN); returns NaN when TP + FP + FN == 0."""
    import numpy as np

    p = np.asarray(pred_event, dtype=bool)
    o = np.asarray(obs_event, dtype=bool)
    tp = int(np.sum(p & o))
    fp = int(np.sum(p & ~o))
    fn = int(np.sum(~p & o))
    denom = tp + fp + fn
    return float(tp / denom) if denom > 0 else float("nan")


def binary_event_metrics(pred_event, obs_event) -> dict[str, float]:
    """Return TPR (hit rate), FPR (false alarm rate), and CSI with explicit empty-denominator guards."""
    import numpy as np

    p = np.asarray(pred_event, dtype=bool)
    o = np.asarray(obs_event, dtype=bool)
    tp = int(np.sum(p & o))
    fp = int(np.sum(p & ~o))
    fn = int(np.sum(~p & o))
    tn = int(np.sum(~p & ~o))

    tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else float("nan")
    csi = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else float("nan")
    return {"tpr": tpr, "fpr": fpr, "csi": csi}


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
    """Compute co-located pixel-average tendency using the EXACT same valid station subset at both dates.

    Args:
        site_series_init: `(..., N_stations)` values at t_0 (NaN = missing)
        site_series_fut : `(..., N_stations)` values at t_0 + tau (NaN = missing)
    Returns:
        `(...,)` pixel-average change (mean over stations valid at BOTH t_0 and t_0 + tau; NaN if none).
    """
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
