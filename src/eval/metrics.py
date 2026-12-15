"""Deterministic, tendency, extreme-event, and probabilistic soil moisture metrics."""

from __future__ import annotations

from configs.constants import SIG_DELTA_THRESH


def pearson_r(pred, obs) -> float:
    import numpy as np

    p = np.asarray(pred, dtype=np.float64)
    o = np.asarray(obs, dtype=np.float64)
    m = np.isfinite(p) & np.isfinite(o)
    if m.sum() < 2:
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


def ubrmse(pred, obs) -> float:
    import numpy as np

    p = np.asarray(pred, dtype=np.float64)
    o = np.asarray(obs, dtype=np.float64)
    m = np.isfinite(p) & np.isfinite(o)
    if not m.any():
        return float("nan")
    p, o = p[m], o[m]
    return float(np.sqrt(np.mean(((p - np.mean(p)) - (o - np.mean(o))) ** 2)))


def direction_hit_rate(pred_delta, obs_delta, min_abs_obs: float = 0.0) -> float:
    """Fraction of samples where sign(pred_delta) == sign(obs_delta), optionally on |obs| > thresh."""
    import numpy as np

    p = np.asarray(pred_delta, dtype=np.float64)
    o = np.asarray(obs_delta, dtype=np.float64)
    m = np.isfinite(p) & np.isfinite(o) & (np.abs(o) > min_abs_obs)
    if not m.any():
        return float("nan")
    return float(np.mean(np.sign(p[m]) == np.sign(o[m])))


def kge(pred_abs, obs_abs) -> float:
    """Kling-Gupta Efficiency on reconstructed physical volumetric soil moisture (m^3/m^3)."""
    import numpy as np

    p = np.asarray(pred_abs, dtype=np.float64)
    o = np.asarray(obs_abs, dtype=np.float64)
    m = np.isfinite(p) & np.isfinite(o)
    if m.sum() < 2:
        return float("nan")
    p, o = p[m], o[m]
    r = pearson_r(p, o)
    alpha = np.std(p) / np.std(o) if np.std(o) > 0 else float("nan")
    beta = np.mean(p) / np.mean(o) if np.mean(o) != 0 else float("nan")
    return float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))


def csi_binary(pred_event, obs_event) -> float:
    """Critical Success Index = TP / (TP + FP + FN) for dry (<20%) or wet (>80%) extremes."""
    import numpy as np

    p = np.asarray(pred_event, dtype=bool)
    o = np.asarray(obs_event, dtype=bool)
    tp = int(np.sum(p & o))
    fp = int(np.sum(p & ~o))
    fn = int(np.sum(~p & o))
    denom = tp + fp + fn
    return float(tp / denom) if denom > 0 else float("nan")


def summarize_tendency_metrics(pred_delta, obs_delta) -> dict[str, float]:
    return {
        "r_delta": pearson_r(pred_delta, obs_delta),
        "mae_delta": mae(pred_delta, obs_delta),
        "dir_hit_all": direction_hit_rate(pred_delta, obs_delta, min_abs_obs=0.0),
        "dir_hit_sig": direction_hit_rate(pred_delta, obs_delta, min_abs_obs=SIG_DELTA_THRESH),
    }
