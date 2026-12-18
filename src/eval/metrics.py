"""Deterministic, paired 4-group, physical/anomaly tendency, precip-error, and event-opportunity metrics.

Strictly enforces v2.3 evaluation conventions:
  - Explicit separation of original eligible set `E` (failure-rate denominator) and joint success
    set `J` (conditional paired/4-group comparison via `paired_mae_diff` & `four_group_paired_mae_summary`).
  - Separate `summarize_physical_tendency_metrics` (requires explicit physical threshold > 0) and
    `summarize_anomaly_tendency_metrics` (standardized sigma threshold).
  - Pre-masked threshold comparison (`threshold_event_with_mask`) and NaN-safe binary metrics.
  - Opportunity-table event warning evaluation (`evaluate_event_warnings_with_opportunities`) enforcing
    identical opportunity set for numerator & denominator, Day 2..H-2 full symmetric ±1d tolerance +
    2-day same-run confirmation, cross-run alert track merging, and Lead-k Hit Rate.
"""

from __future__ import annotations

from typing import Any

from configs.constants import (
    EVENT_MAX_MERGE_GAP_DAYS,
    EVENT_MIN_CONSEC_DAYS,
    EVENT_ONSET_TOL_DAYS,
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


def paired_mae_diff(pred_a, pred_b, obs, eligible_mask=None) -> dict[str, Any]:
    """Compute paired MAE difference `MAE(a) - MAE(b)` strictly on joint success set `J ⊆ E`.

    Failure rates are ALWAYS denominated by the original eligible set `E` (never by `J`).
    """
    import numpy as np

    a = np.asarray(pred_a, dtype=np.float64)
    b = np.asarray(pred_b, dtype=np.float64)
    y = np.asarray(obs, dtype=np.float64)
    if not (a.shape == b.shape == y.shape):
        raise ValueError(f"Shape mismatch: {a.shape}, {b.shape}, {y.shape}")

    e_mask = (
        np.isfinite(y)
        if eligible_mask is None
        else (np.asarray(eligible_mask, dtype=bool) & np.isfinite(y))
    )
    n_eligible = int(np.sum(e_mask))
    if n_eligible == 0:
        return {
            "mae_a": float("nan"),
            "mae_b": float("nan"),
            "diff_a_minus_b": float("nan"),
            "n_eligible": 0,
            "n_joint": 0,
            "fail_rate_a": float("nan"),
            "fail_rate_b": float("nan"),
            "full_eligible_estimable": False,
        }

    ok_a = e_mask & np.isfinite(a)
    ok_b = e_mask & np.isfinite(b)
    j_mask = ok_a & ok_b
    n_joint = int(np.sum(j_mask))

    fail_a = float(1.0 - np.sum(ok_a) / n_eligible)
    fail_b = float(1.0 - np.sum(ok_b) / n_eligible)

    if n_joint == 0:
        mae_a = mae_b = diff_ab = float("nan")
    else:
        mae_a = float(np.mean(np.abs(a[j_mask] - y[j_mask])))
        mae_b = float(np.mean(np.abs(b[j_mask] - y[j_mask])))
        diff_ab = mae_a - mae_b

    return {
        "mae_a": mae_a,
        "mae_b": mae_b,
        "diff_a_minus_b": diff_ab,
        "n_eligible": n_eligible,
        "n_joint": n_joint,
        "fail_rate_a": fail_a,
        "fail_rate_b": fail_b,
        "full_eligible_estimable": (n_joint == n_eligible),
    }


def four_group_paired_mae_summary(
    pred_a,
    pred_b,
    pred_c,
    pred_d,
    obs,
    eligible_mask=None,
) -> dict[str, Any]:
    """Compute Exp 3 2x2 paired MAE differences & interaction strictly on the 4-group joint mask `J ⊆ E`.

    Returns per-group failure rates denominated by original eligible set `E`, conditional `A-B`,
    `C-D`, and interaction `(C-D)-(A-B)` on `J`, and `full_eligible_estimable = (n_joint == n_eligible)`.
    """
    import numpy as np

    a = np.asarray(pred_a, dtype=np.float64)
    b = np.asarray(pred_b, dtype=np.float64)
    c = np.asarray(pred_c, dtype=np.float64)
    d = np.asarray(pred_d, dtype=np.float64)
    y = np.asarray(obs, dtype=np.float64)
    if not (a.shape == b.shape == c.shape == d.shape == y.shape):
        raise ValueError("All 4 prediction arrays and obs must share identical shapes")

    e_mask = (
        np.isfinite(y)
        if eligible_mask is None
        else (np.asarray(eligible_mask, dtype=bool) & np.isfinite(y))
    )
    n_eligible = int(np.sum(e_mask))
    if n_eligible == 0:
        nan = float("nan")
        return {
            "n_eligible": 0,
            "n_joint": 0,
            "full_eligible_estimable": False,
            "fail_rates": {"A": nan, "B": nan, "C": nan, "D": nan},
            "mae": {"A": nan, "B": nan, "C": nan, "D": nan},
            "diff_a_minus_b": nan,
            "diff_c_minus_d": nan,
            "interaction_cd_minus_ab": nan,
        }

    ok_a = e_mask & np.isfinite(a)
    ok_b = e_mask & np.isfinite(b)
    ok_c = e_mask & np.isfinite(c)
    ok_d = e_mask & np.isfinite(d)
    j_mask = ok_a & ok_b & ok_c & ok_d
    n_joint = int(np.sum(j_mask))

    fail_rates = {
        "A": float(1.0 - np.sum(ok_a) / n_eligible),
        "B": float(1.0 - np.sum(ok_b) / n_eligible),
        "C": float(1.0 - np.sum(ok_c) / n_eligible),
        "D": float(1.0 - np.sum(ok_d) / n_eligible),
    }

    if n_joint == 0:
        nan = float("nan")
        return {
            "n_eligible": n_eligible,
            "n_joint": 0,
            "full_eligible_estimable": False,
            "fail_rates": fail_rates,
            "mae": {"A": nan, "B": nan, "C": nan, "D": nan},
            "diff_a_minus_b": nan,
            "diff_c_minus_d": nan,
            "interaction_cd_minus_ab": nan,
        }

    maes = {
        "A": float(np.mean(np.abs(a[j_mask] - y[j_mask]))),
        "B": float(np.mean(np.abs(b[j_mask] - y[j_mask]))),
        "C": float(np.mean(np.abs(c[j_mask] - y[j_mask]))),
        "D": float(np.mean(np.abs(d[j_mask] - y[j_mask]))),
    }
    diff_ab = maes["A"] - maes["B"]
    diff_cd = maes["C"] - maes["D"]
    return {
        "n_eligible": n_eligible,
        "n_joint": n_joint,
        "full_eligible_estimable": (n_joint == n_eligible),
        "fail_rates": fail_rates,
        "mae": maes,
        "diff_a_minus_b": diff_ab,
        "diff_c_minus_d": diff_cd,
        "interaction_cd_minus_ab": diff_cd - diff_ab,
    }


def reconstruct_physical_sm(z_anom, clim_doy, std_pixel):
    """Reconstruct physical volumetric soil moisture: theta = z * std + clim[doy]."""
    import numpy as np

    return np.asarray(z_anom, dtype=np.float64) * np.asarray(
        std_pixel, dtype=np.float64
    ) + np.asarray(clim_doy, dtype=np.float64)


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

    p_valid = (
        np.ones(p_raw.shape, dtype=bool)
        if p_raw.dtype == bool
        else np.isfinite(p_raw.astype(np.float64))
    )
    o_valid = (
        np.ones(o_raw.shape, dtype=bool)
        if o_raw.dtype == bool
        else np.isfinite(o_raw.astype(np.float64))
    )
    m = p_valid & o_valid
    if valid_mask is not None:
        m = m & np.asarray(valid_mask, dtype=bool)

    p_bool = p_raw[m].astype(bool) if p_raw.dtype == bool else (p_raw[m].astype(np.float64) != 0.0)
    o_bool = o_raw[m].astype(bool) if o_raw.dtype == bool else (o_raw[m].astype(np.float64) != 0.0)
    return p_bool, o_bool, m


def csi_binary(pred_event, obs_event, valid_mask=None) -> float:
    """Critical Success Index = TP / (TP + FP + FN) on jointly valid entries only."""
    return binary_event_metrics(pred_event, obs_event, valid_mask=valid_mask)["csi"]


def binary_event_metrics(
    pred_event, obs_event, valid_mask=None, *, min_samples=0
) -> dict[str, float]:
    """Return TPR, FPR, and CSI on jointly valid entries (excludes NaNs before boolean conversion)."""
    import numpy as np

    p, o, m = _coerce_binary_with_valid_mask(pred_event, obs_event, valid_mask=valid_mask)
    n_pos, n_neg = int(o.sum()), int((~o).sum())
    counts = dict(n_valid=n_pos + n_neg, n_pos=n_pos, n_neg=n_neg, inestimable_reason=None)
    if not m.any() or min(n_pos, n_neg) < min_samples:
        return dict(
            counts,
            tpr=np.nan,
            fpr=np.nan,
            csi=np.nan,
            inestimable_reason="insufficient_positive_or_negative_samples",
        )

    tp = int(np.sum(p & o))
    fp = int(np.sum(p & ~o))
    fn = int(np.sum(~p & o))
    tn = int(np.sum(~p & ~o))

    tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else float("nan")
    csi = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else float("nan")
    return dict(counts, tpr=tpr, fpr=fpr, csi=csi)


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
    opp = (
        np.zeros_like(ev) if opposite_anom_1d is None else np.asarray(opposite_anom_1d, dtype=bool)
    )
    n = len(ev)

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
        1 for ld in event_lead_days if ld is not None and ld == ld and float(ld) >= float(k_days)
    )
    return float(hits / n_eligible_events)


def evaluate_event_warnings_with_opportunities(
    obs_event_bool_1d,
    obs_valid_mask_1d,
    scheduled_release_days: list[int] | tuple[int, ...],
    pred_runs_by_release: dict[int, tuple[object, object]],
    horizon_days: int,
    k_days: int,
    *,
    obs_opposite_bool_1d=None,
    min_consec_days: int = EVENT_MIN_CONSEC_DAYS,
    max_merge_gap: int = EVENT_MAX_MERGE_GAP_DAYS,
    onset_tol_days: int = EVENT_ONSET_TOL_DAYS,
) -> dict[str, Any]:
    """Evaluate consecutive-event early warnings with identical opportunity sets for numerator & denominator.

    Single-run full symmetric tolerance (`|pred_onset - true_onset| <= onset_tol_days`) plus
    `min_consec_days` confirmation requires `d = true_onset - release_day + 1` in
    `[1 + onset_tol_days, horizon_days - min_consec_days - onset_tol_days + 1]`
    (i.e. Day 2..8 for H=10 -> max lead 7d; Day 2..5 for H=7 -> max lead 4d).
    """
    true_events = extract_consecutive_events(
        obs_event_bool_1d,
        obs_valid_mask_1d,
        opposite_anom_1d=obs_opposite_bool_1d,
        min_consec_days=min_consec_days,
        max_merge_gap=max_merge_gap,
    )

    sched_set = sorted(set(int(r) for r in scheduled_release_days))
    # Full symmetric tolerance bounds on 1-based lead day d = true_onset - r + 1
    d_min_full = 1 + onset_tol_days
    d_max_full = horizon_days - min_consec_days - onset_tol_days + 1

    # 1. Build per-event opportunity sets strictly from the scheduled release calendar
    eligible_events: list[tuple[int, int, set[int]]] = []
    censored_events: list[tuple[int, int]] = []
    for t_start, t_end in true_events:
        opp_releases: set[int] = set()
        for r in sched_set:
            lead_ahead = t_start - r
            d = lead_ahead + 1
            if lead_ahead >= k_days and d_min_full <= d <= d_max_full:
                opp_releases.add(r)
        if opp_releases:
            eligible_events.append((t_start, t_end, opp_releases))
        else:
            censored_events.append((t_start, t_end))

    # 2. Extract same-run predicted events and merge cross-run alerts into unique alert tracks
    raw_alerts: list[tuple[int, int, int]] = []  # (pred_onset, pred_end, release_day)
    for r in sched_set:
        if r not in pred_runs_by_release:
            continue
        p_ev, p_val, *opposite = pred_runs_by_release[r]
        local_runs = extract_consecutive_events(
            p_ev,
            p_val,
            opposite_anom_1d=opposite[0] if opposite else None,
            min_consec_days=min_consec_days,
            max_merge_gap=max_merge_gap,
        )
        for ls, le in local_runs:
            raw_alerts.append((r + ls, r + le, r))

    # Merge alerts with same direction whose predicted onsets differ by <= 1d OR intervals overlap
    raw_alerts.sort(key=lambda x: (x[0], x[2], x[1]))
    tracks: list[dict[str, Any]] = []
    for po, pe, r in raw_alerts:
        merged_into = None
        for tr in tracks:
            if (
                abs(po - tr["onset_min"]) <= 1
                or abs(po - tr["onset_max"]) <= 1
                or (po <= tr["end_max"] and pe >= tr["onset_min"])
            ):
                merged_into = tr
                break
        if merged_into is not None:
            merged_into["onset_min"] = min(merged_into["onset_min"], po)
            merged_into["onset_max"] = max(merged_into["onset_max"], po)
            merged_into["end_max"] = max(merged_into["end_max"], pe)
            merged_into["members"].append((r, po, pe))
        else:
            tracks.append(
                {
                    "onset_min": po,
                    "onset_max": po,
                    "end_max": pe,
                    "members": [(r, po, pe)],
                }
            )

    # 3. Deterministic 1-to-1 matching: each track matches at most 1 eligible event (earliest release first)
    used_tracks: set[int] = set()
    event_lead_days: list[int | None] = []
    for t_start, _t_end, opp_releases in eligible_events:
        best_candidate: tuple[int, int, int] | None = None  # (release_day, pred_onset, track_idx)
        for tidx, tr in enumerate(tracks):
            if tidx in used_tracks:
                continue
            for r, po, _pe in tr["members"]:
                if r in opp_releases and r <= t_start and abs(po - t_start) <= onset_tol_days:
                    cand = (r, po, tidx)
                    if best_candidate is None or cand < best_candidate:
                        best_candidate = cand
        if best_candidate is not None:
            r_hit, _po_hit, tidx_hit = best_candidate
            used_tracks.add(tidx_hit)
            event_lead_days.append(int(t_start - r_hit))
        else:
            event_lead_days.append(None)

    n_elig = len(eligible_events)
    n_hits = sum(1 for ld in event_lead_days if ld is not None)
    return {
        "n_true_events_total": len(true_events),
        "n_eligible_events": n_elig,
        "n_censored_events": len(censored_events),
        "n_hits": n_hits,
        "n_misses": n_elig - n_hits,
        "n_alert_tracks_total": len(tracks),
        "n_unmatched_alert_tracks": len(tracks) - len(used_tracks),
        "lead_k_hit_rate": lead_k_hit_rate(event_lead_days, n_elig, k_days),
        "event_lead_days": event_lead_days,
    }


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


def pixel_site_aggregate_tendency(
    site_series_init, site_series_fut, profile_tag_init=None, profile_tag_fut=None
):
    """Compute co-located pixel-average tendency using identical valid stations & comparable profiles."""
    import numpy as np

    s0 = np.asarray(site_series_init, dtype=np.float64)
    s1 = np.asarray(site_series_fut, dtype=np.float64)
    if s0.shape != s1.shape:
        raise ValueError(f"Shape mismatch: {s0.shape} vs {s1.shape}")
    both_valid = np.isfinite(s0) & np.isfinite(s1)
    if profile_tag_init is not None or profile_tag_fut is not None:
        if profile_tag_init is None or profile_tag_fut is None:
            raise ValueError("Provide both profile_tag_init and profile_tag_fut together")
        t0 = np.asarray(profile_tag_init)
        t1 = np.asarray(profile_tag_fut)
        both_valid = both_valid & (t0 == t1)
    diff = np.where(both_valid, s1 - s0, 0.0)
    cnt = np.sum(both_valid, axis=-1)
    out = np.full(cnt.shape, np.nan, dtype=np.float64)
    ok = cnt > 0
    out[ok] = np.sum(diff, axis=-1)[ok] / cnt[ok]
    return out


def summarize_anomaly_tendency_metrics(
    pred_delta,
    obs_delta,
    sig_thresh: float = SIG_DELTA_THRESH,
) -> dict[str, Any]:
    """Summarize standardized anomaly tendency metrics (sig_thresh in sigma units, default 0.5)."""
    import numpy as np

    p = np.asarray(pred_delta, dtype=np.float64)
    o = np.asarray(obs_delta, dtype=np.float64)
    m_all = np.isfinite(p) & np.isfinite(o)
    m_sig = m_all & (np.abs(o) > sig_thresh)
    return {
        "r_delta": pearson_r(p, o),
        "mae_delta": mae(p, o),
        "rmse_delta": rmse(p, o),
        "dir_hit_all": direction_hit_rate(p, o, min_abs_obs=0.0),
        "dir_hit_sig": direction_hit_rate(p, o, min_abs_obs=sig_thresh),
        "n_valid": int(np.sum(m_all)),
        "n_sig_samples": int(np.sum(m_sig)),
        "inestimable_reason": None if np.any(m_sig) else "empty_significant_subset",
    }


def summarize_physical_tendency_metrics(
    pred_delta_m3m3,
    obs_delta_m3m3,
    sig_thresh_m3m3: float,
) -> dict[str, Any]:
    """Summarize physical volumetric tendency metrics (`m^3/m^3`); requires explicit `sig_thresh_m3m3 > 0`."""
    import numpy as np

    if sig_thresh_m3m3 <= 0.0 or not np.isfinite(sig_thresh_m3m3):
        raise ValueError(
            f"Physical tendency requires explicit positive sig_thresh_m3m3 (m^3/m^3), got {sig_thresh_m3m3!r}"
        )
    p = np.asarray(pred_delta_m3m3, dtype=np.float64)
    o = np.asarray(obs_delta_m3m3, dtype=np.float64)
    m_all = np.isfinite(p) & np.isfinite(o)
    m_sig = m_all & (np.abs(o) > sig_thresh_m3m3)
    return {
        "r_delta_phys": pearson_r(p, o),
        "mae_delta_phys": mae(p, o),
        "rmse_delta_phys": rmse(p, o),
        "dir_hit_phys_all": direction_hit_rate(p, o, min_abs_obs=0.0),
        "dir_hit_phys_sig": direction_hit_rate(p, o, min_abs_obs=sig_thresh_m3m3),
        "sig_thresh_m3m3": float(sig_thresh_m3m3),
        "n_valid": int(np.sum(m_all)),
        "n_sig_samples": int(np.sum(m_sig)),
        "inestimable_reason": None if np.any(m_sig) else "empty_significant_subset",
    }


def summarize_tendency_metrics(
    pred_delta,
    obs_delta,
    sig_thresh: float = SIG_DELTA_THRESH,
) -> dict[str, Any]:
    """Backwards-compatible alias for standardized anomaly tendency metrics."""
    return summarize_anomaly_tendency_metrics(pred_delta, obs_delta, sig_thresh=sig_thresh)


def probability_metrics(pred_q, obs):
    """Seven physical quantiles on the last axis. Preserve raw quantile identities."""
    import numpy as np

    from configs.constants import QUANTILES

    q = np.asarray(QUANTILES, dtype="f4")
    if pred_q.shape != (*obs.shape, len(q)):
        raise ValueError("Expected seven quantiles per target")
    valid = np.isfinite(obs) & np.isfinite(pred_q).all(-1)
    pred = pred_q[valid]
    err = obs[valid, None] - pred
    losses = np.maximum(q * err, (q - 1) * err).mean(0) if len(pred) else np.full(len(q), np.nan)
    result = {f"pinball_q{int(round(100 * level)):02}": float(v) for level, v in zip(q, losses)}
    result.update(
        pinball=float(losses.mean()), crps_approx=float(2 * losses.mean()), n_prob=int(valid.sum())
    )
    # Piecewise linear integration with zero loss at probability 0 and 1.
    gaps = np.diff(np.r_[0.0, q, 1.0])
    result["crps_trapezoid"] = float(np.dot(losses, gaps[:-1] + gaps[1:]))
    for coverage, i in ((80, 1), (90, 0)):
        lo, hi = pred[:, i], pred[:, -i - 1]
        result[f"picp_{coverage}"] = (
            float(((lo <= obs[valid]) & (obs[valid] <= hi)).mean()) if len(pred) else np.nan
        )
        result[f"mpiw_{coverage}"] = float((hi - lo).mean()) if len(pred) else np.nan
    return result
