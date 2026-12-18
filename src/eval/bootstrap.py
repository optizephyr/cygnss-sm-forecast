"""Statistical significance tests: full-calendar Moving Block Bootstrap, fixed-sequence & latency rules.

Per v2.3 review revisions:
  - Immediately halts and returns `status="obs_inestimable"` (all flags False) when the original
    statistic is non-finite — resampling with replacement can NEVER compensate for ineligible data.
  - Treats `min_valid_resample_frac` (default 0.95) as a quality warning line AND runs an explicit
    worst-case missing-tail check: if placing all invalid bootstrap draws into the adverse tail
    could flip any inference decision, returns `status="ci_inestimable_tail_risk"` with all
    confirmatory flags set to False.
  - Provides `evaluate_fixed_sequence_leads` (stopping at first failed or inestimable lead) and
    `locate_sustained_below_threshold_latency` (backward scan from largest tested latency).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from configs.constants import (
    BOOTSTRAP_BLOCK_DAYS,
    BOOTSTRAP_MIN_VALID_FRAC,
    BOOTSTRAP_N,
    CI_ALPHA,
    SEED_DEFAULT,
)


@dataclass(frozen=True)
class BootstrapDiffResult:
    diff_a_minus_b: float
    ci_lo: float
    ci_hi: float
    tost_lo: float
    tost_hi: float
    alpha: float
    tost_alpha: float
    delta: float
    significant_two_sided: bool
    improved_above_zero: bool
    improved_above_delta: bool
    degraded_below_zero: bool
    below_delta_upper: bool
    equivalent_within_delta: bool
    p_value: float = float("nan")
    n_valid_resamples: int = BOOTSTRAP_N
    valid_resample_frac: float = 1.0
    tail_sensitive_to_missing: bool = False
    status: str = (
        "ok"  # "ok" | "obs_inestimable" | "ci_inestimable_low_valid" | "ci_inestimable_tail_risk"
    )

    @property
    def significant_05(self) -> bool:
        """Backwards-compatible alias for two-sided difference flag."""
        return self.significant_two_sided


def _quantile_with_missing_at_neg_inf(valid_sorted, n_miss: int, q: float) -> float:
    """Exact NumPy linear-interpolation quantile of [n_miss * (-inf), *valid_sorted] without inf arithmetic."""
    n_valid = len(valid_sorted)
    if n_valid == 0:
        return float("nan")
    n_total = n_valid + n_miss
    h = q * (n_total - 1)
    if h < n_miss:
        return float("-inf")
    h_adj = h - n_miss
    lo = min(int(h_adj), n_valid - 1)
    hi = min(lo + 1, n_valid - 1)
    frac = max(0.0, min(1.0, h_adj - lo))
    return float((1.0 - frac) * valid_sorted[lo] + frac * valid_sorted[hi])


def _quantile_with_missing_at_pos_inf(valid_sorted, n_miss: int, q: float) -> float:
    """Exact NumPy linear-interpolation quantile of [*valid_sorted, n_miss * (+inf)] without inf arithmetic."""
    n_valid = len(valid_sorted)
    if n_valid == 0:
        return float("nan")
    n_total = n_valid + n_miss
    h = q * (n_total - 1)
    if h > n_valid - 1:
        return float("inf")
    lo = min(int(h), n_valid - 1)
    hi = min(lo + 1, n_valid - 1)
    frac = max(0.0, min(1.0, h - lo))
    return float((1.0 - frac) * valid_sorted[lo] + frac * valid_sorted[hi])


def _inestimable_result(
    *,
    obs_val: float,
    alpha: float,
    tost_alpha: float,
    delta: float,
    n_valid: int,
    n_resamples: int,
    status: str,
    ci_lo: float = float("nan"),
    ci_hi: float = float("nan"),
    tost_lo: float = float("nan"),
    tost_hi: float = float("nan"),
    tail_sensitive: bool = False,
) -> BootstrapDiffResult:
    return BootstrapDiffResult(
        diff_a_minus_b=obs_val,
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        tost_lo=tost_lo,
        tost_hi=tost_hi,
        alpha=alpha,
        tost_alpha=tost_alpha,
        delta=delta,
        significant_two_sided=False,
        improved_above_zero=False,
        improved_above_delta=False,
        degraded_below_zero=False,
        below_delta_upper=False,
        equivalent_within_delta=False,
        n_valid_resamples=n_valid,
        valid_resample_frac=float(n_valid / n_resamples) if n_resamples > 0 else 0.0,
        tail_sensitive_to_missing=tail_sensitive,
        status=status,
    )


def moving_block_bootstrap_calendar(
    n_calendar_days: int,
    stat_fn: Callable[[object], float],
    block_days: int = BOOTSTRAP_BLOCK_DAYS,
    n_resamples: int = BOOTSTRAP_N,
    alpha: float = CI_ALPHA,
    seed: int = SEED_DEFAULT,
    delta: float = 0.0,
    tost_alpha: float = 0.05,
    min_valid_resample_frac: float = BOOTSTRAP_MIN_VALID_FRAC,
) -> BootstrapDiffResult:
    """Moving Block Bootstrap on a COMPLETE calendar axis with original-sample & tail-risk guards.

    Convention: positive `stat_fn` values represent IMPROVEMENT (e.g., `MAE_SMAP - MAE_Dual > 0`).
    For the 4 confirmatory sequences (overall one-sided FWER=0.05 -> per-sequence one-sided
    alpha=0.0125), pass `alpha=0.025` and `n_resamples=10_000`.
    """
    import numpy as np

    if n_calendar_days < block_days:
        raise ValueError(f"n_calendar_days ({n_calendar_days}) < block_days ({block_days})")
    if delta < 0.0:
        raise ValueError(f"delta must be >= 0, got {delta}")

    full_idx = np.arange(n_calendar_days, dtype=np.int64)
    obs_val = float(stat_fn(full_idx))

    # Gate 1: Original sample eligibility MUST pass before any resampling inference
    if not np.isfinite(obs_val):
        return _inestimable_result(
            obs_val=obs_val,
            alpha=alpha,
            tost_alpha=tost_alpha,
            delta=delta,
            n_valid=0,
            n_resamples=n_resamples,
            status="obs_inestimable",
        )

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n_calendar_days / block_days))
    max_start = n_calendar_days - block_days + 1

    samples = np.empty(n_resamples, dtype=np.float64)
    for k in range(n_resamples):
        starts = rng.integers(0, max_start, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_days) for s in starts])[:n_calendar_days]
        samples[k] = float(stat_fn(idx))

    valid_samples = samples[np.isfinite(samples)]
    n_valid = int(len(valid_samples))
    valid_frac = float(n_valid / n_resamples) if n_resamples > 0 else 0.0

    # Gate 2: Quality warning line for minimum valid resample fraction
    if n_valid == 0 or valid_frac < min_valid_resample_frac:
        return _inestimable_result(
            obs_val=obs_val,
            alpha=alpha,
            tost_alpha=tost_alpha,
            delta=delta,
            n_valid=n_valid,
            n_resamples=n_resamples,
            status="ci_inestimable_low_valid",
        )

    ci_lo = float(np.quantile(valid_samples, alpha / 2.0))
    ci_hi = float(np.quantile(valid_samples, 1.0 - alpha / 2.0))
    tost_lo = float(np.quantile(valid_samples, tost_alpha))
    tost_hi = float(np.quantile(valid_samples, 1.0 - tost_alpha))

    sig_two = (ci_lo > 0.0) or (ci_hi < 0.0)
    imp_zero = ci_lo > 0.0
    imp_delta = (delta > 0.0) and (ci_lo > delta)
    deg_zero = ci_hi < 0.0
    below_delta = (delta > 0.0) and (ci_hi < delta)
    equiv_delta = (delta > 0.0) and (tost_lo > -delta) and (tost_hi < delta)

    # Gate 3: Worst-case missing-tail sensitivity check (catches selective missingness even at >95%)
    n_miss = n_resamples - n_valid
    tail_risk = False
    if n_miss > 0:
        valid_sorted = np.sort(valid_samples)
        ci_lo_min = _quantile_with_missing_at_neg_inf(valid_sorted, n_miss, alpha / 2.0)
        ci_lo_max = _quantile_with_missing_at_pos_inf(valid_sorted, n_miss, alpha / 2.0)
        ci_hi_min = _quantile_with_missing_at_neg_inf(valid_sorted, n_miss, 1.0 - alpha / 2.0)
        ci_hi_max = _quantile_with_missing_at_pos_inf(valid_sorted, n_miss, 1.0 - alpha / 2.0)
        tost_lo_min = _quantile_with_missing_at_neg_inf(valid_sorted, n_miss, tost_alpha)
        tost_lo_max = _quantile_with_missing_at_pos_inf(valid_sorted, n_miss, tost_alpha)
        tost_hi_min = _quantile_with_missing_at_neg_inf(valid_sorted, n_miss, 1.0 - tost_alpha)
        tost_hi_max = _quantile_with_missing_at_pos_inf(valid_sorted, n_miss, 1.0 - tost_alpha)

        if (ci_lo_min > 0.0) != (ci_lo_max > 0.0):
            tail_risk = True
        if (ci_hi_min < 0.0) != (ci_hi_max < 0.0):
            tail_risk = True
        if delta > 0.0:
            if (ci_lo_min > delta) != (ci_lo_max > delta):
                tail_risk = True
            if (ci_hi_min < delta) != (ci_hi_max < delta):
                tail_risk = True
            equiv_worst = (tost_lo_min > -delta) and (tost_hi_max < delta)
            equiv_best = (tost_lo_max > -delta) and (tost_hi_min < delta)
            if equiv_worst != equiv_best:
                tail_risk = True

    if tail_risk:
        return _inestimable_result(
            obs_val=obs_val,
            alpha=alpha,
            tost_alpha=tost_alpha,
            delta=delta,
            n_valid=n_valid,
            n_resamples=n_resamples,
            status="ci_inestimable_tail_risk",
            ci_lo=ci_lo,
            ci_hi=ci_hi,
            tost_lo=tost_lo,
            tost_hi=tost_hi,
            tail_sensitive=True,
        )

    return BootstrapDiffResult(
        diff_a_minus_b=obs_val,
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        tost_lo=tost_lo,
        tost_hi=tost_hi,
        alpha=alpha,
        tost_alpha=tost_alpha,
        delta=delta,
        p_value=min(
            1.0,
            2
            * (
                1
                + min(int((valid_samples <= 0).sum()), int((valid_samples >= 0).sum()))
                + n_resamples
                - n_valid
            )
            / (n_resamples + 1),
        ),
        significant_two_sided=bool(sig_two),
        improved_above_zero=bool(imp_zero),
        improved_above_delta=bool(imp_delta),
        degraded_below_zero=bool(deg_zero),
        below_delta_upper=bool(below_delta),
        equivalent_within_delta=bool(equiv_delta),
        n_valid_resamples=n_valid,
        valid_resample_frac=valid_frac,
        tail_sensitive_to_missing=False,
        status="ok",
    )


def evaluate_fixed_sequence_leads(
    results_by_lead: dict[int, BootstrapDiffResult],
) -> dict[str, Any]:
    """Fixed-sequence confirmatory evaluation from Day 1 upward; stops at first failed or inestimable lead.

    If Day 1 passes, Day 2 fails, and Day 3 passes, `confirmatory_lead_days` is strictly `1`
    and Day 3 is marked `not_tested_after_stop`. When all tested leads pass, reports
    `passed_all_tested_leads=True` without extrapolating beyond the tested horizon.
    """
    leads = sorted(results_by_lead)
    if not leads or leads[0] != 1:
        raise ValueError(f"Fixed-sequence leads must start at Day 1; got {leads}")

    per_lead_status: dict[int, str] = {}
    confirmatory_lead_days = 0
    stopped = False
    stopped_at: int | None = None
    stopped_reason: str | None = None

    for lead in leads:
        res = results_by_lead[lead]
        if stopped:
            per_lead_status[lead] = "not_tested_after_stop"
            continue
        if res.status != "ok":
            per_lead_status[lead] = f"inestimable:{res.status}"
            stopped = True
            stopped_at = lead
            stopped_reason = res.status
        elif not res.improved_above_zero:
            per_lead_status[lead] = "failed"
            stopped = True
            stopped_at = lead
            stopped_reason = "not_improved_above_zero"
        else:
            per_lead_status[lead] = "passed"
            confirmatory_lead_days = lead

    return {
        "confirmatory_lead_days": confirmatory_lead_days,
        "max_tested_lead": leads[-1],
        "passed_all_tested_leads": (not stopped) and (confirmatory_lead_days == leads[-1]),
        "stopped_at_lead": stopped_at,
        "stopped_reason": stopped_reason,
        "per_lead_status": per_lead_status,
    }


def locate_sustained_below_threshold_latency(
    latencies: list[int] | tuple[int, ...],
    simultaneous_upper_bounds: list[float] | tuple[float, ...],
    delta: float,
    *,
    min_tail_levels: int = 1,
) -> dict[str, Any]:
    """Backward scan from largest tested latency to locate sustained below-threshold boundary.

    Finds the longest contiguous tail `[L*, L_max]` where EVERY simultaneous upper confidence bound
    is finite and strictly `< delta`. Handles non-monotonic curves cleanly (e.g., if latency 2
    rebounds above delta while latency 3 is `< delta`, reports latency 3 as
    `highest_tested_only_no_extrapolation` when `min_tail_levels=1`, or `insufficient_tail_levels`
    when `min_tail_levels=2`).
    """
    import math

    if len(latencies) != len(simultaneous_upper_bounds) or not latencies:
        raise ValueError("latencies and simultaneous_upper_bounds must have equal non-zero length")
    if delta <= 0.0:
        raise ValueError(f"delta must be > 0, got {delta}")

    pairs = sorted(zip(latencies, simultaneous_upper_bounds), key=lambda x: x[0])
    inestimable = [lat for lat, u in pairs if not math.isfinite(u)]

    tail_latencies: list[int] = []
    for lat, u in reversed(pairs):
        if math.isfinite(u) and u < delta:
            tail_latencies.append(lat)
        else:
            break
    tail_latencies.reverse()

    if not tail_latencies:
        status = "inestimable" if pairs[-1][0] in inestimable else "not_localized"
        return {
            "status": status,
            "boundary_latency": None,
            "tail_latencies": [],
            "inestimable_latencies": inestimable,
        }

    if len(tail_latencies) < min_tail_levels:
        return {
            "status": "insufficient_tail_levels",
            "boundary_latency": None,
            "tail_latencies": tail_latencies,
            "inestimable_latencies": inestimable,
        }

    status = "highest_tested_only_no_extrapolation" if len(tail_latencies) == 1 else "localized"
    return {
        "status": status,
        "boundary_latency": tail_latencies[0],
        "tail_latencies": tail_latencies,
        "inestimable_latencies": inestimable,
    }


def moving_block_bootstrap_diff(
    daily_metric_a,
    daily_metric_b,
    block_days: int = BOOTSTRAP_BLOCK_DAYS,
    n_resamples: int = BOOTSTRAP_N,
    alpha: float = CI_ALPHA,
    seed: int = SEED_DEFAULT,
    delta: float = 0.0,
) -> BootstrapDiffResult:
    """Calendar-axis Moving Block Bootstrap for daily-mean differences (preserves NaN calendar slots)."""
    import numpy as np

    a = np.asarray(daily_metric_a, dtype=np.float64)
    b = np.asarray(daily_metric_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"Expected matching 1D calendar arrays, got {a.shape} and {b.shape}")
    diff = a - b

    def _mean_diff(idx):
        sub = diff[idx]
        fin = sub[np.isfinite(sub)]
        return float(np.mean(fin)) if len(fin) > 0 else float("nan")

    return moving_block_bootstrap_calendar(
        n_calendar_days=len(diff),
        stat_fn=_mean_diff,
        block_days=block_days,
        n_resamples=n_resamples,
        alpha=alpha,
        seed=seed,
        delta=delta,
    )


def paired_wilcoxon_sites(site_metrics_a, site_metrics_b) -> tuple[float, float]:
    """Paired Wilcoxon signed-rank test across pixel-aggregated stations; returns (median_diff, p_value)."""
    import numpy as np
    from scipy.stats import wilcoxon

    a = np.asarray(site_metrics_a, dtype=np.float64)
    b = np.asarray(site_metrics_b, dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    diff = a[m] - b[m]
    if len(diff) < 3 or np.all(diff == 0.0):
        return float(np.median(diff)) if len(diff) else float("nan"), 1.0
    res = wilcoxon(diff)
    return float(np.median(diff)), float(res.pvalue)
