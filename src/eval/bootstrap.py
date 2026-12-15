"""Statistical significance tests: full-calendar Moving Block Bootstrap & paired Wilcoxon test.

Per v2.1 review revisions:
  - `moving_block_bootstrap_calendar` resamples contiguous date blocks on the COMPLETE calendar
    axis (never dropping NaN dates prior to blocking) and recomputes arbitrary nonlinear statistics
    (e.g., per-pixel temporal correlation, paired differences, 2x2 interaction differences) inside
    each resample.
  - Supports 14-day default block length (`BOOTSTRAP_BLOCK_DAYS`) and 28-day root-zone sensitivity
    block length (`BOOTSTRAP_BLOCK_DAYS_ROOT`).
  - `moving_block_bootstrap_diff` is retained ONLY for complete-grid daily mean metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from configs.constants import BOOTSTRAP_BLOCK_DAYS, BOOTSTRAP_N, CI_ALPHA, SEED_DEFAULT


@dataclass(frozen=True)
class BootstrapDiffResult:
    diff_a_minus_b: float
    ci_lo: float
    ci_hi: float
    significant_05: bool
    n_valid_resamples: int = BOOTSTRAP_N


def moving_block_bootstrap_calendar(
    n_calendar_days: int,
    stat_fn: Callable[[object], float],
    block_days: int = BOOTSTRAP_BLOCK_DAYS,
    n_resamples: int = BOOTSTRAP_N,
    alpha: float = CI_ALPHA,
    seed: int = SEED_DEFAULT,
    null_value: float = 0.0,
) -> BootstrapDiffResult:
    """Moving Block Bootstrap on a COMPLETE calendar axis recomputing a nonlinear statistic per draw.

    Args:
        n_calendar_days: Length of the complete contiguous calendar axis (including missing/masked days).
        stat_fn: Callable taking a 1D integer index array `idx` of length `n_calendar_days` and
            returning the scalar statistic (e.g., spatial median of paired pixel MAE differences,
            or 2x2 interaction `(E_C - E_D) - (E_A - E_B)`). Stratified masks must be applied inside
            `stat_fn` AFTER indexing by `idx`.
        block_days: Contiguous block length in calendar days (14 default; 28 for root-zone check).
        n_resamples: Number of bootstrap draws.
        alpha: Two-sided significance level (0.05 -> 95% CI).
        seed: Random seed.
        null_value: Reference threshold for significance check (default 0.0, or practical delta).
    """
    import numpy as np

    if n_calendar_days < block_days:
        raise ValueError(
            f"n_calendar_days ({n_calendar_days}) < block_days ({block_days})"
        )

    full_idx = np.arange(n_calendar_days, dtype=np.int64)
    obs_val = float(stat_fn(full_idx))

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n_calendar_days / block_days))
    max_start = n_calendar_days - block_days + 1

    samples = np.empty(n_resamples, dtype=np.float64)
    for k in range(n_resamples):
        starts = rng.integers(0, max_start, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_days) for s in starts])[:n_calendar_days]
        samples[k] = float(stat_fn(idx))

    valid_samples = samples[np.isfinite(samples)]
    if len(valid_samples) == 0:
        return BootstrapDiffResult(
            diff_a_minus_b=obs_val,
            ci_lo=float("nan"),
            ci_hi=float("nan"),
            significant_05=False,
            n_valid_resamples=0,
        )

    ci_lo = float(np.quantile(valid_samples, alpha / 2.0))
    ci_hi = float(np.quantile(valid_samples, 1.0 - alpha / 2.0))
    sig = (ci_lo > null_value) or (ci_hi < null_value)
    return BootstrapDiffResult(
        diff_a_minus_b=obs_val,
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        significant_05=bool(sig),
        n_valid_resamples=int(len(valid_samples)),
    )


def moving_block_bootstrap_diff(
    daily_metric_a,
    daily_metric_b,
    block_days: int = BOOTSTRAP_BLOCK_DAYS,
    n_resamples: int = BOOTSTRAP_N,
    alpha: float = CI_ALPHA,
    seed: int = SEED_DEFAULT,
) -> BootstrapDiffResult:
    """Calendar-axis Moving Block Bootstrap for daily-mean differences (preserves NaN calendar slots).

    NOTE: Only appropriate when the target metric is a simple mean of daily scalars. For temporal
    correlations (ACC / r_delta), KGE, CSI, or spatial-median paired pixel differences, use
    `moving_block_bootstrap_calendar` instead.
    """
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
