"""Statistical significance tests: full-calendar Moving Block Bootstrap & paired Wilcoxon test.

Per v2.2 review revisions:
  - `moving_block_bootstrap_calendar` resamples contiguous date blocks on the COMPLETE calendar
    axis (never dropping NaN dates prior to blocking) and recomputes arbitrary nonlinear statistics
    inside each resample.
  - Explicitly separates two-sided difference, directional improvement (`ci_lo > 0` / `ci_lo > delta`),
    directional degradation (`ci_hi < 0`), below-threshold upper bound (`ci_hi < delta`, which may
    include degradation), and symmetric TOST equivalence (`tost_lo > -delta and tost_hi < delta` on
    the exact `(1 - 2 * tost_alpha)` two-sided interval).
  - Supports confirmatory 4-sequence one-sided alpha = 0.0125 (`alpha=0.025` equal-tailed two-sided
    CI -> 98.75% one-sided lower bound) and `BOOTSTRAP_N_FINAL = 10_000`.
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
    n_valid_resamples: int = BOOTSTRAP_N

    @property
    def significant_05(self) -> bool:
        """Backwards-compatible alias for two-sided difference flag (check directional fields for gain)."""
        return self.significant_two_sided


def moving_block_bootstrap_calendar(
    n_calendar_days: int,
    stat_fn: Callable[[object], float],
    block_days: int = BOOTSTRAP_BLOCK_DAYS,
    n_resamples: int = BOOTSTRAP_N,
    alpha: float = CI_ALPHA,
    seed: int = SEED_DEFAULT,
    delta: float = 0.0,
    tost_alpha: float = 0.05,
) -> BootstrapDiffResult:
    """Moving Block Bootstrap on a COMPLETE calendar axis recomputing a nonlinear statistic per draw.

    Convention: positive `stat_fn` values represent IMPROVEMENT (e.g., `MAE_SMAP - MAE_Dual > 0`).
    For the 4 confirmatory sequences (overall one-sided FWER=0.05 -> per-sequence one-sided
    alpha=0.0125), pass `alpha=0.025` so `ci_lo` is the exact one-sided 98.75% lower bound.
    """
    import numpy as np

    if n_calendar_days < block_days:
        raise ValueError(f"n_calendar_days ({n_calendar_days}) < block_days ({block_days})")
    if delta < 0.0:
        raise ValueError(f"delta must be >= 0, got {delta}")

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
        nan = float("nan")
        return BootstrapDiffResult(
            diff_a_minus_b=obs_val,
            ci_lo=nan,
            ci_hi=nan,
            tost_lo=nan,
            tost_hi=nan,
            alpha=alpha,
            tost_alpha=tost_alpha,
            delta=delta,
            significant_two_sided=False,
            improved_above_zero=False,
            improved_above_delta=False,
            degraded_below_zero=False,
            below_delta_upper=False,
            equivalent_within_delta=False,
            n_valid_resamples=0,
        )

    ci_lo = float(np.quantile(valid_samples, alpha / 2.0))
    ci_hi = float(np.quantile(valid_samples, 1.0 - alpha / 2.0))
    # Level-`tost_alpha` TOST corresponds to the equal-tailed (1 - 2*tost_alpha) CI
    tost_lo = float(np.quantile(valid_samples, tost_alpha))
    tost_hi = float(np.quantile(valid_samples, 1.0 - tost_alpha))

    sig_two = (ci_lo > 0.0) or (ci_hi < 0.0)
    imp_zero = ci_lo > 0.0
    imp_delta = ci_lo > delta
    deg_zero = ci_hi < 0.0
    below_delta = (delta > 0.0) and (ci_hi < delta)
    equiv_delta = (delta > 0.0) and (tost_lo > -delta) and (tost_hi < delta)

    return BootstrapDiffResult(
        diff_a_minus_b=obs_val,
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        tost_lo=tost_lo,
        tost_hi=tost_hi,
        alpha=alpha,
        tost_alpha=tost_alpha,
        delta=delta,
        significant_two_sided=bool(sig_two),
        improved_above_zero=bool(imp_zero),
        improved_above_delta=bool(imp_delta),
        degraded_below_zero=bool(deg_zero),
        below_delta_upper=bool(below_delta),
        equivalent_within_delta=bool(equiv_delta),
        n_valid_resamples=int(len(valid_samples)),
    )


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
