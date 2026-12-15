"""Statistical significance tests: 14-day Moving Block Bootstrap & paired Wilcoxon test."""

from __future__ import annotations

from dataclasses import dataclass

from configs.constants import BOOTSTRAP_BLOCK_DAYS, BOOTSTRAP_N, CI_ALPHA, SEED_DEFAULT


@dataclass(frozen=True)
class BootstrapDiffResult:
    diff_a_minus_b: float
    ci_lo: float
    ci_hi: float
    significant_05: bool


def moving_block_bootstrap_diff(
    daily_metric_a,
    daily_metric_b,
    block_days: int = BOOTSTRAP_BLOCK_DAYS,
    n_resamples: int = BOOTSTRAP_N,
    alpha: float = CI_ALPHA,
    seed: int = SEED_DEFAULT,
) -> BootstrapDiffResult:
    """Compute Moving Block Bootstrap 95% CI for mean(metric_a - metric_b) along ref_date axis."""
    import numpy as np

    a = np.asarray(daily_metric_a, dtype=np.float64)
    b = np.asarray(daily_metric_b, dtype=np.float64)
    diff = a - b
    valid = np.isfinite(diff)
    diff = diff[valid]
    n = len(diff)
    if n < block_days:
        raise ValueError(f"Insufficient valid dates ({n}) for block_days={block_days}")

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_days))
    max_start = n - block_days + 1

    samples = np.empty(n_resamples, dtype=np.float64)
    for k in range(n_resamples):
        starts = rng.integers(0, max_start, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_days) for s in starts])[:n]
        samples[k] = np.mean(diff[idx])

    obs_diff = float(np.mean(diff))
    ci_lo = float(np.quantile(samples, alpha / 2.0))
    ci_hi = float(np.quantile(samples, 1.0 - alpha / 2.0))
    sig = (ci_lo > 0.0) or (ci_hi < 0.0)
    return BootstrapDiffResult(
        diff_a_minus_b=obs_diff,
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        significant_05=bool(sig),
    )


def paired_wilcoxon_sites(site_metrics_a, site_metrics_b) -> tuple[float, float]:
    """Paired Wilcoxon signed-rank test across ground stations; returns (median_diff, p_value)."""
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
