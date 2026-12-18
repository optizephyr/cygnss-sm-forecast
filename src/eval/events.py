"""Daily discrimination and independent alert tracks on the UTC valid-day calendar."""

import numpy as np
from scipy.stats import rankdata

from configs.constants import EVENT_MIN_POS_NEG_SAMPLES
from src.eval.metrics import binary_event_metrics, evaluate_event_warnings_with_opportunities


def daily_scores(pred, obs, obs_threshold, sign=-1, *, pred_threshold=None):
    threshold = obs_threshold if pred_threshold is None else pred_threshold
    score = sign * (pred - threshold)
    valid = np.isfinite(score) & np.isfinite(obs) & np.isfinite(obs_threshold)
    truth = sign * (obs - obs_threshold) > 0
    result = binary_event_metrics(score > 0, truth, valid, min_samples=EVENT_MIN_POS_NEG_SAMPLES)
    pos = truth[valid]
    n = int(pos.sum())
    result["roc_auc"] = (
        float((rankdata(score[valid])[pos].sum() - n * (n + 1) / 2) / (n * (len(pos) - n)))
        if not result["inestimable_reason"]
        else np.nan
    )
    return result


def evaluate_pixel_events(pred, releases, obs, q20, q80, *, pred_q20=None, pred_q80=None):
    """Release index is the first predicted UTC day, i.e. reference index + 1."""
    horizon = pred.shape[1]
    if horizon not in (7, 10):
        raise ValueError("Expected seven or ten consecutive forecast days")
    days = np.asarray(releases)[:, None] + np.arange(horizon)
    pred_q20 = q20 if pred_q20 is None else pred_q20
    pred_q80 = q80 if pred_q80 is None else pred_q80
    result = {}
    for name, sign, threshold, other in (("dry", -1, q20, q80), ("wet", 1, q80, q20)):
        valid = np.isfinite(obs) & np.isfinite(threshold)
        event = valid & (sign * (obs - threshold) > 0)
        opposite = np.isfinite(other) & (sign * (obs - other) < 0)
        pred_threshold, pred_other = (pred_q20, pred_q80) if sign < 0 else (pred_q80, pred_q20)
        pvalid = np.isfinite(pred) & np.isfinite(pred_threshold[days])
        pevent = pvalid & (sign * (pred - pred_threshold[days]) > 0)
        runs = {
            int(r): (pevent[i], pvalid[i], sign * (pred[i] - pred_other[days[i]]) < 0)
            for i, r in enumerate(releases)
        }
        daily = {
            i + 1: daily_scores(
                pred[:, i], obs[d], threshold[d], sign, pred_threshold=pred_threshold[d]
            )
            for i, d in enumerate(days.T)
        }
        warnings = {
            k: evaluate_event_warnings_with_opportunities(
                event, valid, releases, runs, horizon, k, obs_opposite_bool_1d=opposite
            )
            for k in range(1, horizon - 2)
        }
        result[name] = dict(daily=daily, warnings=warnings)
    return result


def grid_events(bundle, mask, eval_ref="era5"):
    import zarr

    from configs.constants import UNET_PAD_PX
    from configs.paths import stats_region_dir
    from src.data.daily import DOY, ISO, open_store

    region = bundle["attrs"]["region"]
    key = f"{eval_ref}_sm_{bundle['attrs']['depth']}"
    stats = zarr.open_consolidated(str(stats_region_dir(region) / "train.zarr"), mode="r")[key]
    releases = ISO.searchsorted(bundle["ref_date"]) + 1
    start, end = max(0, releases.min() - 4), releases.max() + len(bundle["lead"])
    raw = open_store(region, "target_daily")[key][start:end]
    low, high = (stats[k][:] for k in ("q20_doy", "q80_doy"))
    era = zarr.open_consolidated(str(stats_region_dir(region) / "train.zarr"), mode="r")[
        "era5_sm_" + bundle["attrs"]["depth"]
    ]
    pred_low, pred_high = (era[k][:] for k in ("q20_doy", "q80_doy"))
    doy = DOY[start:end]
    for r, c in np.argwhere(mask):
        i, j = r + UNET_PAD_PX, c + UNET_PAD_PX
        yield (
            int(r),
            int(c),
            evaluate_pixel_events(
                bundle["pred_phys"][:, :, r, c],
                releases - start,
                raw[:, i, j],
                low[doy, i, j],
                high[doy, i, j],
                pred_q20=pred_low[doy, i, j],
                pred_q80=pred_high[doy, i, j],
            ),
        )
