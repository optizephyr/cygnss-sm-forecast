"""Adapted and frozen operational experiments with a fixed calendar and age per curve."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from configs.constants import (
    BOOTSTRAP_BLOCK_DAYS,
    BOOTSTRAP_BLOCK_DAYS_ROOT,
    PRACTICAL_MAE_DELTA_M3M3,
    SEED_DEFAULT,
    SLICE_KEYS,
)
from configs.paths import INSITU_DIR
from src.eval.bootstrap import locate_sustained_below_threshold_latency
from src.eval.reports import paired_bootstrap
from src.eval.run_eval import evaluation_mask, load_obs_aligned, load_preds_zarr
from src.train.trainer import predict_checkpoint, resolved_dataset_options

MODES = ("fixed_old_12z_12_132h", "rolling_daily_12z_12_36h")
TRACKS = ("adapted_retrain_primary", "frozen_zero_latency_stress")


@dataclass(frozen=True)
class Scenario:
    age: int
    mode: str
    track: str
    cyg: int
    smap: int

    def latency(self, group, training=False):
        if training and self.track == TRACKS[1]:
            return (0, 0)
        return (self.cyg if "cyg" in group else 0, self.smap if "smap" in group else 0)


def scenarios(ages=(7, 14), modes=MODES, tracks=TRACKS, smap_lats=range(3)):
    for age in ages:
        for mode in modes:
            for track in tracks:
                for smap in smap_lats:
                    for cyg in range(8):
                        yield Scenario(age, mode, track, cyg, smap)


def frozen_predict(summary, scenario, split, swap_rain=False, device=None):
    """Use only a checkpoint fitted for the prescribed training latency, including y0."""
    import zarr

    group = summary["group"]
    opts = resolved_dataset_options(summary, split)
    lat = opts["latencies"] or {}
    src = Path(summary["run_dir"])
    if (
        (lat.get("cyg", 0), lat.get("smap", 0)) != scenario.latency(group, True)
        or opts["max_age_days"] != scenario.age
        or opts["hist_met_mode"] not in (scenario.mode, scenario.mode.split("_")[0])
    ):
        raise ValueError("Incompatible frozen checkpoint")
    cyg, smap = scenario.latency(group)
    out = src / f"preds_{split}_{scenario.track}_{cyg}_{smap}_swap{int(swap_rain)}.zarr"
    if (
        out.exists()
        and zarr.open_group(str(out), mode="r").attrs.get("cfg_sha256") == summary["cfg_sha256"]
    ):
        return out
    return predict_checkpoint(
        summary,
        split,
        out,
        device,
        overrides=dict(latencies={"cyg": cyg, "smap": smap}, swap_rain=swap_rain),
        attrs=dict(
            latency_cyg=cyg,
            latency_smap=smap,
            variant=scenario.track,
            swap_rain=swap_rain,
            source_latency=list(scenario.latency(group, True)),
        ),
    )


def rain_swap_errors(rt1, swap1, rt3, swap3, obs, mask=True):
    """Return per-pixel errors on the four-way joint set. Time is axis zero."""
    arrays = (rt1, swap1, rt3, swap3)
    valid = np.isfinite(obs) & mask
    for a in arrays:
        valid &= np.isfinite(a)
    count = valid.sum(0)

    def error(a):
        return np.where(
            count > 0, np.where(valid, abs(a - obs), 0).sum(0) / np.maximum(count, 1), np.nan
        )

    a, b, c, d = map(error, arrays)
    return dict(
        n=count,
        rt1_orig=a,
        rt1_swap=b,
        rt3_orig=c,
        rt3_swap=d,
        rt1_change=a - b,
        rt3_change=c - d,
        paired_diff=(a - b) - (c - d),
        both_improved=(a > b) & (c > d),
    )


def rain_strata(ds):
    """Keep quartile membership fixed under the offline precipitation replacement."""
    return np.stack([ds.rain_diagnostics(ref)["nwp_rain_err_q"][8:-8, 8:-8] for ref in ds.refs])


def station_observations(region, depth, dates, leads):
    path = INSITU_DIR / region / "pixel_sites_phys_daily.parquet"
    if not path.exists():
        return
    data = pd.read_parquet(path)
    for cls, frame in data.groupby("root_depth_class"):
        wide = frame.pivot(index="date", columns=["roi_r", "roi_c"], values="raw_sm_" + depth)
        if wide.empty:
            continue
        r, c = zip(*wide.columns)
        values = np.stack(
            [
                wide.reindex(pd.to_datetime(dates) + pd.Timedelta(days=int(ld))).to_numpy()
                for ld in leads
            ],
            1,
        )
        yield cls, np.array(r), np.array(c), values


def evaluate_scenario(paths, quartiles, out, n_resamples, *, family_size=8):
    """Compute one point of each lead curve. Bonferroni family = 8 delays per fixed lead/depth."""
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    bundles = [load_preds_zarr(p) for p in paths]
    first = bundles[0]
    dates, leads = first["ref_date"], first["lead"]
    attrs = first["attrs"]
    region, depth = attrs["region"], attrs["depth"]
    if any(
        not np.array_equal(b["ref_date"], dates) or not np.array_equal(b["lead"], leads)
        for b in bundles
    ):
        raise ValueError("Unaligned operational forecasts")
    obs = load_obs_aligned(region, dates, leads, depth)[0]
    preds = [b["pred_phys"] for b in bundles]
    mask = evaluation_mask(attrs)
    r, c = np.nonzero(mask)
    stations = list(station_observations(region, depth, dates, leads))
    bounds = []
    for i, ld in enumerate(leads):
        y = obs[:, i, r, c]
        diff = abs(preds[0][:, i, r, c] - y) - abs(preds[2][:, i, r, c] - y)
        eligible = np.isfinite(y)
        joint = eligible & np.isfinite(diff)
        total = int(eligible.sum())

        def failure_rate(pred):
            return (
                float((eligible & ~np.isfinite(pred[:, i, r, c])).sum() / total)
                if total
                else np.nan
            )

        boot = paired_bootstrap(
            diff,
            dates,
            BOOTSTRAP_BLOCK_DAYS_ROOT if depth == "root" else BOOTSTRAP_BLOCK_DAYS,
            n_resamples,
            2 * 0.05 / family_size,
            SEED_DEFAULT,
            PRACTICAL_MAE_DELTA_M3M3,
        )
        bounds.append(
            dict(
                lead=int(ld),
                gain=boot.diff_a_minus_b,
                n_eligible=total,
                n_joint=int(joint.sum()),
                fail_rate_rt1=failure_rate(preds[0]),
                fail_rate_rt3=failure_rate(preds[2]),
                full_eligible_estimable=bool(total and joint.sum() == total),
                status=boot.status,
                upper=boot.ci_hi if boot.status == "ok" else np.nan,
            )
        )
        frames = []
        for cls, rr, cc, truth in [("era5", r, c, obs[:, :, r, c]), *stations]:
            values = [p[:, i, rr, cc] for p in preds]
            for code, label in enumerate(("all", *SLICE_KEYS["nwp_rain_err_q"])):
                errors = rain_swap_errors(
                    *values,
                    truth[:, i],
                    mask=True if not code else quartiles[:, rr, cc] == code - 1,
                )
                frame = pd.DataFrame(
                    dict(errors, roi_r=rr, roi_c=cc, eval_ref=cls, nwp_rain_err_q=label)
                )
                frame["gain"] = frame.rt1_orig - frame.rt3_orig
                if cls != "era5":
                    matching = (
                        frames[code]
                        .set_index(["roi_r", "roi_c"])
                        .paired_diff.reindex(pd.MultiIndex.from_arrays([rr, cc]))
                    )
                    frame["direction_consistent"] = np.where(
                        np.isfinite(matching) & np.isfinite(frame.paired_diff),
                        np.sign(matching.to_numpy()) == np.sign(frame.paired_diff),
                        np.nan,
                    )
                frames.append(frame)
        pd.concat(frames).to_parquet(out / f"rain_lead{ld}.parquet", index=False)
    return bounds


def latency_boundaries(points):
    table = pd.DataFrame(points)
    for lead, group in table.groupby("lead"):
        if sorted(group.cyg) != list(range(8)):
            raise ValueError("Incomplete latency curve")
        yield dict(
            lead=int(lead),
            all_points_full_eligible=bool(
                "full_eligible_estimable" in group
                and group.full_eligible_estimable.isin([True]).all()
            ),
            **locate_sustained_below_threshold_latency(
                group.cyg.tolist(), group.upper.tolist(), PRACTICAL_MAE_DELTA_M3M3
            ),
        )
