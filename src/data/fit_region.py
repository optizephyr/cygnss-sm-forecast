"""Persist training-only statistics, using forecast valid dates for each NWP lead."""

import argparse

import numpy as np
import zarr

from configs.constants import REGIONS, STATIC_PHYSICAL_RAW_VARS, STD_EPS, TRAIN_END, TRAIN_START
from configs.paths import stats_region_dir
from src.data.daily import DATES, TRAIN, log_rain, open_store
from src.data.stats_fit import fit_train_stats
from src.utils.io_zarr import write_zarr_array


def dynamic_fields(region):
    for store in (
        "target_daily",
        "cyg_daily",
        "amsr2_daily",
        "smap_daily",
        "met_era5_daily",
        "nwp_daily",
    ):
        group = open_store(region, store)
        for key, arr in group.arrays():
            if arr.ndim < 3 or key.endswith("_flag"):
                continue
            for lead in range(1, 11) if store == "nwp_daily" else [0]:
                name = key + (f"/lead_{lead}" if lead else "")
                if key.endswith("_tp"):
                    yield name.replace("_tp", "_log_tp"), arr, lead
                    yield name.replace("_tp", "_log_tp_3x3"), arr, lead
                yield name, arr, lead


def rain_error_edges(era, nwp, mask, refs):
    """Train-only cut points for five-day accumulated absolute error (mm)."""
    days = np.asarray(refs)
    truth = era[:TRAIN][:, mask].astype(float)
    fixed = np.zeros((len(days), mask.sum()))
    rolling = np.zeros_like(fixed)
    for lead in range(1, 6):
        forecasts = nwp[: TRAIN - lead, lead - 1][:, mask].astype(float)
        if lead == 1:
            first = forecasts
        valid = days - 5 + lead
        fixed += abs(forecasts[days - 5] - truth[valid])
        rolling += abs(first[valid - 1] - truth[valid])
    return {
        mode: np.nanquantile(values, [0.25, 0.5, 0.75])
        for mode, values in (("fixed", fixed), ("rolling", rolling))
    }


def fit_region(region):
    static = open_store(region, "static")
    if static.attrs["fit_end_date"] != TRAIN_END:
        raise ValueError("Static training period mismatch")
    mask = static["valid_land_mask"][:].astype(bool)
    land = static["canvas_land_mask"][:].astype(bool)
    dest = stats_region_dir(region) / "train.zarr"
    if dest.exists():
        raise FileExistsError(dest)
    root = zarr.open_group(str(dest) + ".partial", mode="a")
    if len(root) and root.attrs.get("rain_neighbors") != "canvas_land_mask":
        raise ValueError("Incompatible partial statistics")
    root.attrs.update(
        rain_neighbors="canvas_land_mask",
        fit_start_date=TRAIN_START,
        fit_end_date=TRAIN_END,
        region=region,
    )
    for k in STATIC_PHYSICAL_RAW_VARS:
        a = static[k][:][mask].astype(float)
        if not np.isfinite(a).any():
            raise ValueError(k)
        root.require_group(k).attrs.update(
            mean=float(np.nanmean(a)), std=max(float(np.nanstd(a)), STD_EPS)
        )
    for name, arr, lead in dynamic_fields(region):
        group = root.require_group(name)
        if group.attrs.get("fit_end_date") == TRAIN_END:
            continue
        print(region, name, flush=True)
        a = arr[: TRAIN - lead, lead - 1] if lead else arr[:TRAIN]
        if "log_tp" in name:
            a = log_rain(a, "3x3" in name, land=land)
        stats = fit_train_stats(a, DATES[lead:TRAIN])
        for k, v in vars(stats).items():
            if isinstance(v, np.ndarray):
                write_zarr_array(group, k, v)
        if "_sm_" in name and name.startswith(("era5_", "smapl4_")):
            raw = a[:, mask].astype(float)
            thresholds = [np.nanmedian(abs(raw[d:] - raw[:-d])) for d in range(1, 11)]
            write_zarr_array(
                group,
                "sig_thresh_m3m3",
                thresholds,
                dtype="f4",
                attrs={"leads": list(range(1, 11)), "units": "m^3/m^3", "scope": "B"},
            )
        group.attrs.update(fit_start_date=TRAIN_START, fit_end_date=TRAIN_END, lead=lead)
    if "nwp_tp" in root:
        from configs.constants import SMAP_OUTAGE_RANGES
        from src.utils.time_utils import build_valid_ref_dates

        dates = build_valid_ref_dates("train", 10, exclude_outage_ranges=SMAP_OUTAGE_RANGES)
        edges = rain_error_edges(
            open_store(region, "met_era5_daily")["met_tp"],
            open_store(region, "nwp_daily")["nwp_tp"],
            mask,
            [(d - DATES[0]).days for d in dates],
        )
        for mode, values in edges.items():
            write_zarr_array(
                root,
                "rain_error_edges_" + mode,
                values,
                dtype="f4",
                attrs={"units": "mm", "scope": "B"},
            )
    zarr.consolidate_metadata(root.store)
    dest.with_suffix(".zarr.partial").rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--region", choices=REGIONS)
    args = p.parse_args()
    for r in [args.region] if args.region else REGIONS:
        fit_region(r)
