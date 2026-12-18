"""Probe and ingest native daily satellites on a common UTC calendar."""

import argparse
import re
from collections import defaultdict
from contextlib import nullcontext
from datetime import datetime
from functools import lru_cache
from multiprocessing import get_context

import h5py
import numpy as np
import zarr
from pyproj import Transformer

from configs.constants import GRID_CELL_M, GRID_X0_M, GRID_Y0_M, REGIONS, ZARR_TIME_CHUNK
from configs.paths import RAW_SOURCE_DIRS, processed_region_dir
from src.data.daily import ISO
from src.data.regrid import apply_conservative_normed, build_conservative_weights
from src.data.stats_fit import convert_amsr2_sm_to_volumetric
from src.utils.io_zarr import default_compressor, write_zarr_array

PRODUCTS = {
    "cyg": ("cygnss_v32", "*.nc", r"\.s(\d{8})-"),
    "smap": ("smap_l3_v9", "*.h5", r"_P_(\d{8})_"),
    "amsr2": ("amsr2_lprm", "*.nc4", r"_V001_(\d{8})"),
}
LON = np.linspace(-180, 180, 1441)
LAT = np.linspace(90, -90, 721)


def inventory(product):
    folder, pattern, regex = PRODUCTS[product]
    files = defaultdict(lambda: defaultdict(list))
    skipped = []
    for p in sorted(RAW_SOURCE_DIRS[folder].glob(pattern)):
        date = datetime.strptime(re.search(regex, p.name)[1], "%Y%m%d").date().isoformat()
        if not ISO[0] <= date <= ISO[-1]:
            skipped.append(p.name)
            continue
        orbit = re.search("_([AD])_SOIL", p.name)[1] if product == "amsr2" else "daily"
        files[date][orbit].append(p)
    if not files:
        raise FileNotFoundError(folder)
    return files, skipped


def mean_valid(values):
    if len(values) == 1:
        return values[0]
    a = np.stack(values)
    n = np.isfinite(a).sum(0)
    return np.divide(
        np.nansum(a, 0, dtype=float), n, out=np.full(n.shape, np.nan, "f4"), where=n > 0
    )


def decoded(ds):
    a = ds[:].astype("f4")

    def attr(key, default):
        return float(np.asarray(ds.attrs.get(key, default)).item())

    a[a == attr("_FillValue", np.nan)] = np.nan
    return a * attr("scale_factor", 1) + attr("add_offset", 0)


def read_native(product, path):
    with h5py.File(path) as f:
        if product == "cyg":
            x, _ = Transformer.from_crs(4326, 6933, always_xy=True).transform(
                f["longitude"][0, :], np.zeros(802)
            )
            _, y = Transformer.from_crs(4326, 6933, always_xy=True).transform(
                np.zeros(252), f["latitude"][:, 0]
            )
            if not (
                np.allclose(
                    (x - GRID_X0_M) / GRID_CELL_M, np.arange(120, 922) + 0.5, rtol=0, atol=0.001
                )
                and np.allclose(
                    (GRID_Y0_M - y) / GRID_CELL_M, np.arange(328, 76, -1) + 0.5, rtol=0, atol=0.001
                )
            ):
                raise ValueError(f"Unexpected CYGNSS grid {path}")
            a = decoded(f["SM_daily"])[0, ::-1]
            if a.shape != (252, 802) or f["SIGMA_daily"].shape != (1, 252, 802):
                raise ValueError(path)
            return {"cyg_sm": np.where((a >= 0) & (a <= 0.7), a, np.nan)}
        if product == "smap":
            passes = []
            for orbit, suffix in [("AM", ""), ("PM", "_pm")]:
                g = f["Soil_Moisture_Retrieval_Data_" + orbit]
                sm = decoded(g["soil_moisture" + suffix])
                flag = g["retrieval_qual_flag" + suffix][:]
                if sm.shape != (406, 964) or flag.shape != sm.shape:
                    raise ValueError(path)
                passes.append(np.where(np.isin(flag, [0, 8]) & (sm >= 0) & (sm <= 0.7), sm, np.nan))
            return {"smap_sm": mean_valid(passes)}
        if not (
            np.allclose(f["Latitude"][:], LAT[:-1] - 0.125)
            and np.allclose(f["Longitude"][:], LON[:-1] + 0.125)
        ):
            raise ValueError(path)
        ds = f["soil_moisture_x"]
        units = ds.attrs.get("units")
        sm, _ = convert_amsr2_sm_to_volumetric(
            decoded(ds).T, units.decode() if isinstance(units, bytes) else units
        )
        vod = decoded(f["opt_depth_x"]).T
        return amsr_x_fields(sm, vod, f["mask"][:].T)


def amsr_x_fields(sm, vod, mask):
    """NASA README_LPRM §3.4. Only C-band bits 2,3,5,6 are irrelevant.
    X high optical depth (bit 4) is retained for vegetation climatology only.
    Reject unknown flags, negative X depth, no data, ice and unprocessed cells.
    """
    other_bands = 4 | 8 | 32 | 64
    flags = mask.astype(np.int64) & ~other_bands
    return {
        "amsr2_sm": np.where(flags == 0, sm, np.nan),
        "amsr2_vod": np.where(((flags & ~16) == 0) & np.isfinite(vod) & (vod >= 0), vod, np.nan),
    }


@lru_cache
def weights(region):
    matrix = build_conservative_weights(LON, LAT, region, "amsr2")
    used = np.unique(matrix.indices)
    return matrix[:, used], used


def project(name, a, region):
    if name.startswith("amsr2"):
        matrix, used = weights(region)
        return apply_conservative_normed(a.flat[used][None, :], matrix, region)
    spec = REGIONS[region]
    r, b = spec.canvas_rows
    c, e = spec.canvas_cols
    if name == "smap_sm":
        return a[r:b, c:e]
    out = np.full(spec.canvas_shape, np.nan, "f4")
    lo, hi = max(r, 77), min(b, 329)
    out[lo - r : hi - r] = a[lo - 77 : hi - 77, c - 120 : e - 120]
    return out


def probe(product, path):
    fields = read_native(product, path)
    with h5py.File(path) as f:
        result = {
            "file": str(path),
            "keys": list(f),
            "shape": list(next(iter(fields.values())).shape),
        }
        if product == "cyg":
            result.update(
                global_rows=[328, 77],
                global_cols=[120, 921],
                qc_fields=[k for k in f if "flag" in k.lower()],
            )
        if product == "amsr2":
            result.update(
                units=str(f["soil_moisture_x"].attrs["units"]),
                mask_values=np.unique(f["mask"][:]).tolist(),
            )
        if product == "smap":
            result["flags"] = {
                o: np.unique(
                    f["Soil_Moisture_Retrieval_Data_" + o]["retrieval_qual_flag" + s][:]
                ).tolist()
                for o, s in [("AM", ""), ("PM", "_pm")]
            }
    result["finite_pixels"] = {
        k: {r: int(np.isfinite(project(k, a, r)).sum()) for r in REGIONS} for k, a in fields.items()
    }
    return result


def _day(job):
    product, regions, orbits = job
    daily = []
    for paths in orbits:
        passes = [read_native(product, p) for p in paths]
        daily.append({k: mean_valid([a[k] for a in passes]) for k in passes[0]})
    output = {}
    if daily:
        for k in daily[0]:
            native = mean_valid([a[k] for a in daily])
            for r in regions:
                output[r, k] = project(k, native, r)
    return output


def ingest(product, regions, workers=1):
    files, skipped = inventory(product)
    first = next(iter(next(iter(files.values())).values()))[0]
    report = probe(product, first)
    print(report, flush=True)
    groups = {}
    for region in regions:
        dest = processed_region_dir(region) / f"{product}_daily.zarr"
        if dest.exists():
            raise FileExistsError(dest)
        g = zarr.open_group(str(dest) + ".partial", mode="a")
        groups[region] = g
        if len(g) and g.attrs.get("qc_version") != 2:
            raise ValueError("Incompatible partial satellite store")
        write_zarr_array(g, "date", ISO)
        g.attrs.update(
            probe=report,
            qc_version=2,
            skipped=skipped,
            missing=sorted(set(ISO.tolist()) - files.keys()),
            duplicates={
                d + o: [p.name for p in ps]
                for d, v in files.items()
                for o, ps in v.items()
                if len(ps) > 1
            },
        )
        shape = REGIONS[region].canvas_shape
        for k in report["finite_pixels"]:
            g.require_dataset(
                k,
                shape=(len(ISO), *shape),
                chunks=(ZARR_TIME_CHUNK, *shape),
                compressor=default_compressor(),
                dtype="f4",
                fill_value=np.nan,
            ).attrs["units"] = "1" if k.endswith("vod") else "m^3/m^3"
    start = min(g.attrs.get("next_day", 0) for g in groups.values())
    with get_context("spawn").Pool(workers) if workers > 1 else nullcontext() as pool:
        for i in range(start, len(ISO), ZARR_TIME_CHUNK):
            dates = ISO[i : i + ZARR_TIME_CHUNK]
            jobs = [(product, tuple(groups), list(files[d].values())) for d in dates]
            rows = pool.map(_day, jobs) if pool else list(map(_day, jobs))
            for r, g in groups.items():
                empty = np.full(REGIONS[r].canvas_shape, np.nan, "f4")
                for k in report["finite_pixels"]:
                    g[k][i : i + len(rows)] = np.stack([row.get((r, k), empty) for row in rows])
                g.attrs["next_day"] = i + len(rows)
    for r, g in groups.items():
        zarr.consolidate_metadata(g.store)
        dest = processed_region_dir(r) / f"{product}_daily.zarr"
        dest.with_suffix(".zarr.partial").rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", choices=REGIONS)
    parser.add_argument("--product", choices=PRODUCTS)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    for product in [args.product] if args.product else PRODUCTS:
        ingest(product, [args.region] if args.region else REGIONS, args.workers)
