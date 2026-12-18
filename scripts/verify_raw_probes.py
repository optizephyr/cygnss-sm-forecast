"""Local single-file verification probes for GEE GeoTIFFs and native NASA SPL4SMGP v008 HDF5.

Usage:
    # 1. Inspect an exported GEE GeoTIFF (nodata, ocean NaN vs 0, CRS, GeoTransform, band dates)
    .venv/bin/python scripts/verify_raw_probes.py geotiff --path data/raw/gee_exports/cygnss_36km_r1_us/static_r1_us.tif --region r1_us

    # 2. Inspect a native NASA SPL4SMGP v008 HDF5 file (verify 1624x3856, 9008.055m spacing, exact 4x4 nesting)
    .venv/bin/python scripts/verify_raw_probes.py smapl4-h5 --path data/raw/smap_l4_v8/SMAP_L4_SM_gph_*.h5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from configs.constants import GRID_CELL_M, GRID_NCOLS, GRID_NROWS, GRID_X0_M, GRID_Y0_M, REGIONS
from src.utils.grid import (
    ease2_xy_to_lonlat_scalar,
    expected_canvas_geotransform,
    rowcol_to_xy_center,
)


def inspect_geotiff(tif_path: Path, region: str) -> dict:
    import rasterio

    with rasterio.open(tif_path) as src:
        exp_shape = REGIONS[region].canvas_shape
        exp_gt = expected_canvas_geotransform(region)
        t = src.transform
        obs_gt = (t.c, t.a, t.b, t.f, t.d, t.e)
        gt_err = max(abs(a - b) for a, b in zip(obs_gt, exp_gt))

        band_summaries = []
        n_check = min(src.count, 10)
        for idx in range(1, n_check + 1):
            raw = src.read(idx)
            masked = src.read(idx, masked=True)
            finite = np.isfinite(raw)
            band_summaries.append({
                "band": idx,
                "desc": src.descriptions[idx - 1],
                "dtype": src.dtypes[idx - 1],
                "n_nan": int(np.isnan(raw).sum()),
                "n_zero": int((raw == 0).sum()),
                "n_m9999": int((raw == -9999).sum()),
                "n_masked": int(masked.mask.sum()),
                "min_finite": float(np.min(raw[finite])) if finite.any() else None,
                "max_finite": float(np.max(raw[finite])) if finite.any() else None,
            })

        return {
            "file": str(tif_path),
            "shape": [src.height, src.width],
            "expected_shape": list(exp_shape),
            "shape_ok": (src.height, src.width) == exp_shape,
            "crs_wkt": src.crs.to_wkt() if src.crs else None,
            "crs_epsg": src.crs.to_epsg() if src.crs else None,
            "geotransform_max_err_m": gt_err,
            "nodata": str(src.nodata),
            "band_count": src.count,
            "first_bands": band_summaries,
        }


def inspect_smapl4_h5(h5_path: Path) -> dict:
    import h5py

    with h5py.File(h5_path, "r") as f:
        x = np.asarray(f["x"][:], dtype=np.float64)
        y = np.asarray(f["y"][:], dtype=np.float64)
        cell_lat = np.asarray(f["cell_lat"][:], dtype=np.float64)
        cell_lon = np.asarray(f["cell_lon"][:], dtype=np.float64)
        sm_s = np.asarray(f["Geophysical_Data/sm_surface"][:], dtype=np.float64)
        sm_r = np.asarray(f["Geophysical_Data/sm_rootzone"][:], dtype=np.float64)
        fill_s = float(f["Geophysical_Data/sm_surface"].attrs.get("_FillValue", -9999.0))
        fill_r = float(f["Geophysical_Data/sm_rootzone"].attrs.get("_FillValue", -9999.0))

    dx = np.diff(x)
    dy = np.diff(y)
    exp_step = GRID_CELL_M / 4.0

    # Verify exact 4x4 nesting: average of each 4 consecutive 9km centers == 36km center
    x_4x = x.reshape(GRID_NCOLS, 4).mean(axis=1)
    y_4x = y.reshape(GRID_NROWS, 4).mean(axis=1)
    exp_x36 = np.array([GRID_X0_M + (c + 0.5) * GRID_CELL_M for c in range(GRID_NCOLS)])
    exp_y36 = np.array([GRID_Y0_M - (r + 0.5) * GRID_CELL_M for r in range(GRID_NROWS)])

    # Check regional slices and lon/lat closure on a sample 36km cell center
    r_test, c_test = 88, 250
    lon_36, lat_36 = ease2_xy_to_lonlat_scalar(*rowcol_to_xy_center(r_test, c_test))
    lat_9_4x4 = float(cell_lat[4 * r_test : 4 * (r_test + 1), 4 * c_test : 4 * (c_test + 1)].mean())
    lon_9_4x4 = float(cell_lon[4 * r_test : 4 * (r_test + 1), 4 * c_test : 4 * (c_test + 1)].mean())

    valid_s = (sm_s != fill_s) & np.isfinite(sm_s)
    valid_r = (sm_r != fill_r) & np.isfinite(sm_r)

    return {
        "file": str(h5_path),
        "shape": list(sm_s.shape),
        "expected_shape": [GRID_NROWS * 4, GRID_NCOLS * 4],
        "dx_mean_m": float(np.mean(dx)),
        "dy_mean_m": float(np.mean(dy)),
        "expected_9km_step_m": exp_step,
        "dx_max_err_from_exact_quarter_m": float(np.max(np.abs(dx - exp_step))),
        "dy_max_err_from_exact_quarter_m": float(np.max(np.abs(dy + exp_step))),
        "x_4x4_center_max_err_m": float(np.max(np.abs(x_4x - exp_x36))),
        "y_4x4_center_max_err_m": float(np.max(np.abs(y_4x - exp_y36))),
        "sample_cell_lat_lon_36km": [lat_36, lon_36],
        "sample_cell_4x4_mean_lat_lon": [lat_9_4x4, lon_9_4x4],
        "sm_surface_min_max": [float(sm_s[valid_s].min()), float(sm_s[valid_s].max())],
        "sm_rootzone_min_max": [float(sm_r[valid_r].min()), float(sm_r[valid_r].max())],
        "sm_surface_gt070_px": int((sm_s[valid_s] > 0.70).sum()),
        "sm_rootzone_gt070_px": int((sm_r[valid_r] > 0.70).sum()),
        "surf_vs_root_mask_diff_px": int((valid_s != valid_r).sum()),
    }


def inspect_daily_sources():
    """Inspect one real file per product and inventory calendar gaps and overlaps."""
    from configs.paths import RAW_SOURCE_DIRS
    from src.data.daily import ISO
    from src.data.insitu import probe as probe_ismn
    from src.data.satellites import PRODUCTS, inventory, probe

    result = {}
    for product in PRODUCTS:
        files, skipped = inventory(product)
        first = next(iter(next(iter(files.values())).values()))[0]
        result[product] = {
            "sample": probe(product, first),
            "days": len(files),
            "missing_dates": sorted(set(ISO.tolist()) - files.keys()),
            "out_of_range": skipped,
            "duplicates": {
                day + orbit: [p.name for p in paths]
                for day, daily in files.items()
                for orbit, paths in daily.items()
                if len(paths) > 1
            },
        }
    result["ismn"] = [probe_ismn(p) for p in sorted(RAW_SOURCE_DIRS["ismn_insitu"].glob("*/*.zip"))]
    if not result["ismn"]:
        raise FileNotFoundError("Missing ISMN archives")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify GEE GeoTIFFs or native SPL4SMGP v008 HDF5 files.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tif = sub.add_parser("geotiff", help="Inspect a GEE-exported GeoTIFF.")
    p_tif.add_argument("--path", type=Path, required=True)
    p_tif.add_argument("--region", required=True, choices=list(REGIONS))

    p_h5 = sub.add_parser("smapl4-h5", help="Inspect a native NASA SPL4SMGP v008 HDF5 granule.")
    p_h5.add_argument("--path", type=Path, required=True)

    for product in ("cyg", "smap", "amsr2", "ismn"):
        sub.add_parser(product).add_argument("--path", type=Path, required=True)

    sub.add_parser("daily", help="Inspect satellites and both ISMN regions.")
    args = parser.parse_args()
    if args.cmd == "daily":
        res = inspect_daily_sources()
    elif args.cmd == "geotiff":
        res = inspect_geotiff(args.path, args.region)
    elif args.cmd == "smapl4-h5":
        res = inspect_smapl4_h5(args.path)
    elif args.cmd == "ismn":
        from src.data.insitu import probe

        res = probe(args.path)
    else:
        from src.data.satellites import probe

        res = probe(args.cmd, args.path)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
