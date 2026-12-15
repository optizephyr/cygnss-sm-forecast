"""Ingest Google Earth Engine exported GeoTIFFs into standardized Zarr stores.

Expects GEE exports in `data/raw/gee_exports/cygnss_36km_{region}/` (or CYGNSS_GEE_EXPORTS_DIR):
  - static_{region}.tif                  -> static.zarr + grid_meta.zarr
  - era5_target_{region}_y*.tif          -> target_daily.zarr (era5_sm_surf/shal/root)
  - era5_met_{region}_y*.tif             -> met_era5_daily.zarr (met_tp/t2m/d2m/ssrd)
  - smapl4_{region}_y*.tif               -> target_daily.zarr (smapl4_sm_surf/root)

Usage:
    python -m src.data.ingest_gee --region r1_us
"""

from __future__ import annotations

import argparse
from pathlib import Path

from configs.constants import DATE_END, DATE_START, REGIONS
from configs.paths import gee_region_dir, processed_region_dir
from src.utils.grid import build_grid_meta, expected_canvas_geotransform
from src.utils.io_zarr import check_physical_bounds, open_zarr_group, write_zarr_array
from src.utils.time_utils import date_range


def _verify_raster_alignment(src, region: str, tol_m: float = 1.0) -> None:
    """Assert GeoTIFF exact (H_canvas, W_canvas) shape and EASE-Grid 2.0 GeoTransform."""
    spec = REGIONS[region]
    h_exp, w_exp = spec.canvas_shape
    if (src.height, src.width) != (h_exp, w_exp):
        raise ValueError(
            f"{src.name}: shape mismatch {(src.height, src.width)} != expected {(h_exp, w_exp)}"
        )
    exp_gt = expected_canvas_geotransform(region)
    t = src.transform
    obs_gt = (t.c, t.a, t.b, t.f, t.d, t.e)
    max_err = max(abs(a - b) for a, b in zip(obs_gt, exp_gt))
    if max_err > tol_m:
        raise ValueError(
            f"{src.name}: GeoTransform mismatch (max_err={max_err:.4f} m): {obs_gt} vs {exp_gt}"
        )


def ingest_static(region: str, src_dir: Path, out_dir: Path) -> None:
    """Ingest static_{region}.tif -> grid_meta.zarr and static.zarr."""
    import numpy as np
    import rasterio

    tif_path = src_dir / f"static_{region}.tif"
    if not tif_path.is_file():
        raise FileNotFoundError(f"Missing GEE static export: {tif_path}")

    grid = build_grid_meta(region, scope="canvas")
    g_meta = open_zarr_group(out_dir / "grid_meta.zarr", mode="w")
    write_zarr_array(g_meta, "global_row", grid.global_row, dtype="int32")
    write_zarr_array(g_meta, "global_col", grid.global_col, dtype="int32")
    write_zarr_array(g_meta, "lat", grid.lat, dtype="float32")
    write_zarr_array(g_meta, "lon", grid.lon, dtype="float32")
    write_zarr_array(g_meta, "roi_mask", grid.roi_mask, dtype="uint8")

    g_static = open_zarr_group(out_dir / "static.zarr", mode="a")
    write_zarr_array(g_static, "roi_mask", grid.roi_mask, dtype="uint8")

    bands_data: dict[str, np.ndarray] = {}
    with rasterio.open(tif_path) as src:
        _verify_raster_alignment(src, region)
        for idx, desc in enumerate(src.descriptions, start=1):
            arr = src.read(idx).astype(np.float32)
            if src.nodata is not None and not np.isnan(src.nodata):
                arr = np.where(arr == src.nodata, np.nan, arr)
            bands_data[desc] = arr
            write_zarr_array(g_static, desc, arr, dtype="float32")

    if "land_frac" in bands_data:
        write_zarr_array(g_meta, "land_frac", bands_data["land_frac"], dtype="float32")
    if "sand" in bands_data and "clay" in bands_data:
        sc = bands_data["sand"] + bands_data["clay"]
        valid = np.isfinite(sc)
        if valid.any() and float(np.max(sc[valid])) > 100.5:
            raise ValueError(f"sand + clay exceeds 100%: max={float(np.max(sc[valid])):.2f}")
    print(f"[ingest_static] Wrote {list(bands_data)} to {out_dir / 'static.zarr'}")


def _ingest_daily_stack(
    region: str,
    tif_paths: list[Path],
    var_names: tuple[str, ...],
    zarr_path: Path,
    bound_kinds: dict[str, str],
) -> None:
    """Stack yearly multi-band GEE GeoTIFFs (`yyyyMMdd__var`) onto the full 2,923-day axis."""
    import numpy as np
    import rasterio

    if not tif_paths:
        raise FileNotFoundError(f"No matching GeoTIFFs found for {var_names}")

    all_dates = date_range(DATE_START, DATE_END)
    date_to_idx = {d.strftime("%Y%m%d"): i for i, d in enumerate(all_dates)}
    h_c, w_c = REGIONS[region].canvas_shape
    n_days = len(all_dates)

    arrays = {v: np.full((n_days, h_c, w_c), np.nan, dtype=np.float32) for v in var_names}

    for tif_path in sorted(tif_paths):
        with rasterio.open(tif_path) as src:
            _verify_raster_alignment(src, region)
            for idx, desc in enumerate(src.descriptions, start=1):
                if not desc or "__" not in desc:
                    continue
                d_str, var = desc.split("__", maxsplit=1)
                if var not in arrays or d_str not in date_to_idx:
                    continue
                arr = src.read(idx).astype(np.float32)
                if src.nodata is not None and not np.isnan(src.nodata):
                    arr = np.where(arr == src.nodata, np.nan, arr)
                arrays[var][date_to_idx[d_str]] = arr

    grp = open_zarr_group(zarr_path, mode="a")
    write_zarr_array(grp, "date", [d.isoformat() for d in all_dates], dtype="U10")
    for var, data in arrays.items():
        if var in bound_kinds:
            check_physical_bounds(bound_kinds[var], data)
        write_zarr_array(grp, var, data, dtype="float32")
    print(f"[ingest_daily] Wrote {list(arrays)} ({n_days} days) to {zarr_path}")


def run_ingest(region: str, src_dir: Path | None = None, skip_missing: bool = False) -> None:
    src = src_dir or gee_region_dir(region)
    out = processed_region_dir(region)
    out.mkdir(parents=True, exist_ok=True)

    if (src / f"static_{region}.tif").is_file() or not skip_missing:
        ingest_static(region, src, out)

    era5_target_tifs = sorted(src.glob(f"era5_target_{region}_*.tif"))
    if era5_target_tifs or not skip_missing:
        _ingest_daily_stack(
            region=region,
            tif_paths=era5_target_tifs,
            var_names=("era5_sm_surf", "era5_sm_shal", "era5_sm_root"),
            zarr_path=out / "target_daily.zarr",
            bound_kinds={"era5_sm_surf": "sm", "era5_sm_shal": "sm", "era5_sm_root": "sm"},
        )

    era5_met_tifs = sorted(src.glob(f"era5_met_{region}_*.tif"))
    if era5_met_tifs or not skip_missing:
        _ingest_daily_stack(
            region=region,
            tif_paths=era5_met_tifs,
            var_names=("met_tp", "met_t2m", "met_d2m", "met_ssrd"),
            zarr_path=out / "met_era5_daily.zarr",
            bound_kinds={"met_tp": "tp", "met_t2m": "t2m", "met_d2m": "d2m", "met_ssrd": "ssrd"},
        )

    smapl4_tifs = sorted(src.glob(f"smapl4_{region}_*.tif"))
    if smapl4_tifs:
        _ingest_daily_stack(
            region=region,
            tif_paths=smapl4_tifs,
            var_names=("smapl4_sm_surf", "smapl4_sm_root"),
            zarr_path=out / "target_daily.zarr",
            bound_kinds={"smapl4_sm_surf": "sm", "smapl4_sm_root": "sm"},
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest GEE GeoTIFFs into standardized Zarr stores.")
    parser.add_argument("--region", required=True, choices=list(REGIONS))
    parser.add_argument("--src-dir", type=Path, default=None)
    parser.add_argument("--skip-missing", action="store_true")
    args = parser.parse_args()
    run_ingest(args.region, src_dir=args.src_dir, skip_missing=args.skip_missing)


if __name__ == "__main__":
    main()
