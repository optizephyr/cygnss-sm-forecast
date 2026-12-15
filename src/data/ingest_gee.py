"""Ingest Google Earth Engine exported GeoTIFFs into standardized Zarr stores.

Expects GEE exports in `data/raw/gee_exports/cygnss_36km_{region}/` (or CYGNSS_GEE_EXPORTS_DIR):
  - static_{region}.tif                  -> static.zarr + grid_meta.zarr
  - era5_target_{region}_y*.tif          -> target_daily.zarr (era5_sm_surf/shal/root)
  - era5_met_{region}_y*.tif             -> met_era5_daily.zarr (met_tp/t2m/d2m/ssrd)
  - smapl4_{region}_y*.tif               -> target_daily.zarr (smapl4_sm_surf/root, optional unless --require-smapl4)

Guarantees:
  - Exact shape, GeoTransform, and EPSG:6933 CRS verification on every GeoTIFF.
  - Masked / NoData reading (`masked=True -> np.nan`) so ocean / missing pixels are never read as 0.
  - Strict completeness checks: expected yearly file count (8), malformed/unexpected band rejection,
    zero duplicate `(date, var)` pairs, full 2,923-day coverage per variable, all-NaN diagnostics,
    and source-specific physical bounds (`sm_era5`, `sm_smapl4`, static & meteorological bounds).
  - Atomic Zarr staging and swap: failed ingestion never corrupts or overwrites previously validated stores.

Usage:
    python -m src.data.ingest_gee --region r1_us
"""

from __future__ import annotations

import argparse
import os
import shutil
import uuid
from pathlib import Path
from typing import Any

from configs.constants import (
    CRS_GRID,
    DATE_END,
    DATE_START,
    GEE_EXPECTED_YEAR_CHUNKS,
    PHYSICAL_BOUNDS,
    REGIONS,
    STATIC_GEE_OPTIONAL_BANDS,
    STATIC_GEE_REQUIRED_BANDS,
)
from configs.paths import gee_region_dir, processed_region_dir
from src.utils.grid import build_grid_meta, expected_canvas_geotransform
from src.utils.io_zarr import check_physical_bounds, open_zarr_group, write_zarr_array
from src.utils.time_utils import date_range


def _verify_raster_crs(src: Any) -> None:
    """Assert GeoTIFF CRS is equivalent to EASE-Grid 2.0 Global (EPSG:6933)."""
    if src.crs is None:
        raise ValueError(f"{src.name}: missing CRS metadata (expected {CRS_GRID})")

    from pyproj import CRS

    obs_crs = CRS.from_wkt(src.crs.to_wkt())
    exp_crs = CRS.from_epsg(6933)
    if not obs_crs.equals(exp_crs):
        raise ValueError(
            f"{src.name}: CRS mismatch: observed {obs_crs.to_string()!r}, expected {CRS_GRID!r}"
        )


def _verify_raster_alignment(src: Any, region: str, tol_m: float = 1.0) -> None:
    """Assert GeoTIFF exact (H_canvas, W_canvas) shape, EPSG:6933 CRS, and GeoTransform."""
    spec = REGIONS[region]
    h_exp, w_exp = spec.canvas_shape
    if (src.height, src.width) != (h_exp, w_exp):
        raise ValueError(
            f"{src.name}: shape mismatch {(src.height, src.width)} != expected {(h_exp, w_exp)}"
        )
    _verify_raster_crs(src)
    exp_gt = expected_canvas_geotransform(region)
    t = src.transform
    obs_gt = (t.c, t.a, t.b, t.f, t.d, t.e)
    max_err = max(abs(a - b) for a, b in zip(obs_gt, exp_gt))
    if max_err > tol_m:
        raise ValueError(
            f"{src.name}: GeoTransform mismatch (max_err={max_err:.4f} m): {obs_gt} vs {exp_gt}"
        )


def _read_band_as_float32_nan(src: Any, idx: int):
    """Read a GeoTIFF band respecting internal masks and NoData tags, returning float32 with np.nan."""
    import numpy as np

    arr = src.read(idx, masked=True).astype(np.float32).filled(np.nan)
    if src.nodata is not None and not np.isnan(src.nodata):
        arr = np.where(arr == np.float32(src.nodata), np.nan, arr)
    return arr


def _atomic_update_zarr(
    zarr_path: Path,
    arrays_to_write: dict[str, tuple[Any, str | None, dict[str, Any] | None]],
    *,
    preserve_existing: bool = True,
) -> None:
    """Stage Zarr writes into a temp directory and atomically swap into place."""
    zarr_path = Path(zarr_path)
    zarr_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = zarr_path.parent / f".{zarr_path.name}.tmp_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    backup_path = zarr_path.parent / f".{zarr_path.name}.bak_{os.getpid()}_{uuid.uuid4().hex[:8]}"

    try:
        if preserve_existing and zarr_path.exists():
            shutil.copytree(zarr_path, tmp_path)
            grp = open_zarr_group(tmp_path, mode="a")
        else:
            grp = open_zarr_group(tmp_path, mode="w")

        for name, (data, dtype, attrs) in arrays_to_write.items():
            write_zarr_array(grp, name, data, dtype=dtype, attrs=attrs)

        if zarr_path.exists():
            os.replace(zarr_path, backup_path)
        try:
            os.replace(tmp_path, zarr_path)
        except Exception:
            if backup_path.exists() and not zarr_path.exists():
                os.replace(backup_path, zarr_path)
            raise
        if backup_path.exists():
            shutil.rmtree(backup_path, ignore_errors=True)
    except Exception:
        if tmp_path.exists():
            shutil.rmtree(tmp_path, ignore_errors=True)
        raise


def ingest_static(region: str, src_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Validate and atomically ingest static_{region}.tif -> grid_meta.zarr and static.zarr."""
    import numpy as np
    import rasterio

    tif_path = src_dir / f"static_{region}.tif"
    if not tif_path.is_file():
        raise FileNotFoundError(f"Missing GEE static export: {tif_path}")

    allowed_bands = set(STATIC_GEE_REQUIRED_BANDS) | set(STATIC_GEE_OPTIONAL_BANDS)
    bands_data: dict[str, np.ndarray] = {}

    with rasterio.open(tif_path) as src:
        _verify_raster_alignment(src, region)
        if src.count != len(src.descriptions):
            raise ValueError(f"{tif_path.name}: band count mismatch with descriptions")
        for idx, desc in enumerate(src.descriptions, start=1):
            if not desc or not str(desc).strip():
                raise ValueError(f"{tif_path.name}: band {idx} has missing/empty description")
            name = str(desc).strip()
            if name in bands_data:
                raise ValueError(f"{tif_path.name}: duplicate static band {name!r}")
            if name not in allowed_bands:
                raise ValueError(
                    f"{tif_path.name}: unexpected static band {name!r}; allowed: {sorted(allowed_bands)}"
                )
            arr = _read_band_as_float32_nan(src, idx)
            if name in PHYSICAL_BOUNDS:
                check_physical_bounds(name, arr, allow_all_nan=False)
            bands_data[name] = arr

    missing_req = [b for b in STATIC_GEE_REQUIRED_BANDS if b not in bands_data]
    if missing_req:
        raise ValueError(f"{tif_path.name}: missing required static bands: {missing_req}")

    sc = bands_data["sand"] + bands_data["clay"]
    valid_sc = np.isfinite(sc)
    if valid_sc.any() and float(np.max(sc[valid_sc])) > 100.5:
        raise ValueError(f"sand + clay exceeds 100.5%: max={float(np.max(sc[valid_sc])):.2f}")

    lf = bands_data["land_frac"]
    if not np.any(np.isfinite(lf) & (lf >= 0.50)):
        raise ValueError(f"{tif_path.name}: land_frac has zero pixels >= 0.50")

    grid = build_grid_meta(region, scope="canvas")
    grid_payload: dict[str, tuple[Any, str | None, dict[str, Any] | None]] = {
        "global_row": (grid.global_row, "int32", None),
        "global_col": (grid.global_col, "int32", None),
        "lat": (grid.lat, "float32", None),
        "lon": (grid.lon, "float32", None),
        "roi_mask": (grid.roi_mask, "uint8", None),
        "land_frac": (lf, "float32", None),
    }
    static_payload: dict[str, tuple[Any, str | None, dict[str, Any] | None]] = {
        "roi_mask": (grid.roi_mask, "uint8", None),
    }
    for name, arr in bands_data.items():
        static_payload[name] = (
            arr,
            "float32",
            {"valid_pixel_count": int(np.isfinite(arr).sum()), "source_file": tif_path.name},
        )

    _atomic_update_zarr(out_dir / "grid_meta.zarr", grid_payload, preserve_existing=False)
    _atomic_update_zarr(out_dir / "static.zarr", static_payload, preserve_existing=True)

    summary = {
        "region": region,
        "bands": list(bands_data),
        "n_land_ge05": int((np.isfinite(lf) & (lf >= 0.50)).sum()),
    }
    print(f"[ingest_static] Wrote {summary['bands']} to {out_dir / 'static.zarr'} (land>=0.5: {summary['n_land_ge05']})")
    return summary


def _ingest_daily_stack(
    region: str,
    tif_paths: list[Path],
    var_names: tuple[str, ...],
    zarr_path: Path,
    bound_kinds: dict[str, str],
    *,
    optional_var_names: tuple[str, ...] = (),
    expected_file_count: int = GEE_EXPECTED_YEAR_CHUNKS,
    strict_completeness: bool = True,
) -> dict[str, Any]:
    """Validate and atomically stack yearly multi-band GEE GeoTIFFs (`yyyyMMdd__var`) onto the 2,923-day axis."""
    import numpy as np
    import rasterio

    if not tif_paths:
        raise FileNotFoundError(f"No matching GeoTIFFs found for {var_names}")
    if strict_completeness and len(tif_paths) != expected_file_count:
        raise ValueError(
            f"Expected {expected_file_count} yearly GeoTIFFs for {var_names}, found {len(tif_paths)}: "
            f"{[p.name for p in tif_paths]}"
        )

    all_dates = date_range(DATE_START, DATE_END)
    date_to_idx = {d.strftime("%Y%m%d"): i for i, d in enumerate(all_dates)}
    h_c, w_c = REGIONS[region].canvas_shape
    n_days = len(all_dates)

    allowed_vars = var_names + optional_var_names
    arrays = {v: np.full((n_days, h_c, w_c), np.nan, dtype=np.float32) for v in allowed_vars}
    seen_dates: dict[str, set[str]] = {v: set() for v in allowed_vars}
    total_bands_read = 0

    for tif_path in sorted(tif_paths):
        with rasterio.open(tif_path) as src:
            _verify_raster_alignment(src, region)
            for idx, desc in enumerate(src.descriptions, start=1):
                if not desc or "__" not in str(desc):
                    raise ValueError(
                        f"{tif_path.name} band {idx}: malformed band description {desc!r} (expected 'yyyyMMdd__var')"
                    )
                d_str, var = str(desc).strip().split("__", maxsplit=1)
                if var not in arrays:
                    raise ValueError(
                        f"{tif_path.name} band {idx}: unexpected variable {var!r} (expected one of {allowed_vars})"
                    )
                if d_str not in date_to_idx:
                    raise ValueError(
                        f"{tif_path.name} band {idx}: date {d_str!r} outside [{DATE_START}, {DATE_END}]"
                    )
                if d_str in seen_dates[var]:
                    raise ValueError(
                        f"{tif_path.name} band {idx}: duplicate (date={d_str}, var={var}) entry"
                    )
                arrays[var][date_to_idx[d_str]] = _read_band_as_float32_nan(src, idx)
                seen_dates[var].add(d_str)
                total_bands_read += 1

    active_vars = list(var_names) + [v for v in optional_var_names if seen_dates[v]]

    if strict_completeness:
        for var in active_vars:
            missing = sorted(set(date_to_idx) - seen_dates[var])
            if missing:
                raise ValueError(
                    f"{var}: missing {len(missing)}/{n_days} dates (first 10: {missing[:10]})"
                )
        exp_total_bands = n_days * len(active_vars)
        if total_bands_read != exp_total_bands:
            raise ValueError(
                f"Total bands read ({total_bands_read}) != expected ({exp_total_bands}) for {active_vars}"
            )

    diagnostics: dict[str, dict[str, Any]] = {}
    payload: dict[str, tuple[Any, str | None, dict[str, Any] | None]] = {
        "date": ([d.isoformat() for d in all_dates], "U10", None),
    }

    for var in active_vars:
        data = arrays[var]
        if var in bound_kinds:
            check_physical_bounds(bound_kinds[var], data, allow_all_nan=False)
        day_has_finite = np.isfinite(data).any(axis=(1, 2))
        all_nan_dates = [all_dates[i].isoformat() for i, ok in enumerate(day_has_finite) if not ok]
        valid_frac = float(np.isfinite(data).mean())
        diag = {
            "n_source_files": len(tif_paths),
            "n_unique_dates_read": len(seen_dates[var]),
            "n_all_nan_days": len(all_nan_dates),
            "all_nan_dates_sample": all_nan_dates[:20],
            "finite_fraction": round(valid_frac, 6),
        }
        diagnostics[var] = diag
        payload[var] = (data, "float32", diag)

    _atomic_update_zarr(zarr_path, payload, preserve_existing=True)
    print(
        f"[ingest_daily] Wrote {list(arrays)} ({n_days} days, {total_bands_read} bands from {len(tif_paths)} files) "
        f"to {zarr_path} | all-NaN days: { {k: v['n_all_nan_days'] for k, v in diagnostics.items()} }"
    )
    return {
        "zarr_path": str(zarr_path),
        "n_files": len(tif_paths),
        "total_bands_read": total_bands_read,
        "vars": diagnostics,
    }


def run_ingest(
    region: str,
    src_dir: Path | None = None,
    skip_missing: bool = False,
    require_smapl4: bool = False,
    strict_completeness: bool = True,
) -> dict[str, Any]:
    """Ingest all GEE GeoTIFF products for a region with strict validation and atomic Zarr writes."""
    src = src_dir or gee_region_dir(region)
    out = processed_region_dir(region)
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"region": region}

    if (src / f"static_{region}.tif").is_file() or not skip_missing:
        report["static"] = ingest_static(region, src, out)

    era5_target_tifs = sorted(src.glob(f"era5_target_{region}_*.tif"))
    if era5_target_tifs or not skip_missing:
        report["era5_target"] = _ingest_daily_stack(
            region=region,
            tif_paths=era5_target_tifs,
            var_names=("era5_sm_surf", "era5_sm_shal", "era5_sm_root"),
            zarr_path=out / "target_daily.zarr",
            bound_kinds={"era5_sm_surf": "sm_era5", "era5_sm_shal": "sm_era5", "era5_sm_root": "sm_era5"},
            strict_completeness=strict_completeness,
        )

    era5_met_tifs = sorted(src.glob(f"era5_met_{region}_*.tif"))
    if era5_met_tifs or not skip_missing:
        report["era5_met"] = _ingest_daily_stack(
            region=region,
            tif_paths=era5_met_tifs,
            var_names=("met_tp", "met_t2m", "met_d2m", "met_ssrd"),
            optional_var_names=("met_ssr",),
            zarr_path=out / "met_era5_daily.zarr",
            bound_kinds={
                "met_tp": "tp",
                "met_t2m": "t2m",
                "met_d2m": "d2m",
                "met_ssrd": "ssrd",
                "met_ssr": "ssr",
            },
            strict_completeness=strict_completeness,
        )

    smapl4_tifs = sorted(src.glob(f"smapl4_{region}_*.tif"))
    if smapl4_tifs or require_smapl4:
        report["smapl4"] = _ingest_daily_stack(
            region=region,
            tif_paths=smapl4_tifs,
            var_names=("smapl4_sm_surf", "smapl4_sm_root"),
            zarr_path=out / "target_daily.zarr",
            bound_kinds={"smapl4_sm_surf": "sm_smapl4", "smapl4_sm_root": "sm_smapl4"},
            strict_completeness=strict_completeness,
        )
    else:
        print(
            f"[run_ingest] SMAP L4 GeoTIFFs not found in {src}; skipped "
            "(pass --require-smapl4 to enforce, or ingest native NSIDC SPL4SMGP v8 via smap_l4_native)."
        )

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest GEE GeoTIFFs into standardized Zarr stores.")
    parser.add_argument("--region", required=True, choices=list(REGIONS))
    parser.add_argument("--src-dir", type=Path, default=None)
    parser.add_argument("--skip-missing", action="store_true", help="Skip missing required product groups.")
    parser.add_argument(
        "--require-smapl4",
        action="store_true",
        help="Require GEE SMAP L4 GeoTIFFs to be present (optional by default).",
    )
    parser.add_argument(
        "--allow-partial-years",
        action="store_true",
        help="Disable strict 8-file / 2,923-day completeness checks (for debugging subsets only).",
    )
    args = parser.parse_args()
    run_ingest(
        args.region,
        src_dir=args.src_dir,
        skip_missing=args.skip_missing,
        require_smapl4=args.require_smapl4,
        strict_completeness=not args.allow_partial_years,
    )


if __name__ == "__main__":
    main()
