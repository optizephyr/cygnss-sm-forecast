"""Ingest Google Earth Engine exported GeoTIFFs into standardized Zarr stores.

Expects GEE exports in `data/raw/gee_exports/cygnss_36km_{region}/` (or CYGNSS_GEE_EXPORTS_DIR):
  - static_{region}.tif                  -> static.zarr + grid_meta.zarr (11 formal static bands)
  - era5_target_{region}_y*.tif          -> target_daily.zarr (era5_sm_surf/shal/root)
  - era5_met_{region}_y*.tif             -> met_era5_daily.zarr (5 formal bands: met_tp/t2m/d2m/ssrd/ssr)
  - smapl4_{region}_y*.tif               -> target_daily.zarr (only with --smapl4-source gee or --require-smapl4)

Formal mode guarantees (default):
  - Exact shape, GeoTransform, EPSG:6933 CRS, and explicit `noData == -9999` verification.
  - Rejects legacy 7-band static exports and legacy 4-band met exports unless `--allow-legacy-schema` is set
    (verified legacy Float32-NaN `era5_target` files can be selectively reused via `--allow-legacy-era5-target`).
  - Strict completeness checks: 8 yearly files, malformed/unexpected band rejection, zero duplicate `(date, var)`,
    full 2,923-day coverage per variable, zero unexpected whole-day all-NaN placeholders, and source-specific
    physical bounds (`sm_era5`, `sm_smapl4` with `>0.90` sensitivity count logging, static & meteorological bounds).
  - Atomic Zarr staging and swap with `preprocess_schema_version` group metadata.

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

from filelock import FileLock

from configs.constants import (
    CRS_GRID,
    DATE_END,
    DATE_START,
    GEE_EXPECTED_YEAR_CHUNKS,
    GEE_NODATA_VALUE,
    PHYSICAL_BOUNDS,
    PREPROCESS_SCHEMA_VERSION,
    REGIONS,
    STATIC_GEE_LEGACY_REQUIRED_BANDS,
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

    try:
        from pyproj import CRS

        obs_crs = CRS.from_wkt(src.crs.to_wkt())
        exp_crs = CRS.from_epsg(6933)
        is_equal = obs_crs.equals(exp_crs)
        obs_label = obs_crs.to_string()
    except ImportError:
        from rasterio.crs import CRS as RasterioCRS

        obs_crs = RasterioCRS.from_wkt(src.crs.to_wkt())
        exp_crs = RasterioCRS.from_epsg(6933)
        is_equal = obs_crs == exp_crs
        obs_label = obs_crs.to_string()

    if not is_equal:
        raise ValueError(
            f"{src.name}: CRS mismatch: observed {obs_label!r}, expected {CRS_GRID!r}"
        )


def _verify_raster_nodata(src: Any, *, require_explicit_nodata: bool) -> None:
    """Assert GeoTIFF carries the formal explicit NoData tag (`-9999.0`) when required."""
    import numpy as np

    if not require_explicit_nodata:
        return
    if src.nodata is None or np.isnan(src.nodata) or abs(float(src.nodata) - GEE_NODATA_VALUE) > 1e-3:
        raise ValueError(
            f"{src.name}: missing or non-standard GeoTIFF NoData tag ({src.nodata!r}); "
            f"formal exports must set formatOptions={{noData: {GEE_NODATA_VALUE}}} "
            "(pass allow_legacy_schema=True or allow_legacy_era5_target=True only for verified legacy files)."
        )


def _verify_raster_alignment(
    src: Any,
    region: str,
    tol_m: float = 1.0,
    *,
    require_explicit_nodata: bool = False,
) -> None:
    """Assert GeoTIFF exact (H_canvas, W_canvas) shape, EPSG:6933 CRS, GeoTransform, and optional NoData tag."""
    spec = REGIONS[region]
    h_exp, w_exp = spec.canvas_shape
    if (src.height, src.width) != (h_exp, w_exp):
        raise ValueError(
            f"{src.name}: shape mismatch {(src.height, src.width)} != expected {(h_exp, w_exp)}"
        )
    _verify_raster_crs(src)
    _verify_raster_nodata(src, require_explicit_nodata=require_explicit_nodata)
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
    group_attrs: dict[str, Any] | None = None,
    arrays_to_delete: tuple[str, ...] = (),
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

        for stale_name in arrays_to_delete:
            if stale_name in grp:
                del grp[stale_name]
        for name, (data, dtype, attrs) in arrays_to_write.items():
            write_zarr_array(grp, name, data, dtype=dtype, attrs=attrs)
        if group_attrs:
            grp.attrs.update(group_attrs)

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


def _target_daily_lock(zarr_path: Path) -> FileLock:
    # The lock must survive directory replacement, including the backup/rename gap.
    return FileLock(zarr_path.with_name(f".{zarr_path.name}.lock"))


def _check_smapl4_source_conflict(
    zarr_path: Path,
    target_source: str,
    *,
    force_switch: bool = False,
) -> None:
    """Refuse silent SMAP L4 source overwrites (e.g. GEE overwriting native 4x4) unless explicitly forced."""
    if not Path(zarr_path).exists():
        return
    grp = open_zarr_group(zarr_path, mode="r")
    existing = grp.attrs.get("smapl4_source")
    has_smapl4 = any(
        name in grp for name in ("smapl4_sm_surf", "smapl4_sm_root", "smapl4_root_gt090_flag")
    )
    if (existing or has_smapl4) and existing != target_source and not force_switch:
        raise ValueError(
            f"{zarr_path}: existing SMAP L4 source is {existing or 'unknown'!r}, refusing to overwrite with "
            f"{target_source!r} (pass --force-smapl4-source-switch to replace explicitly)."
        )


def ingest_static(
    region: str,
    src_dir: Path,
    out_dir: Path,
    *,
    allow_legacy_schema: bool = False,
) -> dict[str, Any]:
    """Validate and atomically ingest static_{region}.tif -> grid_meta.zarr and static.zarr."""
    import numpy as np
    import rasterio

    tif_path = src_dir / f"static_{region}.tif"
    if not tif_path.is_file():
        raise FileNotFoundError(f"Missing GEE static export: {tif_path}")

    required_bands = (
        STATIC_GEE_LEGACY_REQUIRED_BANDS if allow_legacy_schema else STATIC_GEE_REQUIRED_BANDS
    )
    allowed_bands = set(STATIC_GEE_REQUIRED_BANDS) | set(STATIC_GEE_OPTIONAL_BANDS)
    bands_data: dict[str, np.ndarray] = {}

    with rasterio.open(tif_path) as src:
        _verify_raster_alignment(
            src,
            region,
            require_explicit_nodata=not allow_legacy_schema,
        )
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

    missing_req = [b for b in required_bands if b not in bands_data]
    if missing_req:
        raise ValueError(
            f"{tif_path.name}: missing required static bands: {missing_req} "
            "(re-export with updated cygnss_01_static.js, or pass --allow-legacy-schema for debugging)."
        )

    sc = bands_data["sand"] + bands_data["clay"]
    valid_sc = np.isfinite(sc)
    if valid_sc.any() and float(np.max(sc[valid_sc])) > 100.5:
        raise ValueError(f"sand + clay exceeds 100.5%: max={float(np.max(sc[valid_sc])):.2f}")

    lf = bands_data["land_frac"]
    if not np.any(np.isfinite(lf) & (lf >= 0.50)):
        raise ValueError(f"{tif_path.name}: land_frac has zero pixels >= 0.50")

    schema_ver = "legacy_v1" if allow_legacy_schema else PREPROCESS_SCHEMA_VERSION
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
            {
                "valid_pixel_count": int(np.isfinite(arr).sum()),
                "source_file": tif_path.name,
                "preprocess_schema_version": schema_ver,
            },
        )

    g_attrs = {"region": region, "preprocess_schema_version": schema_ver}
    _atomic_update_zarr(out_dir / "grid_meta.zarr", grid_payload, preserve_existing=False, group_attrs=g_attrs)
    _atomic_update_zarr(out_dir / "static.zarr", static_payload, preserve_existing=True, group_attrs=g_attrs)

    summary = {
        "region": region,
        "schema_version": schema_ver,
        "bands": list(bands_data),
        "n_land_ge05": int((np.isfinite(lf) & (lf >= 0.50)).sum()),
    }
    print(
        f"[ingest_static] Wrote {summary['bands']} ({schema_ver}) to {out_dir / 'static.zarr'} "
        f"(land>=0.5: {summary['n_land_ge05']})"
    )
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
    max_all_nan_days: int = 0,
    allowed_missing_dates: set[str] | None = None,
    require_explicit_nodata: bool = True,
    schema_version: str = PREPROCESS_SCHEMA_VERSION,
    extra_group_attrs: dict[str, Any] | None = None,
    extra_var_attrs: dict[str, Any] | None = None,
    arrays_to_delete: tuple[str, ...] = (),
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
            _verify_raster_alignment(
                src,
                region,
                require_explicit_nodata=require_explicit_nodata,
            )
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
    for var in var_names:
        if not seen_dates[var]:
            raise ValueError(
                f"Required variable {var!r} was not found in any input GeoTIFF "
                f"(expected variables: {var_names})."
            )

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

    allow_set = {
        f"{d[:4]}-{d[4:6]}-{d[6:8]}" if len(d) == 8 and d.isdigit() else d
        for d in (allowed_missing_dates or set())
    }
    diagnostics: dict[str, dict[str, Any]] = {}
    payload: dict[str, tuple[Any, str | None, dict[str, Any] | None]] = {
        "date": ([d.isoformat() for d in all_dates], "U10", None),
    }

    for var in active_vars:
        data = arrays[var]
        if var in bound_kinds:
            check_physical_bounds(bound_kinds[var], data, allow_all_nan=False)

        # Check whole-day all-NaN slices across all ingested dates (or full 2,923-day axis in strict mode)
        day_has_finite = np.isfinite(data).any(axis=(1, 2))
        read_indices = (
            range(n_days)
            if strict_completeness
            else sorted(date_to_idx[d_str] for d_str in seen_dates[var])
        )
        all_nan_dates_in_scope = [all_dates[i].isoformat() for i in read_indices if not day_has_finite[i]]
        unexpected_all_nan = [d for d in all_nan_dates_in_scope if d not in allow_set]
        if max_all_nan_days >= 0 and len(unexpected_all_nan) > max_all_nan_days:
            raise ValueError(
                f"{var}: found {len(unexpected_all_nan)} unexpected whole-day all-NaN slices "
                f"(max_all_nan_days={max_all_nan_days}, first 10: {unexpected_all_nan[:10]})"
            )

        all_nan_dates_full = [all_dates[i].isoformat() for i, ok in enumerate(day_has_finite) if not ok]
        valid_frac = float(np.isfinite(data).mean())
        diag: dict[str, Any] = {
            "preprocess_schema_version": schema_version,
            "n_source_files": len(tif_paths),
            "n_unique_dates_read": len(seen_dates[var]),
            "n_all_nan_days": len(all_nan_dates_full),
            "n_all_nan_days_read": len(all_nan_dates_in_scope),
            "all_nan_dates_sample": all_nan_dates_in_scope[:20],
            "finite_fraction": round(valid_frac, 6),
        }
        if bound_kinds.get(var) == "sm_smapl4":
            gt090_mask = np.isfinite(data) & (data > 0.90)
            diag["n_px_gt090"] = int(gt090_mask.sum())
            diag["n_days_gt090"] = int(gt090_mask.any(axis=(1, 2)).sum())
        if extra_var_attrs:
            diag.update(extra_var_attrs)
        diagnostics[var] = diag
        payload[var] = (data, "float32", diag)

    g_attrs: dict[str, Any] = {"region": region, "preprocess_schema_version": schema_version}
    if extra_group_attrs:
        g_attrs.update(extra_group_attrs)
    _atomic_update_zarr(
        zarr_path,
        payload,
        preserve_existing=True,
        group_attrs=g_attrs,
        arrays_to_delete=arrays_to_delete,
    )
    print(
        f"[ingest_daily] Wrote {active_vars} ({n_days} days, {total_bands_read} bands from {len(tif_paths)} files) "
        f"to {zarr_path} | all-NaN read days: { {k: v['n_all_nan_days_read'] for k, v in diagnostics.items()} }"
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
    out_dir: Path | None = None,
    skip_missing: bool = False,
    require_smapl4: bool = False,
    smapl4_source: str = "none",
    force_smapl4_source_switch: bool = False,
    strict_completeness: bool = True,
    allow_legacy_schema: bool = False,
    allow_legacy_era5_target: bool = False,
    max_all_nan_days: int = 0,
    allowed_missing_dates: set[str] | None = None,
) -> dict[str, Any]:
    """Ingest GEE GeoTIFF products for a region with strict schema/completeness gates and source isolation."""
    if smapl4_source not in ("none", "gee"):
        raise ValueError(f"Unsupported smapl4_source={smapl4_source!r}; expected 'none' or 'gee'")
    ingest_smapl4 = require_smapl4 or smapl4_source == "gee"

    src = src_dir or gee_region_dir(region)
    out = out_dir or processed_region_dir(region)
    smapl4_tifs = sorted(src.glob(f"smapl4_{region}_*.tif"))
    if ingest_smapl4 and not smapl4_tifs:
        raise FileNotFoundError(f"No matching SMAP L4 GeoTIFFs found in {src} for {region}")
    out.mkdir(parents=True, exist_ok=True)
    target_zarr = out / "target_daily.zarr"
    # ERA5 also replaces target_daily.zarr. Keep the entire batch under the same
    # lock so no competing writer can change its source after the preflight.
    with _target_daily_lock(target_zarr):
        if ingest_smapl4:
            _check_smapl4_source_conflict(
                target_zarr, "gee_area_weighted", force_switch=force_smapl4_source_switch
            )
        return _ingest_gee_products(
            region,
            src,
            out,
            skip_missing=skip_missing,
            ingest_smapl4=ingest_smapl4,
            smapl4_tifs=smapl4_tifs,
            strict_completeness=strict_completeness,
            allow_legacy_schema=allow_legacy_schema,
            allow_legacy_era5_target=allow_legacy_era5_target,
            max_all_nan_days=max_all_nan_days,
            allowed_missing_dates=allowed_missing_dates,
        )


def _ingest_gee_products(
    region: str,
    src: Path,
    out: Path,
    *,
    skip_missing: bool,
    ingest_smapl4: bool,
    smapl4_tifs: list[Path],
    strict_completeness: bool,
    allow_legacy_schema: bool,
    allow_legacy_era5_target: bool,
    max_all_nan_days: int,
    allowed_missing_dates: set[str] | None,
) -> dict[str, Any]:
    target_zarr = out / "target_daily.zarr"
    report: dict[str, Any] = {"region": region}

    if (src / f"static_{region}.tif").is_file() or not skip_missing:
        report["static"] = ingest_static(region, src, out, allow_legacy_schema=allow_legacy_schema)

    era5_target_tifs = sorted(src.glob(f"era5_target_{region}_*.tif"))
    if era5_target_tifs or not skip_missing:
        legacy_target = allow_legacy_schema or allow_legacy_era5_target
        report["era5_target"] = _ingest_daily_stack(
            region=region,
            tif_paths=era5_target_tifs,
            var_names=("era5_sm_surf", "era5_sm_shal", "era5_sm_root"),
            zarr_path=target_zarr,
            bound_kinds={"era5_sm_surf": "sm_era5", "era5_sm_shal": "sm_era5", "era5_sm_root": "sm_era5"},
            strict_completeness=strict_completeness,
            max_all_nan_days=max_all_nan_days,
            allowed_missing_dates=allowed_missing_dates,
            require_explicit_nodata=not legacy_target,
            schema_version="legacy_era5_target_v1" if legacy_target else PREPROCESS_SCHEMA_VERSION,
        )

    era5_met_tifs = sorted(src.glob(f"era5_met_{region}_*.tif"))
    if era5_met_tifs or not skip_missing:
        met_req = (
            ("met_tp", "met_t2m", "met_d2m", "met_ssrd")
            if allow_legacy_schema
            else ("met_tp", "met_t2m", "met_d2m", "met_ssrd", "met_ssr")
        )
        met_opt = ("met_ssr",) if allow_legacy_schema else ()
        report["era5_met"] = _ingest_daily_stack(
            region=region,
            tif_paths=era5_met_tifs,
            var_names=met_req,
            optional_var_names=met_opt,
            zarr_path=out / "met_era5_daily.zarr",
            bound_kinds={
                "met_tp": "tp",
                "met_t2m": "t2m",
                "met_d2m": "d2m",
                "met_ssrd": "ssrd",
                "met_ssr": "ssr",
            },
            strict_completeness=strict_completeness,
            max_all_nan_days=max_all_nan_days,
            allowed_missing_dates=allowed_missing_dates,
            require_explicit_nodata=not allow_legacy_schema,
            schema_version="legacy_v1" if allow_legacy_schema else PREPROCESS_SCHEMA_VERSION,
        )

    if ingest_smapl4:
        report["smapl4"] = _ingest_daily_stack(
            region=region,
            tif_paths=smapl4_tifs,
            var_names=("smapl4_sm_surf", "smapl4_sm_root"),
            zarr_path=target_zarr,
            bound_kinds={"smapl4_sm_surf": "sm_smapl4", "smapl4_sm_root": "sm_smapl4"},
            strict_completeness=strict_completeness,
            max_all_nan_days=max_all_nan_days,
            allowed_missing_dates=allowed_missing_dates,
            require_explicit_nodata=not allow_legacy_schema,
            schema_version="legacy_v1" if allow_legacy_schema else PREPROCESS_SCHEMA_VERSION,
            extra_group_attrs={"smapl4_source": "gee_area_weighted"},
            extra_var_attrs={"source": "gee_smapl4_area_weighted"},
            arrays_to_delete=("smapl4_root_gt090_flag",),
        )
    elif smapl4_tifs:
        print(
            f"[run_ingest] Found {len(smapl4_tifs)} GEE SMAP L4 GeoTIFF(s) in {src}, intentionally skipped "
            "(smapl4_source='none' protects native 4x4 SMAP L4; pass --smapl4-source gee to ingest GEE Option B)."
        )
    else:
        print(
            "[run_ingest] SMAP L4 GeoTIFFs skipped (smapl4_source='none'; "
            "use smap_l4_native for Option A native 4x4 or pass --smapl4-source gee for Option B)."
        )

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest GEE GeoTIFFs into standardized Zarr stores.")
    parser.add_argument("--region", required=True, choices=list(REGIONS))
    parser.add_argument("--src-dir", type=Path, default=None)
    parser.add_argument("--skip-missing", action="store_true", help="Skip missing required product groups.")
    parser.add_argument(
        "--smapl4-source",
        choices=["none", "gee"],
        default="none",
        help="Whether to ingest GEE SMAP L4 Option B GeoTIFFs (default: 'none' to protect native 4x4 SMAP L4).",
    )
    parser.add_argument(
        "--require-smapl4",
        action="store_true",
        help="Alias for --smapl4-source gee (requires GEE SMAP L4 GeoTIFFs).",
    )
    parser.add_argument(
        "--force-smapl4-source-switch",
        action="store_true",
        help="Allow replacing SMAP L4 data from a different or unknown source with GEE data.",
    )
    parser.add_argument(
        "--allow-partial-years",
        action="store_true",
        help="Disable strict 8-file / 2,923-day completeness checks (for debugging subsets only).",
    )
    parser.add_argument(
        "--allow-legacy-schema",
        action="store_true",
        help="Allow legacy 7-band static, 4-band met, and implicit NoData GeoTIFFs (NOT for formal experiments).",
    )
    parser.add_argument(
        "--allow-legacy-era5-target",
        action="store_true",
        help="Conditionally allow reusing verified legacy Float32-NaN era5_target files while keeping static/met strict.",
    )
    parser.add_argument(
        "--max-all-nan-days",
        type=int,
        default=0,
        help="Maximum unexpected whole-day all-NaN slices allowed across ingested dates (default: 0; negative disables).",
    )
    args = parser.parse_args()
    run_ingest(
        args.region,
        src_dir=args.src_dir,
        skip_missing=args.skip_missing,
        require_smapl4=args.require_smapl4,
        smapl4_source=args.smapl4_source,
        force_smapl4_source_switch=args.force_smapl4_source_switch,
        strict_completeness=not args.allow_partial_years,
        allow_legacy_schema=args.allow_legacy_schema,
        allow_legacy_era5_target=args.allow_legacy_era5_target,
        max_all_nan_days=args.max_all_nan_days,
    )


if __name__ == "__main__":
    main()
