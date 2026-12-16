"""Native NASA NSIDC SPL4SMGP v8 (9 km EASE-Grid 2.0) end-to-end verification, subsetting, and 4x4 Zarr ingestion.

Implements Option A from the audit review:
  - Verifies exact 4x4 nesting of native 9 km (1624 x 3856, real HDF5 step 9008.055664 m) inside 36 km (406 x 964)
  - Validates all 8 canonical 3-hourly UTC timestamps (`013000` .. `223000`) per UTC calendar day
  - Applies per-3h QC within `[0.0, 1.0]` BEFORE daily averaging (preserves observed >0.90 outputs and logs gt090 flags)
  - Enforces per-pixel 8-step completeness independently for `sm_surface` and `sm_rootzone`
  - Computes exact 4x4 block land mean with INDEPENDENT >= 50% (8/16) valid coverage masks per layer
  - Supports both full global HDF5 granules and regional OPeNDAP/Harmony subsetted NetCDF4/HDF5 files
  - Atomically ingests `smapl4_sm_surf`, `smapl4_sm_root`, and `smapl4_root_gt090_flag` into `target_daily.zarr`

Usage:
    # Dry-run OPeNDAP regional subset discovery
    python -m src.data.smap_l4_native download --region r1_us --start 2023-07-15 --end 2023-07-15 --dry-run

    # Ingest local native HDF5 / OPeNDAP-subsetted granules into target_daily.zarr
    python -m src.data.smap_l4_native ingest --region r1_us --src-dir data/raw/smap_l4_v8
"""

from __future__ import annotations

import argparse
import os
import re
import urllib.parse
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from configs.constants import (
    DATE_END,
    DATE_START,
    GRID_CELL_M,
    GRID_NCOLS,
    GRID_NROWS,
    GRID_X0_M,
    GRID_Y0_M,
    LAND_FRAC_MIN,
    PREPROCESS_SCHEMA_VERSION,
    REGIONS,
    SM_MAX_VALID_SMAPL4,
    SM_MIN_VALID,
)
from configs.paths import RAW_SOURCE_DIRS, processed_region_dir
from src.data.ingest_gee import (
    _atomic_update_zarr,
    _check_smapl4_source_conflict,
    _target_daily_lock,
)
from src.utils.io_zarr import check_physical_bounds
from src.utils.time_utils import date_range

SMAPL4_EXPECTED_UTC_TIMESTAMPS: tuple[str, ...] = (
    "013000",
    "043000",
    "073000",
    "103000",
    "133000",
    "163000",
    "193000",
    "223000",
)
SMAPL4_9KM_NROWS: int = GRID_NROWS * 4  # 1624
SMAPL4_9KM_NCOLS: int = GRID_NCOLS * 4  # 3856
SMAPL4_9KM_CELL_M: float = GRID_CELL_M / 4.0  # 9008.055210146 m (real HDF5 float32 step: 9008.055664 m)
_GRANULE_TS_RE = re.compile(r"(\d{8})T(\d{6})")


@dataclass(frozen=True)
class Region9kmSlice:
    region_id: str
    rows: tuple[int, int]
    cols: tuple[int, int]
    shape: tuple[int, int]


def region_9km_slice(region: str) -> Region9kmSlice:
    """Return exact 4x-nested 9 km row/col slice corresponding to the 36 km region canvas."""
    spec = REGIONS[region]
    r0, r1 = spec.canvas_rows[0] * 4, spec.canvas_rows[1] * 4
    c0, c1 = spec.canvas_cols[0] * 4, spec.canvas_cols[1] * 4
    return Region9kmSlice(
        region_id=region,
        rows=(r0, r1),
        cols=(c0, c1),
        shape=(r1 - r0, c1 - c0),
    )


def verify_smapl4_9km_nesting(x_1d, y_1d, *, tol_m: float = 1.0) -> None:
    """Assert native global SPL4SMGP x/y coordinate arrays nest strictly 4x4 inside EASE-Grid 2.0 36 km."""
    import numpy as np

    x = np.asarray(x_1d, dtype=np.float64)
    y = np.asarray(y_1d, dtype=np.float64)
    if x.shape != (SMAPL4_9KM_NCOLS,) or y.shape != (SMAPL4_9KM_NROWS,):
        raise ValueError(
            f"Unexpected 9 km coordinate shapes: y={y.shape}, x={x.shape}; "
            f"expected ({SMAPL4_9KM_NROWS},) and ({SMAPL4_9KM_NCOLS},)"
        )

    dx_err = float(np.max(np.abs(np.diff(x) - SMAPL4_9KM_CELL_M)))
    dy_err = float(np.max(np.abs(np.diff(y) + SMAPL4_9KM_CELL_M)))
    if dx_err > tol_m or dy_err > tol_m:
        raise ValueError(
            f"9 km grid spacing mismatch vs GRID_CELL_M/4 ({SMAPL4_9KM_CELL_M:.6f} m): "
            f"dx_err={dx_err:.4f} m, dy_err={dy_err:.4f} m"
        )

    x_4x = x.reshape(GRID_NCOLS, 4).mean(axis=1)
    y_4x = y.reshape(GRID_NROWS, 4).mean(axis=1)
    exp_x36 = GRID_X0_M + (np.arange(GRID_NCOLS, dtype=np.float64) + 0.5) * GRID_CELL_M
    exp_y36 = GRID_Y0_M - (np.arange(GRID_NROWS, dtype=np.float64) + 0.5) * GRID_CELL_M
    cx_err = float(np.max(np.abs(x_4x - exp_x36)))
    cy_err = float(np.max(np.abs(y_4x - exp_y36)))
    if cx_err > tol_m or cy_err > tol_m:
        raise ValueError(
            f"4x4 center nesting mismatch vs 36 km grid: cx_err={cx_err:.4f} m, cy_err={cy_err:.4f} m"
        )


def verify_smapl4_regional_nesting(x_1d, y_1d, region: str, *, tol_m: float = 1.0) -> None:
    """Assert cropped regional 9 km x/y coordinates match exact 4x4 nesting for `region`."""
    import numpy as np

    sl = region_9km_slice(region)
    r0, r1 = sl.rows
    c0, c1 = sl.cols
    x = np.asarray(x_1d, dtype=np.float64)
    y = np.asarray(y_1d, dtype=np.float64)
    if (y.shape[0], x.shape[0]) != sl.shape:
        raise ValueError(
            f"Regional 9 km coordinate shape {(y.shape[0], x.shape[0])} != expected {sl.shape} for {region}"
        )

    spec = REGIONS[region]
    exp_x36 = GRID_X0_M + (np.arange(spec.canvas_cols[0], spec.canvas_cols[1], dtype=np.float64) + 0.5) * GRID_CELL_M
    exp_y36 = GRID_Y0_M - (np.arange(spec.canvas_rows[0], spec.canvas_rows[1], dtype=np.float64) + 0.5) * GRID_CELL_M
    x_4x = x.reshape(spec.canvas_shape[1], 4).mean(axis=1)
    y_4x = y.reshape(spec.canvas_shape[0], 4).mean(axis=1)
    cx_err = float(np.max(np.abs(x_4x - exp_x36)))
    cy_err = float(np.max(np.abs(y_4x - exp_y36)))
    if cx_err > tol_m or cy_err > tol_m:
        raise ValueError(
            f"Regional 4x4 center nesting mismatch for {region}: cx_err={cx_err:.4f} m, cy_err={cy_err:.4f} m"
        )


def validate_daily_timestamps(timestamps_hhmmss: list[str] | tuple[str, ...]) -> None:
    """Assert a UTC day contains exactly the 8 unique canonical 3-hourly SMAP L4 timestamps."""
    obs = tuple(sorted(timestamps_hhmmss))
    if obs != SMAPL4_EXPECTED_UTC_TIMESTAMPS:
        raise ValueError(
            f"Incomplete or non-canonical SMAP L4 3-hourly timestamps: {obs} != {SMAPL4_EXPECTED_UTC_TIMESTAMPS}"
        )


def parse_smapl4_filename_datetime(path: Path | str) -> tuple[str, str]:
    """Extract (YYYYMMDD, HHMMSS) UTC timestamp from a SPL4SMGP granule filename."""
    name = Path(path).name
    m = _GRANULE_TS_RE.search(name)
    if not m:
        raise ValueError(f"Cannot parse YYYYMMDDTHHMMSS timestamp from filename: {name!r}")
    return m.group(1), m.group(2)


def group_granules_by_utc_date(paths: list[Path]) -> dict[str, list[tuple[str, Path]]]:
    """Group SPL4SMGP granule paths by UTC calendar date (`YYYYMMDD`), rejecting duplicate timestamps."""
    grouped: dict[str, dict[str, Path]] = defaultdict(dict)
    for p in sorted(paths):
        ymd, hms = parse_smapl4_filename_datetime(p)
        if hms in grouped[ymd]:
            raise ValueError(
                f"Duplicate SMAP L4 timestamp {ymd}T{hms}: {grouped[ymd][hms].name} vs {p.name}"
            )
        grouped[ymd][hms] = p
    return {ymd: sorted(ts_map.items()) for ymd, ts_map in sorted(grouped.items())}


def _open_hdf5_dataset(h5_file: Any, candidates: tuple[str, ...]):
    for key in candidates:
        if key in h5_file:
            return h5_file[key]
    raise KeyError(f"None of expected HDF5 paths {candidates} found in {h5_file.filename}")


def read_smapl4_granule_slice(
    h5_path: Path,
    region: str,
    *,
    verify_nesting: bool = True,
    tol_m: float = 1.0,
) -> tuple[object, object]:
    """Read regional 9 km (sm_surface, sm_rootzone) float32 arrays from a global or pre-cropped HDF5/NC4 file."""
    import h5py
    import numpy as np

    sl = region_9km_slice(region)
    r0, r1 = sl.rows
    c0, c1 = sl.cols

    with h5py.File(h5_path, "r") as f:
        ds_s = _open_hdf5_dataset(
            f, ("Geophysical_Data/sm_surface", "Geophysical_Data_sm_surface", "sm_surface")
        )
        ds_r = _open_hdf5_dataset(
            f, ("Geophysical_Data/sm_rootzone", "Geophysical_Data_sm_rootzone", "sm_rootzone")
        )
        fill_s = float(np.asarray(ds_s.attrs.get("_FillValue", -9999.0)).flat[0])
        fill_r = float(np.asarray(ds_r.attrs.get("_FillValue", -9999.0)).flat[0])

        shape = tuple(ds_s.shape)
        if shape == (SMAPL4_9KM_NROWS, SMAPL4_9KM_NCOLS):
            if verify_nesting:
                verify_smapl4_9km_nesting(f["x"][:], f["y"][:], tol_m=tol_m)
            s_arr = np.asarray(ds_s[r0:r1, c0:c1], dtype=np.float32)
            r_arr = np.asarray(ds_r[r0:r1, c0:c1], dtype=np.float32)
        elif shape == sl.shape:
            if verify_nesting:
                verify_smapl4_regional_nesting(f["x"][:], f["y"][:], region, tol_m=tol_m)
            s_arr = np.asarray(ds_s[:, :], dtype=np.float32)
            r_arr = np.asarray(ds_r[:, :], dtype=np.float32)
        else:
            raise ValueError(
                f"{h5_path.name}: unexpected shape {shape}; expected global "
                f"{(SMAPL4_9KM_NROWS, SMAPL4_9KM_NCOLS)} or regional {sl.shape} for {region}"
            )

    s_arr = np.where((s_arr == np.float32(fill_s)) | ~np.isfinite(s_arr), np.nan, s_arr)
    r_arr = np.where((r_arr == np.float32(fill_r)) | ~np.isfinite(r_arr), np.nan, r_arr)
    return s_arr, r_arr


def _aggregate_layer_4x4(
    stack_8step,
    *,
    min_valid_steps: int,
    min_valid_frac: float,
    lo: float,
    hi: float,
):
    import numpy as np

    arr = np.asarray(stack_8step, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] != 8:
        raise ValueError(f"Expected 8-step stack (8, H9, W9), got {arr.shape}")
    _, h9, w9 = arr.shape
    if h9 % 4 != 0 or w9 % 4 != 0:
        raise ValueError(f"9 km spatial dimensions ({h9}, {w9}) must be multiples of 4")

    # 1. Per-3h QC before daily averaging
    valid_3h = np.isfinite(arr) & (arr >= lo) & (arr <= hi)
    step_count = valid_3h.sum(axis=0)
    daily_sum = np.where(valid_3h, arr, 0.0).sum(axis=0)

    daily_ok = step_count >= min_valid_steps
    daily_9km = np.full((h9, w9), np.nan, dtype=np.float64)
    daily_9km[daily_ok] = daily_sum[daily_ok] / step_count[daily_ok]

    # 2. Exact 4x4 block aggregation with independent valid subpixel coverage check
    h36, w36 = h9 // 4, w9 // 4
    blocks = daily_9km.reshape(h36, 4, w36, 4)
    blocks_ok = np.isfinite(blocks)
    n_valid_sub = blocks_ok.sum(axis=(1, 3))
    valid_frac = n_valid_sub / 16.0

    block_sum = np.where(blocks_ok, blocks, 0.0).sum(axis=(1, 3))
    out = np.full((h36, w36), np.nan, dtype=np.float32)
    keep = valid_frac >= min_valid_frac - 1e-12
    out[keep] = (block_sum[keep] / n_valid_sub[keep]).astype(np.float32)

    # Track whether any valid 3-hourly 9km value (in an 8-step complete pixel) inside a kept 36km block exceeded 0.90
    gt090_9km = (valid_3h & (arr > 0.90)).any(axis=0) & daily_ok
    has_gt090 = gt090_9km.reshape(h36, 4, w36, 4).any(axis=(1, 3)) & keep
    return out, valid_frac.astype(np.float32), has_gt090.astype(np.uint8)


def aggregate_smapl4_day_4x4(
    surf_8step,
    root_8step,
    *,
    timestamps_hhmmss: list[str] | tuple[str, ...] | None = None,
    min_valid_steps: int = 8,
    min_valid_frac: float = LAND_FRAC_MIN,
    sm_bounds: tuple[float, float] = (SM_MIN_VALID, SM_MAX_VALID_SMAPL4),
) -> tuple[object, object]:
    """Aggregate one UTC day of 8 x 3h 9 km SMAP L4 surface & rootzone fields to 36 km independently."""
    if timestamps_hhmmss is not None:
        validate_daily_timestamps(timestamps_hhmmss)

    lo, hi = sm_bounds
    surf_36, _, _ = _aggregate_layer_4x4(
        surf_8step, min_valid_steps=min_valid_steps, min_valid_frac=min_valid_frac, lo=lo, hi=hi
    )
    root_36, _, _ = _aggregate_layer_4x4(
        root_8step, min_valid_steps=min_valid_steps, min_valid_frac=min_valid_frac, lo=lo, hi=hi
    )
    return surf_36, root_36


def aggregate_smapl4_day_4x4_with_flags(
    surf_8step,
    root_8step,
    *,
    timestamps_hhmmss: list[str] | tuple[str, ...] | None = None,
    min_valid_steps: int = 8,
    min_valid_frac: float = LAND_FRAC_MIN,
    sm_bounds: tuple[float, float] = (SM_MIN_VALID, SM_MAX_VALID_SMAPL4),
) -> tuple[object, object, object, object]:
    """Same as `aggregate_smapl4_day_4x4`, also returning uint8 `(surf_gt090_flag, root_gt090_flag)` masks."""
    if timestamps_hhmmss is not None:
        validate_daily_timestamps(timestamps_hhmmss)
    lo, hi = sm_bounds
    surf_36, _, surf_gt090 = _aggregate_layer_4x4(
        surf_8step, min_valid_steps=min_valid_steps, min_valid_frac=min_valid_frac, lo=lo, hi=hi
    )
    root_36, _, root_gt090 = _aggregate_layer_4x4(
        root_8step, min_valid_steps=min_valid_steps, min_valid_frac=min_valid_frac, lo=lo, hi=hi
    )
    return surf_36, root_36, surf_gt090, root_gt090


def build_opendap_subset_url(opendap_granule_url: str, region: str) -> str:
    """Build NASA OPeNDAP DAP4 NetCDF4 subset URL fetching only regional x, y, sm_surface, sm_rootzone."""
    sl = region_9km_slice(region)
    r0, r1_incl = sl.rows[0], sl.rows[1] - 1
    c0, c1_incl = sl.cols[0], sl.cols[1] - 1
    ce = (
        f"/x[{c0}:{c1_incl}];"
        f"/y[{r0}:{r1_incl}];"
        f"/Geophysical_Data/sm_surface[{r0}:{r1_incl}][{c0}:{c1_incl}];"
        f"/Geophysical_Data/sm_rootzone[{r0}:{r1_incl}][{c0}:{c1_incl}]"
    )
    base = opendap_granule_url.rstrip("/")
    return f"{base}.dap.nc4?dap4.ce={urllib.parse.quote(ce, safe='/:[];')}"


def _sync_system_proxies() -> None:
    proxies = urllib.request.getproxies()
    if "http" in proxies:
        os.environ.setdefault("HTTP_PROXY", proxies["http"])
    if "https" in proxies:
        os.environ.setdefault("HTTPS_PROXY", proxies["https"])


def download_smapl4_subset_earthdata(
    region: str,
    start_date: str = DATE_START,
    end_date: str = DATE_END,
    out_dir: Path | None = None,
    *,
    mode: str = "opendap_dap4",
    dry_run: bool = False,
) -> list[Path]:
    """Download native SPL4SMGP v008 granules (regional OPeNDAP DAP4 subsets or full raw HDF5)."""
    if mode not in ("opendap_dap4", "raw_h5"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'opendap_dap4' or 'raw_h5'")

    import earthaccess
    from dotenv import load_dotenv

    load_dotenv(override=False)
    _sync_system_proxies()

    target_dir = Path(out_dir or (RAW_SOURCE_DIRS["smap_l4_v8"] / region))
    target_dir.mkdir(parents=True, exist_ok=True)

    auth = earthaccess.login(strategy="environment")
    if not auth.authenticated:
        raise RuntimeError("Earthdata authentication failed; check EARTHDATA_TOKEN or EARTHDATA_USERNAME/PASSWORD.")

    from datetime import date, timedelta

    d_start = date.fromisoformat(start_date)
    d_end = date.fromisoformat(end_date)
    session = earthaccess.get_requests_https_session() if mode == "opendap_dap4" else None
    saved: list[Path] = []
    chunk_days = 90
    cur = d_start
    while cur <= d_end:
        chunk_end = min(cur + timedelta(days=chunk_days - 1), d_end)
        granules = earthaccess.search_data(
            short_name="SPL4SMGP",
            version="008",
            temporal=(f"{cur.isoformat()}T01:00:00Z", f"{chunk_end.isoformat()}T23:00:00Z"),
        )
        print(
            f"[smap_l4_native] Found {len(granules)} SPL4SMGP v008 granules for "
            f"{cur.isoformat()}..{chunk_end.isoformat()}"
        )
        cur = chunk_end + timedelta(days=1)
        if not granules:
            continue

        if mode == "raw_h5":
            if dry_run:
                continue
            downloaded = earthaccess.download(granules, local_path=str(target_dir))
            saved.extend(Path(p) for p in downloaded)
            continue

        # OPeNDAP DAP4 regional 2-variable subsetting (~0.5 MiB/granule vs ~143 MiB raw HDF5)
        assert session is not None
        import time

        import requests

        for g in granules:
            opendap_links = [
                lk["URL"]
                for lk in g.get("umm", {}).get("RelatedUrls", [])
                if "opendap.earthdata.nasa.gov" in lk.get("URL", "")
            ]
            if not opendap_links:
                raise ValueError(f"Missing OPeNDAP URL on granule: {g.get('meta', {}).get('native-id')}")
            sub_url = build_opendap_subset_url(opendap_links[0], region)
            title = Path(urllib.parse.urlparse(opendap_links[0]).path).name
            dest = target_dir / f"{title}.{region}.nc4"
            if dry_run:
                if len(saved) < 3:
                    print(f"[dry-run OPeNDAP] {dest.name} <- {sub_url}")
                saved.append(dest)
                continue
            if dest.is_file() and dest.stat().st_size > 0:
                saved.append(dest)
                continue
            tmp = dest.with_suffix(".nc4.part")
            max_retries = 6
            for attempt in range(1, max_retries + 1):
                try:
                    with session.get(sub_url, stream=True, timeout=120) as resp:
                        if resp.status_code in (401, 403) and attempt < max_retries:
                            earthaccess.login(strategy="environment")
                            session = earthaccess.get_requests_https_session()
                            raise requests.HTTPError(f"HTTP {resp.status_code}, refreshed session", response=resp)
                        resp.raise_for_status()
                        with open(tmp, "wb") as fp:
                            for chunk in resp.iter_content(chunk_size=1 << 16):
                                if chunk:
                                    fp.write(chunk)
                    os.replace(tmp, dest)
                    break
                except (requests.RequestException, OSError) as exc:
                    if tmp.exists():
                        tmp.unlink(missing_ok=True)
                    if attempt == max_retries:
                        raise
                    wait_s = min(60, 2**attempt)
                    print(
                        f"[smap_l4_native] Retry {attempt}/{max_retries - 1} for {dest.name} "
                        f"after {type(exc).__name__}: sleeping {wait_s}s"
                    )
                    time.sleep(wait_s)
            saved.append(dest)
    return saved


def ingest_smapl4_native_dir(
    region: str,
    src_dir: Path,
    out_dir: Path | None = None,
    *,
    strict_completeness: bool = True,
    max_all_nan_days: int = 0,
    allowed_missing_dates: set[str] | None = None,
    force_smapl4_source_switch: bool = False,
) -> dict[str, Any]:
    """Aggregate native 9 km SPL4SMGP v008 files (HDF5 or regional NC4) into `target_daily.zarr` atomically."""
    import numpy as np

    src_dir = Path(src_dir)
    out_dir = Path(out_dir or processed_region_dir(region))
    out_dir.mkdir(parents=True, exist_ok=True)
    zarr_path = out_dir / "target_daily.zarr"
    lock = _target_daily_lock(zarr_path)
    source = "native_nsidc_4x4"
    with lock:
        _check_smapl4_source_conflict(zarr_path, source, force_switch=force_smapl4_source_switch)

    files = sorted(list(src_dir.rglob("*.h5")) + list(src_dir.rglob("*.nc4")))
    if not files:
        raise FileNotFoundError(f"No native SPL4SMGP .h5/.nc4 files found under {src_dir}")

    grouped = group_granules_by_utc_date(files)
    all_dates = date_range(DATE_START, DATE_END)
    date_to_idx = {d.strftime("%Y%m%d"): i for i, d in enumerate(all_dates)}
    n_days = len(all_dates)
    h_c, w_c = REGIONS[region].canvas_shape

    if strict_completeness:
        missing_days = sorted(set(date_to_idx) - set(grouped))
        if missing_days:
            raise ValueError(
                f"SMAP L4 native missing {len(missing_days)}/{n_days} UTC dates (first 10: {missing_days[:10]})"
            )

    surf_out = np.full((n_days, h_c, w_c), np.nan, dtype=np.float32)
    root_out = np.full((n_days, h_c, w_c), np.nan, dtype=np.float32)
    root_gt090_flag = np.zeros((n_days, h_c, w_c), dtype=np.uint8)
    surf_gt090_count = 0
    processed_dates: list[str] = []

    for ymd, day_items in grouped.items():
        if ymd not in date_to_idx:
            continue
        timestamps = [hms for hms, _ in day_items]
        validate_daily_timestamps(timestamps)
        surf_steps = []
        root_steps = []
        for _, path in day_items:
            s_arr, r_arr = read_smapl4_granule_slice(path, region, verify_nesting=True)
            surf_steps.append(s_arr)
            root_steps.append(r_arr)

        s36, r36, s_gt090, r_gt090 = aggregate_smapl4_day_4x4_with_flags(
            np.stack(surf_steps, axis=0),
            np.stack(root_steps, axis=0),
            timestamps_hhmmss=timestamps,
        )
        idx = date_to_idx[ymd]
        surf_out[idx] = s36
        root_out[idx] = r36
        surf_gt090_count += int(s_gt090.sum())
        root_gt090_flag[idx] = r_gt090
        processed_dates.append(ymd)

    if not processed_dates:
        raise ValueError(f"No SPL4SMGP granules matched [{DATE_START}, {DATE_END}] under {src_dir}")

    check_physical_bounds("sm_smapl4", surf_out, allow_all_nan=False)
    check_physical_bounds("sm_smapl4", root_out, allow_all_nan=False)

    allow_set = {
        f"{d[:4]}-{d[4:6]}-{d[6:8]}" if len(d) == 8 and d.isdigit() else d
        for d in (allowed_missing_dates or set())
    }
    read_indices = (
        range(n_days)
        if strict_completeness
        else sorted(date_to_idx[ymd] for ymd in processed_dates)
    )
    diags: dict[str, dict[str, Any]] = {}
    root_gt090_count = int(root_gt090_flag.sum())
    for var, arr, count in (
        ("smapl4_sm_surf", surf_out, surf_gt090_count),
        ("smapl4_sm_root", root_out, root_gt090_count),
    ):
        day_has_finite = np.isfinite(arr).any(axis=(1, 2))
        all_nan_dates = [all_dates[i].isoformat() for i in read_indices if not day_has_finite[i]]
        unexpected = [d for d in all_nan_dates if d not in allow_set]
        if max_all_nan_days >= 0 and len(unexpected) > max_all_nan_days:
            raise ValueError(
                f"{var}: found {len(unexpected)} unexpected whole-day all-NaN slices "
                f"(max_all_nan_days={max_all_nan_days}, first 10: {unexpected[:10]})"
            )
        gt090_px = int((np.isfinite(arr) & (arr > 0.90)).sum())
        diags[var] = {
            "source": "native_nsidc_spl4smgp_v008_exact_4x4",
            "preprocess_schema_version": PREPROCESS_SCHEMA_VERSION,
            "n_unique_dates_read": len(processed_dates),
            "n_all_nan_days_read": len(all_nan_dates),
            "n_36km_px_gt090": gt090_px,
            "n_36km_blocks_any_3h_gt090": count,
            "finite_fraction": round(float(np.isfinite(arr).mean()), 6),
        }

    payload: dict[str, tuple[Any, str | None, dict[str, Any] | None]] = {
        "date": ([d.isoformat() for d in all_dates], "U10", None),
        "smapl4_sm_surf": (surf_out, "float32", diags["smapl4_sm_surf"]),
        "smapl4_sm_root": (root_out, "float32", diags["smapl4_sm_root"]),
        "smapl4_root_gt090_flag": (
            root_gt090_flag,
            "uint8",
            {
                "description": (
                    "1 where any valid 3-hourly 9km subpixel value in the 4x4 block exceeded 0.90 m3/m3 "
                    "(HDF5 valid_max)"
                )
            },
        ),
    }
    # Aggregation runs outside the lock. Another writer may have committed since preflight.
    with lock:
        _check_smapl4_source_conflict(zarr_path, source, force_switch=force_smapl4_source_switch)
        _atomic_update_zarr(
            zarr_path,
            payload,
            preserve_existing=True,
            group_attrs={
                "region": region,
                "smapl4_source": source,
                "preprocess_schema_version": PREPROCESS_SCHEMA_VERSION,
            },
        )
    print(
        f"[smap_l4_native] Wrote smapl4_sm_surf/root ({len(processed_dates)} days) to {zarr_path} "
        f"| blocks with 3h peaks >0.90: surface={surf_gt090_count}, root={root_gt090_count}"
    )
    return {"zarr_path": str(zarr_path), "n_days_processed": len(processed_dates), "vars": diags}


def main() -> None:
    parser = argparse.ArgumentParser(description="Native NSIDC SPL4SMGP v008 download & exact 4x4 Zarr ingestion.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_dl = sub.add_parser("download", help="Download regional OPeNDAP subsets or full raw HDF5 granules.")
    p_dl.add_argument("--region", required=True, choices=list(REGIONS))
    p_dl.add_argument("--start", default=DATE_START)
    p_dl.add_argument("--end", default=DATE_END)
    p_dl.add_argument("--out-dir", type=Path, default=None)
    p_dl.add_argument("--mode", choices=["opendap_dap4", "raw_h5"], default="opendap_dap4")
    p_dl.add_argument("--dry-run", action="store_true")

    p_in = sub.add_parser("ingest", help="Aggregate local native SPL4SMGP files into target_daily.zarr.")
    p_in.add_argument("--region", required=True, choices=list(REGIONS))
    p_in.add_argument("--src-dir", type=Path, required=True)
    p_in.add_argument("--out-dir", type=Path, default=None)
    p_in.add_argument("--allow-partial-days", action="store_true")
    p_in.add_argument("--max-all-nan-days", type=int, default=0)
    p_in.add_argument(
        "--force-smapl4-source-switch",
        action="store_true",
        help="Allow replacing SMAP L4 data from a different or unknown source with native 4x4.",
    )

    args = parser.parse_args()
    if args.cmd == "download":
        download_smapl4_subset_earthdata(
            args.region,
            start_date=args.start,
            end_date=args.end,
            out_dir=args.out_dir,
            mode=args.mode,
            dry_run=args.dry_run,
        )
    else:
        ingest_smapl4_native_dir(
            args.region,
            args.src_dir,
            out_dir=args.out_dir,
            strict_completeness=not args.allow_partial_days,
            max_all_nan_days=args.max_all_nan_days,
            force_smapl4_source_switch=args.force_smapl4_source_switch,
        )


if __name__ == "__main__":
    main()
