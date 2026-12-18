"""Ingest GEE-exported NOAA/GFS0P25 Stage-3 NWP GeoTIFFs into standardized 4D Zarr stores.

Expects GEE exports produced by `scripts/gee/cygnss_04_nwp_gfs.js` in
`data/raw/gee_exports/cygnss_36km_{region}/` (or `--src-dir`):
  - nwp_gfs_{region}_{year_tag}_{lead_pair_tag}.tif (40 files = 8 years x 5 lead pairs)
  - Band descriptions: `yyyyMMdd__l{01..10}__{nwp_tp|nwp_t2m|nwp_d2m|nwp_ssrd}`

Outputs `data/processed/{region}/nwp_daily.zarr` via low-memory chunked atomic staging:
  - `init_date` : (2923,) U10 (`2018-08-01` .. `2026-08-01`, 12:00 UTC cycles)
  - `lead`      : (10,)   int32 (`1..10`, covering full UTC calendar days `[t0+1 .. t0+10]`)
  - `nwp_tp`    : (2923, 10, H_canvas, W_canvas) float32 (mm/day, chunks=(32, 1, H, W))
  - `nwp_t2m`   : (2923, 10, H_canvas, W_canvas) float32 (K)
  - `nwp_d2m`   : (2923, 10, H_canvas, W_canvas) float32 (K, Magnus from T2m+RH2m)
  - `nwp_ssrd`  : (2923, 10, H_canvas, W_canvas) float32 (W/m^2, locks `rad_mode="ssrd"`)

Usage:
    python -m src.data.ingest_nwp_gee --region r1_us
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import uuid
from pathlib import Path
from typing import Any

from configs.constants import (
    DATE_END,
    DATE_START,
    GEE_EXPECTED_YEAR_CHUNKS,
    LEADS_S23,
    NWP_FUT_MAX_STEP_H,
    NWP_INIT_UTC_HOUR,
    PREPROCESS_SCHEMA_VERSION,
    REGIONS,
    ZARR_TIME_CHUNK,
)
from configs.paths import gee_region_dir, processed_region_dir
from src.data.ingest_gee import (
    _read_band_as_float32_nan,
    _verify_raster_alignment,
)
from src.utils.io_zarr import (
    check_physical_bounds,
    default_compressor,
    open_zarr_group,
    write_zarr_array,
)
from src.utils.time_utils import date_range

NWP_GEE_VARS: tuple[str, ...] = ("nwp_tp", "nwp_t2m", "nwp_d2m", "nwp_ssrd")
NWP_GEE_BOUND_KINDS: dict[str, str] = {
    "nwp_tp": "tp_nwp",
    "nwp_t2m": "t2m",
    "nwp_d2m": "d2m",
    "nwp_ssrd": "ssrd",
}
NWP_GEE_LEAD_PAIRS: tuple[tuple[int, int], ...] = (
    (1, 2),
    (3, 4),
    (5, 6),
    (7, 8),
    (9, 10),
)
NWP_GEE_EXPECTED_FILES: int = GEE_EXPECTED_YEAR_CHUNKS * len(NWP_GEE_LEAD_PAIRS)  # 40

_NWP_BAND_RE = re.compile(r"^(\d{8})__l(0[1-9]|10)__(nwp_(?:tp|t2m|d2m|ssrd))$")


def parse_nwp_band_desc(desc: str | None) -> tuple[str, int, str]:
    """Parse canonical GEE NWP band name `yyyyMMdd__l{01..10}__{var}` -> `(ymd, lead_int, var)`."""
    if not desc:
        raise ValueError(f"Empty/missing NWP GeoTIFF band description: {desc!r}")
    m = _NWP_BAND_RE.match(str(desc).strip())
    if not m:
        raise ValueError(
            f"Malformed NWP band description {desc!r}; "
            f"expected 'yyyyMMdd__l{{01..10}}__{{var}}' with var in {NWP_GEE_VARS}"
        )
    ymd, lead_s, var = m.group(1), m.group(2), m.group(3)
    return ymd, int(lead_s), var


def magnus_dewpoint_k(t2m_c: Any, rh_pct: Any):
    """Reference Alduchov & Eskridge (1996) Magnus dewpoint formula matching `cygnss_04_nwp_gfs.js`."""
    import numpy as np

    t_c = np.asarray(t2m_c, dtype=np.float64)
    rh = np.clip(np.asarray(rh_pct, dtype=np.float64), 0.1, 100.0)
    a = 17.625
    b = 243.04
    gamma = np.log(rh / 100.0) + (a * t_c) / (b + t_c)
    td_c = (b * gamma) / (a - gamma)
    t2m_k = t_c + 273.15
    d2m_k = np.minimum(td_c + 273.15, t2m_k)
    return d2m_k


def _normalize_date_set(dates: set[str] | None) -> set[str]:
    if not dates:
        return set()
    out: set[str] = set()
    for raw in dates:
        s = raw.strip()
        if not s:
            continue
        if len(s) == 8 and s.isdigit():
            out.add(f"{s[:4]}-{s[4:6]}-{s[6:8]}")
        else:
            out.add(s)
    return out


def ingest_nwp_gfs_gee(
    region: str,
    src_dir: Path | None = None,
    out_dir: Path | None = None,
    *,
    file_glob: str | None = None,
    expected_file_count: int | None = NWP_GEE_EXPECTED_FILES,
    strict_completeness: bool = True,
    max_all_nan_slices: int = 0,
    allowed_missing_init_dates: set[str] | None = None,
    require_explicit_nodata: bool = True,
) -> dict[str, Any]:
    """Validate and atomically ingest GEE `NOAA/GFS0P25` GeoTIFFs into `nwp_daily.zarr`."""
    import numpy as np
    import rasterio

    if region not in REGIONS:
        raise ValueError(f"Unknown region {region!r}; expected one of {tuple(REGIONS)}")

    src = Path(src_dir) if src_dir is not None else gee_region_dir(region)
    out = Path(out_dir) if out_dir is not None else processed_region_dir(region)
    out.mkdir(parents=True, exist_ok=True)

    pattern = file_glob or f"nwp_gfs_{region}_*.tif"
    tif_paths = sorted(src.glob(pattern))
    if not tif_paths:
        raise FileNotFoundError(f"No matching GEE NWP GeoTIFFs found for {pattern!r} under {src}")
    if strict_completeness and expected_file_count is not None and len(tif_paths) != expected_file_count:
        raise ValueError(
            f"Expected {expected_file_count} GEE NWP GeoTIFFs for {region}, found {len(tif_paths)}: "
            f"{[p.name for p in tif_paths[:10]]}"
        )

    all_dates = date_range(DATE_START, DATE_END)
    date_to_idx = {d.strftime("%Y%m%d"): i for i, d in enumerate(all_dates)}
    leads = list(LEADS_S23)
    lead_to_idx = {ld: i for i, ld in enumerate(leads)}
    n_days = len(all_dates)
    n_leads = len(leads)
    h_c, w_c = REGIONS[region].canvas_shape
    t_chunk = min(ZARR_TIME_CHUNK, n_days)

    zarr_path = out / "nwp_daily.zarr"
    tmp_path = out / f".{zarr_path.name}.tmp_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    backup_path = out / f".{zarr_path.name}.bak_{os.getpid()}_{uuid.uuid4().hex[:8]}"

    seen_pairs: dict[str, set[tuple[str, int]]] = {v: set() for v in NWP_GEE_VARS}
    slice_has_finite: dict[str, np.ndarray] = {
        v: np.zeros((n_days, n_leads), dtype=bool) for v in NWP_GEE_VARS
    }
    finite_counts: dict[str, int] = {v: 0 for v in NWP_GEE_VARS}
    touched_chunks: set[tuple[int, int]] = set()
    total_bands_read = 0

    try:
        grp = open_zarr_group(tmp_path, mode="w")
        write_zarr_array(grp, "init_date", [d.isoformat() for d in all_dates], dtype="U10")
        write_zarr_array(grp, "lead", np.asarray(leads, dtype=np.int32), dtype="int32")

        compressor = default_compressor()
        datasets = {
            v: grp.create_dataset(
                v,
                shape=(n_days, n_leads, h_c, w_c),
                chunks=(t_chunk, 1, h_c, w_c),
                dtype="float32",
                fill_value=np.nan,
                compressor=compressor,
                overwrite=True,
            )
            for v in NWP_GEE_VARS
        }

        for tif_path in tif_paths:
            # Buffer chunks per (var, chunk_idx, lead_idx) within one GeoTIFF to avoid repeated Zarr rewrites
            file_buf: dict[tuple[str, int, int], np.ndarray] = {}
            with rasterio.open(tif_path) as tif:
                _verify_raster_alignment(
                    tif,
                    region,
                    require_explicit_nodata=require_explicit_nodata,
                )
                for idx, desc in enumerate(tif.descriptions, start=1):
                    ymd, lead_day, var = parse_nwp_band_desc(desc)
                    if ymd not in date_to_idx:
                        raise ValueError(
                            f"{tif_path.name} band {idx}: init_date {ymd!r} outside [{DATE_START}, {DATE_END}]"
                        )
                    if lead_day not in lead_to_idx:
                        raise ValueError(
                            f"{tif_path.name} band {idx}: unexpected lead {lead_day!r}; expected {leads}"
                        )
                    key = (ymd, lead_day)
                    if key in seen_pairs[var]:
                        raise ValueError(
                            f"{tif_path.name} band {idx}: duplicate (init_date={ymd}, lead={lead_day}, var={var})"
                        )
                    arr = _read_band_as_float32_nan(tif, idx)
                    check_physical_bounds(NWP_GEE_BOUND_KINDS[var], arr, allow_all_nan=True)

                    di = date_to_idx[ymd]
                    li = lead_to_idx[lead_day]
                    n_fin = int(np.isfinite(arr).sum())
                    if n_fin > 0:
                        slice_has_finite[var][di, li] = True
                        finite_counts[var] += n_fin

                    ci = di // t_chunk
                    c0 = ci * t_chunk
                    c1 = min(c0 + t_chunk, n_days)
                    bkey = (var, ci, li)
                    if bkey not in file_buf:
                        # Load existing chunk only if another file previously wrote days into this same chunk
                        if (ci, li) in touched_chunks:
                            file_buf[bkey] = np.asarray(datasets[var][c0:c1, li], dtype=np.float32)
                        else:
                            file_buf[bkey] = np.full((c1 - c0, h_c, w_c), np.nan, dtype=np.float32)
                    file_buf[bkey][di - c0] = arr
                    seen_pairs[var].add(key)
                    total_bands_read += 1

            for (var, ci, li), block in file_buf.items():
                c0 = ci * t_chunk
                c1 = min(c0 + t_chunk, n_days)
                datasets[var][c0:c1, li] = block
                touched_chunks.add((ci, li))

        for var in NWP_GEE_VARS:
            if not seen_pairs[var]:
                raise ValueError(f"Required NWP variable {var!r} was not found in any input GeoTIFF.")
            if finite_counts[var] == 0:
                raise ValueError(f"{NWP_GEE_BOUND_KINDS[var]} contains no finite values (all NaN)")

        if strict_completeness:
            expected_pairs = {(d.strftime("%Y%m%d"), ld) for d in all_dates for ld in leads}
            for var in NWP_GEE_VARS:
                missing = sorted(expected_pairs - seen_pairs[var])
                if missing:
                    raise ValueError(
                        f"{var}: missing {len(missing)}/{len(expected_pairs)} (init_date, lead) slices "
                        f"(first 10: {missing[:10]})"
                    )
            exp_total_bands = n_days * n_leads * len(NWP_GEE_VARS)
            if total_bands_read != exp_total_bands:
                raise ValueError(
                    f"Total NWP bands read ({total_bands_read}) != expected ({exp_total_bands})"
                )

        # Chunked cross-variable physical consistency check: nwp_d2m <= nwp_t2m + 0.05 K
        for ci, li in sorted(touched_chunks):
            c0 = ci * t_chunk
            c1 = min(c0 + t_chunk, n_days)
            t2m_blk = np.asarray(datasets["nwp_t2m"][c0:c1, li], dtype=np.float32)
            d2m_blk = np.asarray(datasets["nwp_d2m"][c0:c1, li], dtype=np.float32)
            both_fin = np.isfinite(t2m_blk) & np.isfinite(d2m_blk)
            if both_fin.any():
                max_excess = float(np.max(d2m_blk[both_fin] - t2m_blk[both_fin]))
                if max_excess > 0.05:
                    raise ValueError(
                        f"Physical consistency violation in chunk ({c0}:{c1}, l{leads[li]:02d}): "
                        f"nwp_d2m exceeds nwp_t2m by {max_excess:.4f} K (> 0.05 K)"
                    )

        allow_set = _normalize_date_set(allowed_missing_init_dates)
        diagnostics: dict[str, dict[str, Any]] = {}
        total_cells = n_days * n_leads * h_c * w_c

        for var in NWP_GEE_VARS:
            if strict_completeness:
                read_coords = [(di, li) for di in range(n_days) for li in range(n_leads)]
            else:
                read_coords = sorted(
                    (date_to_idx[ymd], lead_to_idx[ld]) for (ymd, ld) in seen_pairs[var]
                )

            all_nan_in_scope = [
                (all_dates[di].isoformat(), leads[li])
                for (di, li) in read_coords
                if not slice_has_finite[var][di, li]
            ]
            unexpected_all_nan = [
                (d_iso, ld) for (d_iso, ld) in all_nan_in_scope if d_iso not in allow_set
            ]
            if max_all_nan_slices >= 0 and len(unexpected_all_nan) > max_all_nan_slices:
                raise ValueError(
                    f"{var}: found {len(unexpected_all_nan)} unexpected all-NaN (init_date, lead) slices "
                    f"(max_all_nan_slices={max_all_nan_slices}, first 10: {unexpected_all_nan[:10]})"
                )

            by_lead_nan: dict[str, int] = {f"l{ld:02d}": 0 for ld in leads}
            for _, ld in all_nan_in_scope:
                by_lead_nan[f"l{ld:02d}"] += 1

            diag: dict[str, Any] = {
                "source": "gee_noaa_gfs0p25",
                "rad_mode": "ssrd",
                "preprocess_schema_version": PREPROCESS_SCHEMA_VERSION,
                "n_source_files": len(tif_paths),
                "n_unique_init_lead_pairs_read": len(seen_pairs[var]),
                "n_all_nan_slices_read": len(all_nan_in_scope),
                "n_all_nan_slices_by_lead": by_lead_nan,
                "all_nan_slices_sample": [f"{d}:l{ld:02d}" for d, ld in all_nan_in_scope[:20]],
                "finite_fraction": round(finite_counts[var] / float(total_cells), 6),
            }
            datasets[var].attrs.update(diag)
            diagnostics[var] = diag

        grp.attrs.update(
            {
                "region": region,
                "nwp_source": "gee_noaa_gfs0p25",
                "rad_mode": "ssrd",
                "init_utc_hour": NWP_INIT_UTC_HOUR,
                "max_step_h": NWP_FUT_MAX_STEP_H,
                "d2m_method": "magnus_alduchov_eskridge_1996_from_t2m_rh2m",
                "preprocess_schema_version": PREPROCESS_SCHEMA_VERSION,
            }
        )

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

    print(
        f"[ingest_nwp_gee] Wrote {list(NWP_GEE_VARS)} ({n_days} init_dates x {n_leads} leads, "
        f"{total_bands_read} bands from {len(tif_paths)} files) to {zarr_path} | "
        f"all-NaN read slices: { {k: v['n_all_nan_slices_read'] for k, v in diagnostics.items()} }"
    )
    return {
        "region": region,
        "zarr_path": str(zarr_path),
        "n_files": len(tif_paths),
        "total_bands_read": total_bands_read,
        "vars": diagnostics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest GEE-exported NOAA/GFS0P25 GeoTIFFs into nwp_daily.zarr."
    )
    parser.add_argument("--region", required=True, choices=list(REGIONS))
    parser.add_argument("--src-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--allow-partial-years",
        action="store_true",
        help="Disable strict 40-file / 29,230 (init_date, lead) completeness checks (for debugging subsets).",
    )
    parser.add_argument(
        "--max-all-nan-slices",
        type=int,
        default=0,
        help="Max unexpected all-NaN (init_date, lead) slices per variable (default: 0; negative disables).",
    )
    parser.add_argument(
        "--allowed-missing-dates",
        type=str,
        default="",
        help="Comma-separated init dates (YYYY-MM-DD or YYYYMMDD) explicitly allowed to be all-NaN.",
    )
    args = parser.parse_args()
    allowed_set = {s.strip() for s in args.allowed_missing_dates.split(",") if s.strip()} or None
    ingest_nwp_gfs_gee(
        args.region,
        src_dir=args.src_dir,
        out_dir=args.out_dir,
        strict_completeness=not args.allow_partial_years,
        max_all_nan_slices=args.max_all_nan_slices,
        allowed_missing_init_dates=allowed_set,
    )


if __name__ == "__main__":
    main()
