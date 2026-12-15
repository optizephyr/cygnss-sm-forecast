"""External Stage-3 NWP daily short-range forecast downloader (ECDS TIGGE & NOAA GFS).

Per v2.3 review revisions & ECMWF official ECDS migration guide (462894687):
  - Release time is preserved at (t_0 + 1) 00:00 UTC with full UTC calendar targets [t_0+1 .. t_0+10].
  - Prior-day 12:00 UTC cycles require steps up to 252h (00:00 UTC cycles require 264h).
  - ECMWF decommissioned the legacy Public Datasets Web-API (`ECMWFDataServer`) on 2026-05-27.
    ECDS `cdsapi.Client.retrieve(dataset, request, target)` uses:
      * dataset identifier : `"tigge-forecasts"`
      * date range syntax  : `"YYYY-MM-DD/YYYY-MM-DD"` (no `/to/` in date range)
      * separated `(dataset_name, request_payload, target_path)` with no `dataset`/`target` keys inside payload.
  - TIGGE public archive enforces a 48h access delay (offline historical replay only) and
    standardly archives Surface Net Solar Radiation `ssr` (param 176). When using TIGGE `ssr`,
    align ERA5-Land to `met_ssr`; when using NOAA GFS `DSWRF`, align ERA5-Land to `met_ssrd`.
  - GFS branch generates AWS Open Data URLs; bulk download & full-archive completeness verification
    remain to be implemented after Batch 0 probes.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from configs.constants import DATE_END, DATE_START, NWP_FUT_MAX_STEP_H, REGIONS
from configs.paths import RAW_SOURCE_DIRS

ECDS_API_URL: str = "https://ecds.ecmwf.int/api"
ECDS_TIGGE_DATASET: str = "tigge-forecasts"

VALID_TIGGE_RAD_PARAMS: dict[str, str] = {
    "176": "ssr (Surface net solar radiation, standard TIGGE archive variable -> pair with met_ssr)",
    "169": "ssrd (Surface solar radiation downwards; verify archive availability -> pair with met_ssrd)",
}

GFS_AWS_BUCKET_URL: str = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"


def _validate_cycle_horizon(init_time: str, max_step_h: int) -> None:
    if init_time not in ("00:00:00", "12:00:00"):
        raise ValueError(f"Unsupported init_time={init_time!r}; expected '00:00:00' or '12:00:00'.")
    if init_time == "12:00:00" and max_step_h < 252:
        raise ValueError("12:00 UTC cycle requires max_step_h >= 252 to cover 10 full UTC days.")
    if init_time == "00:00:00" and max_step_h < 264:
        raise ValueError("00:00 UTC cycle requires max_step_h >= 264 to cover 10 full UTC days.")


def build_tigge_request(
    region: str,
    start_date: str,
    end_date: str,
    init_time: str = "12:00:00",
    max_step_h: int = NWP_FUT_MAX_STEP_H,
    rad_param: str = "176",
) -> dict[str, Any]:
    """Build clean ECDS CDS-API request payload for `tigge-forecasts` (no `dataset`/`target` keys)."""
    _validate_cycle_horizon(init_time, max_step_h)
    if rad_param not in VALID_TIGGE_RAD_PARAMS:
        raise ValueError(
            f"Unsupported rad_param={rad_param!r}; expected one of {tuple(VALID_TIGGE_RAD_PARAMS)}."
        )

    spec = REGIONS[region]
    lat_min, lat_max = spec.roi_lat
    lon_min, lon_max = spec.roi_lon
    area = [lat_max + 4.0, lon_min - 4.0, lat_min - 4.0, lon_max + 4.0]
    steps = [str(h) for h in range(6, max_step_h + 1, 6)]
    date_spec = start_date if start_date == end_date else f"{start_date}/{end_date}"
    return {
        "class": "ti",
        "date": date_spec,
        "expver": "prod",
        "grid": [0.5, 0.5],
        "levtype": "sfc",
        "origin": "ecmf",
        "param": ["167", "168", rad_param, "228228"],  # 2t, 2d, ssr(176) or ssrd(169), tp
        "step": steps,
        "time": init_time[:5],  # ECDS uses HH:MM (e.g. "12:00")
        "type": "cf",
        "area": area,
    }


def build_tigge_ecds_call(
    region: str,
    start_date: str,
    end_date: str,
    target_grib: Path,
    init_time: str = "12:00:00",
    max_step_h: int = NWP_FUT_MAX_STEP_H,
    rad_param: str = "176",
) -> tuple[str, dict[str, Any], str]:
    """Return separated `(dataset_name, request_payload, target_path)` for `cdsapi.Client.retrieve`."""
    payload = build_tigge_request(
        region=region,
        start_date=start_date,
        end_date=end_date,
        init_time=init_time,
        max_step_h=max_step_h,
        rad_param=rad_param,
    )
    return ECDS_TIGGE_DATASET, payload, str(target_grib)


def build_gfs_aws_urls(
    init_date: str,
    init_time: str = "12:00:00",
    max_step_h: int = NWP_FUT_MAX_STEP_H,
    step_interval_h: int = 6,
) -> list[str]:
    """Build NOAA GFS 0.25 deg AWS Open Data GRIB2 URLs (`TMP/DPT/DSWRF/APCP`, pair with `met_ssrd`)."""
    _validate_cycle_horizon(init_time, max_step_h)
    dt = date.fromisoformat(init_date)
    ymd = dt.strftime("%Y%m%d")
    cyc = init_time[:2]
    urls: list[str] = []
    for fh in range(step_interval_h, max_step_h + 1, step_interval_h):
        urls.append(
            f"{GFS_AWS_BUCKET_URL}/gfs.{ymd}/{cyc}/atmos/gfs.t{cyc}z.pgrb2.0p25.f{fh:03d}"
        )
    return urls


def download_tigge(
    region: str,
    start_date: str,
    end_date: str,
    init_time: str = "12:00:00",
    max_step_h: int = NWP_FUT_MAX_STEP_H,
    rad_param: str = "176",
    ecds_url: str = ECDS_API_URL,
    dry_run: bool = False,
    client: Any | None = None,
    out_dir: Path | None = None,
) -> Path:
    """Submit an ECDS `tigge-forecasts` retrieval request via `cdsapi.Client` (supports mock client)."""
    target_dir = out_dir or (RAW_SOURCE_DIRS["nwp_daily"] / "tigge_ecds" / region)
    target_dir.mkdir(parents=True, exist_ok=True)
    cycle_tag = init_time[:2] + "z"
    target = target_dir / f"tigge_{region}_{cycle_tag}_p{rad_param}_{start_date}_{end_date}.grib2"
    dataset_name, payload, target_str = build_tigge_ecds_call(
        region=region,
        start_date=start_date,
        end_date=end_date,
        target_grib=target,
        init_time=init_time,
        max_step_h=max_step_h,
        rad_param=rad_param,
    )
    if dry_run:
        print("[download_tigge ECDS dry-run]", ecds_url, dataset_name, payload, target_str)
        return target

    if client is None:
        import cdsapi

        client = cdsapi.Client(url=ecds_url)
    client.retrieve(dataset_name, payload, target_str)
    return target


def download_gfs(
    region: str,
    start_date: str,
    end_date: str,
    init_time: str = "12:00:00",
    max_step_h: int = NWP_FUT_MAX_STEP_H,
    dry_run: bool = False,
) -> list[str]:
    """Generate NOAA GFS 0.25 deg AWS Open Data URLs (actual bulk download to be implemented in Batch 0)."""
    _validate_cycle_horizon(init_time, max_step_h)
    d0 = date.fromisoformat(start_date)
    d1 = date.fromisoformat(end_date)
    if d1 < d0:
        raise ValueError(f"end_date ({d1}) < start_date ({d0})")

    all_urls: list[str] = []
    cur = d0
    while cur <= d1:
        all_urls.extend(build_gfs_aws_urls(cur.isoformat(), init_time=init_time, max_step_h=max_step_h))
        cur += timedelta(days=1)

    if dry_run:
        print(
            f"[download_gfs dry-run] region={region} cycle={init_time} "
            f"n_files={len(all_urls)} sample={all_urls[0] if all_urls else None}"
        )
        return all_urls

    raise NotImplementedError(
        "GFS bulk download not yet implemented: use `aws s3 cp --no-sign-request` or byte-range `.idx` "
        "subsetting after Batch 0 verification (NCAR RDA ds084.1 recommended for pre-2021 dates)."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="External Stage-3 NWP downloader (ECDS TIGGE / GFS).")
    parser.add_argument("--provider", choices=["tigge", "gfs"], default="tigge")
    parser.add_argument("--region", required=True, choices=list(REGIONS))
    parser.add_argument("--start", default=DATE_START)
    parser.add_argument("--end", default=DATE_END)
    parser.add_argument("--init-time", default="12:00:00", choices=["00:00:00", "12:00:00"])
    parser.add_argument("--max-step-h", type=int, default=NWP_FUT_MAX_STEP_H)
    parser.add_argument("--rad-param", default="176", choices=list(VALID_TIGGE_RAD_PARAMS))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.provider == "tigge":
        download_tigge(
            args.region,
            args.start,
            args.end,
            init_time=args.init_time,
            max_step_h=args.max_step_h,
            rad_param=args.rad_param,
            dry_run=args.dry_run,
        )
    else:
        download_gfs(
            args.region,
            args.start,
            args.end,
            init_time=args.init_time,
            max_step_h=args.max_step_h,
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()
