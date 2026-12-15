"""External Stage-3 NWP daily short-range forecast downloader skeleton.

Per v2.1 review revisions:
  - Release time is preserved at (t_0 + 1) 00:00 UTC with full UTC calendar targets [t_0+1 .. t_0+10].
  - To satisfy `available_time <= release_time`, default retrieval uses prior-day 12:00 UTC cycles
    extending to step 252h (or 00:00 UTC cycles extending to 264h).
  - TIGGE public archive enforces a 48h access delay (used for offline historical replay only) and
    standardly archives Surface Net Solar Radiation `ssr` (param 176), NOT `ssrd` (param 169).
    Always run a 1-day probe first to verify archive parameter availability and align radiation
    definitions identically across ERA5-Land and NWP (never substitute `ssr` for `ssrd` silently).
  - Note: ECMWF is migrating legacy `ecmwfapi` (`ECMWFDataServer`) toward ECDS/CDS endpoints.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from configs.constants import DATE_END, DATE_START, NWP_FUT_MAX_STEP_H, REGIONS
from configs.paths import RAW_SOURCE_DIRS

VALID_TIGGE_RAD_PARAMS: dict[str, str] = {
    "176": "ssr (Surface net solar radiation, standard TIGGE archive variable)",
    "169": "ssrd (Surface solar radiation downwards; verify archive availability before batch run)",
}


def build_tigge_request(
    region: str,
    start_date: str,
    end_date: str,
    target_grib: Path,
    init_time: str = "12:00:00",
    max_step_h: int = NWP_FUT_MAX_STEP_H,
    rad_param: str = "176",
) -> dict:
    """Build ECMWF TIGGE MARS retrieval dictionary for 12 UTC (252h) or 00 UTC (264h) forecasts."""
    if init_time not in ("00:00:00", "12:00:00"):
        raise ValueError(f"Unsupported init_time={init_time!r}; expected '00:00:00' or '12:00:00'.")
    if rad_param not in VALID_TIGGE_RAD_PARAMS:
        raise ValueError(
            f"Unsupported rad_param={rad_param!r}; expected one of {tuple(VALID_TIGGE_RAD_PARAMS)}."
        )
    if max_step_h < 252 and init_time == "12:00:00":
        raise ValueError("12:00 UTC cycle requires max_step_h >= 252 to cover 10 full UTC days.")
    if max_step_h < 264 and init_time == "00:00:00":
        raise ValueError("00:00 UTC cycle requires max_step_h >= 264 to cover 10 full UTC days.")

    spec = REGIONS[region]
    lat_min, lat_max = spec.roi_lat
    lon_min, lon_max = spec.roi_lon
    # Pad bounding box by ~4 deg to cover the +8-pixel U-Net canvas
    area = f"{lat_max + 4.0}/{lon_min - 4.0}/{lat_min - 4.0}/{lon_max + 4.0}"
    steps = "/".join(str(h) for h in range(6, max_step_h + 1, 6))
    return {
        "class": "ti",
        "dataset": "tigge",
        "date": f"{start_date}/to/{end_date}",
        "expver": "prod",
        "grid": "0.5/0.5",
        "levtype": "sfc",
        "origin": "ecmf",
        "param": f"167/168/{rad_param}/228228",  # 2t, 2d, ssr(176) or ssrd(169), tp
        "step": steps,
        "time": init_time,
        "type": "cf",
        "area": area,
        "target": str(target_grib),
    }


def download_tigge(
    region: str,
    start_date: str,
    end_date: str,
    init_time: str = "12:00:00",
    max_step_h: int = NWP_FUT_MAX_STEP_H,
    rad_param: str = "176",
    dry_run: bool = False,
) -> Path:
    """Submit an ECMWF TIGGE retrieval request via ecmwf-api-client."""
    out_dir = RAW_SOURCE_DIRS["nwp_daily"] / "tigge" / region
    out_dir.mkdir(parents=True, exist_ok=True)
    cycle_tag = init_time[:2] + "z"
    target = out_dir / f"tigge_{region}_{cycle_tag}_p{rad_param}_{start_date}_{end_date}.grib2"
    req = build_tigge_request(
        region,
        start_date,
        end_date,
        target,
        init_time=init_time,
        max_step_h=max_step_h,
        rad_param=rad_param,
    )
    if dry_run:
        print("[download_tigge dry-run]", req)
        return target

    from ecmwfapi import ECMWFDataServer

    server = ECMWFDataServer()
    server.retrieve(req)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="External Stage-3 NWP downloader (TIGGE / GFS).")
    parser.add_argument("--provider", choices=["tigge"], default="tigge")
    parser.add_argument("--region", required=True, choices=list(REGIONS))
    parser.add_argument("--start", default=DATE_START)
    parser.add_argument("--end", default=DATE_END)
    parser.add_argument("--init-time", default="12:00:00", choices=["00:00:00", "12:00:00"])
    parser.add_argument("--max-step-h", type=int, default=NWP_FUT_MAX_STEP_H)
    parser.add_argument("--rad-param", default="176", choices=list(VALID_TIGGE_RAD_PARAMS))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    download_tigge(
        args.region,
        args.start,
        args.end,
        init_time=args.init_time,
        max_step_h=args.max_step_h,
        rad_param=args.rad_param,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
