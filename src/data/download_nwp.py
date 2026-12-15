"""External Stage-3 NWP daily short-range forecast downloader skeleton.

Per user decision, Stage 3 NWP forecasts (00 UTC init, Lead 1-10 days) are retrieved
externally (NOT from GEE NOAA/GFS0P25) to ensure homogeneous 2018-2026 precipitation:
  - Option A: ECMWF TIGGE control / ensemble mean (`ecmwf-api-client`)
  - Option B: NOAA GFS 0.25° archive (`NCAR RDA ds084.1` or AWS Open Data `noaa-gfs-bdp-pds`)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from configs.constants import DATE_END, DATE_START, REGIONS
from configs.paths import RAW_SOURCE_DIRS


def build_tigge_request(region: str, start_date: str, end_date: str, target_grib: Path) -> dict:
    """Build standard ECMWF TIGGE MARS retrieval dictionary for 00 UTC Lead 1-10d forecasts."""
    spec = REGIONS[region]
    lat_min, lat_max = spec.roi_lat
    lon_min, lon_max = spec.roi_lon
    # Pad bounding box by ~4 deg to cover the +8-pixel U-Net canvas
    area = f"{lat_max + 4.0}/{lon_min - 4.0}/{lat_min - 4.0}/{lon_max + 4.0}"
    steps = "/".join(str(h) for h in range(6, 241, 6))
    return {
        "class": "ti",
        "dataset": "tigge",
        "date": f"{start_date}/to/{end_date}",
        "expver": "prod",
        "grid": "0.5/0.5",
        "levtype": "sfc",
        "origin": "ecmf",
        "param": "167/168/169/228228",  # 2t, 2d, ssrd, tp
        "step": steps,
        "time": "00:00:00",
        "type": "cf",
        "area": area,
        "target": str(target_grib),
    }


def download_tigge(region: str, start_date: str, end_date: str, dry_run: bool = False) -> Path:
    """Submit an ECMWF TIGGE retrieval request via ecmwf-api-client."""
    out_dir = RAW_SOURCE_DIRS["nwp_daily"] / "tigge" / region
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"tigge_{region}_{start_date}_{end_date}.grib2"
    req = build_tigge_request(region, start_date, end_date, target)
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
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    download_tigge(args.region, args.start, args.end, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
