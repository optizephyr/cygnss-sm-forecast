"""NASA Earthdata download CLI for satellite soil moisture products not hosted on GEE.

Supported sources (via `earthaccess`, credentials from `.env` or `~/.netrc`):
  - cygnss_v32  : CYGNSS L3 Soil Moisture v3.2 (DOI: 10.5067/CYGNU-L3S32, PO.DAAC)
  - smap_l3_v9  : SMAP L3 Radiometer Global Daily 36 km (SPL3SMP v009, NSIDC)
  - amsr2_lprm  : AMSR2 LPRM L3 Ascending + Descending (LPRM_AMSR2_A/D_SOILM3 v001, GES DISC)

Usage:
    python -m src.data.download_earthdata --source cygnss_v32 --start 2018-08-01 --end 2026-08-01
"""

from __future__ import annotations

import argparse
from pathlib import Path

from configs.constants import DATE_END, DATE_START
from configs.paths import RAW_SOURCE_DIRS

EARTHDATA_CATALOG: dict[str, dict[str, str | list[str]]] = {
    "cygnss_v32": {
        "doi": "10.5067/CYGNU-L3S32",
        "short_names": ["CYGNSS_L3_SOIL_MOISTURE_V3.2"],
        "granule_name": "*grid-soil-moisture-36km*",
    },
    "smap_l3_v9": {
        "short_names": ["SPL3SMP"],
        "version": "009",
    },
    "amsr2_lprm": {
        "short_names": ["LPRM_AMSR2_A_SOILM3", "LPRM_AMSR2_D_SOILM3"],
        "version": "001",
    },
}


def download_source(
    source: str,
    start_date: str = DATE_START,
    end_date: str = DATE_END,
    out_dir: Path | None = None,
    dry_run: bool = False,
) -> int:
    """Search and download Earthdata granules for the requested satellite source."""
    if source not in EARTHDATA_CATALOG:
        raise ValueError(f"Unknown source {source!r}; expected one of {tuple(EARTHDATA_CATALOG)}")

    import earthaccess

    earthaccess.login(strategy="environment")
    spec = EARTHDATA_CATALOG[source]
    target_dir = out_dir or RAW_SOURCE_DIRS[source]
    target_dir.mkdir(parents=True, exist_ok=True)

    granules = []
    search_kwargs = {}
    if "granule_name" in spec:
        search_kwargs["granule_name"] = str(spec["granule_name"])
    if "doi" in spec:
        granules = earthaccess.search_data(
            doi=str(spec["doi"]),
            temporal=(start_date, end_date),
            **search_kwargs,
        )
    else:
        for short_name in spec["short_names"]:
            found = earthaccess.search_data(
                short_name=short_name,
                version=str(spec.get("version", "")),
                temporal=(start_date, end_date),
                **search_kwargs,
            )
            granules.extend(found)

    print(f"[{source}] Found {len(granules)} granules for {start_date} .. {end_date}")
    if dry_run or not granules:
        return len(granules)

    earthaccess.download(granules, local_path=str(target_dir))
    return len(granules)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download CYGNSS / SMAP L3 / AMSR2 from NASA Earthdata.")
    parser.add_argument("--source", required=True, choices=list(EARTHDATA_CATALOG))
    parser.add_argument("--start", default=DATE_START)
    parser.add_argument("--end", default=DATE_END)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    download_source(args.source, start_date=args.start, end_date=args.end, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
