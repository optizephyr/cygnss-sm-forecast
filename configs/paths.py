"""Portable, machine-independent path resolution.

Resolves all data and output paths relative to PROJECT_ROOT unless overridden
via environment variables (or a local .env file):
  - CYGNSS_DATA_ROOT
  - CYGNSS_OUTPUTS_ROOT
  - CYGNSS_GEE_EXPORTS_DIR
"""

from __future__ import annotations

import os
from pathlib import Path

from configs.constants import REGIONS

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


def _load_dotenv_if_present() -> None:
    """Load .env if python-dotenv is installed; fallback to minimal parser otherwise."""
    env_file = PROJECT_ROOT / ".env"
    if not env_file.is_file():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_file, override=False)
    except ImportError:
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", maxsplit=1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ and val:
                os.environ[key] = val


_load_dotenv_if_present()


def _resolve_root(env_var: str, default_subpath: str) -> Path:
    val = os.environ.get(env_var, "").strip()
    if val:
        return Path(val).expanduser().resolve()
    return (PROJECT_ROOT / default_subpath).resolve()


DATA_ROOT: Path = _resolve_root("CYGNSS_DATA_ROOT", "data")
OUTPUTS_ROOT: Path = _resolve_root("CYGNSS_OUTPUTS_ROOT", "outputs")

RAW_DIR: Path = DATA_ROOT / "raw"
WEIGHTS_DIR: Path = DATA_ROOT / "weights"
PROCESSED_DIR: Path = DATA_ROOT / "processed"
STATS_DIR: Path = DATA_ROOT / "stats"
INSITU_DIR: Path = DATA_ROOT / "insitu"

RUNS_DIR: Path = OUTPUTS_ROOT / "runs"
EVAL_DIR: Path = OUTPUTS_ROOT / "eval"

GEE_EXPORTS_ROOT: Path = (
    Path(os.environ["CYGNSS_GEE_EXPORTS_DIR"]).expanduser().resolve()
    if os.environ.get("CYGNSS_GEE_EXPORTS_DIR", "").strip()
    else RAW_DIR / "gee_exports"
)

RAW_SOURCE_DIRS: dict[str, Path] = {
    "gee_exports": GEE_EXPORTS_ROOT,
    "cygnss_v32": RAW_DIR / "cygnss_v32",
    "smap_l3_v9": RAW_DIR / "smap_l3_v9",
    "smap_l4_v8": RAW_DIR / "smap_l4_v8",
    "amsr2_lprm": RAW_DIR / "amsr2_lprm",
    "era5_land": RAW_DIR / "era5_land",
    "nwp_daily": RAW_DIR / "nwp_daily",
    "ismn_insitu": RAW_DIR / "ismn_insitu",
    "static_raw": RAW_DIR / "static_raw",
}


def validate_region(region: str) -> str:
    if region not in REGIONS:
        raise ValueError(f"Unknown region {region!r}; valid regions: {tuple(REGIONS)}")
    return region


def gee_region_dir(region: str) -> Path:
    validate_region(region)
    return GEE_EXPORTS_ROOT / f"cygnss_36km_{region}"


def processed_region_dir(region: str) -> Path:
    validate_region(region)
    return PROCESSED_DIR / region


def stats_region_dir(region: str) -> Path:
    validate_region(region)
    return STATS_DIR / region


def insitu_region_dir(region: str) -> Path:
    validate_region(region)
    return INSITU_DIR / region


def regrid_weights_path(src_name: str, region: str) -> Path:
    validate_region(region)
    return WEIGHTS_DIR / f"regrid_{src_name}_to_{region}.npz"


def run_dir(run_id: str) -> Path:
    return RUNS_DIR / run_id


def ensure_project_dirs(regions: tuple[str, ...] | None = None) -> None:
    """Create all standard directories safely on a fresh machine."""
    base_dirs = [
        DATA_ROOT,
        RAW_DIR,
        WEIGHTS_DIR,
        PROCESSED_DIR,
        STATS_DIR,
        INSITU_DIR,
        OUTPUTS_ROOT,
        RUNS_DIR,
        EVAL_DIR,
        *RAW_SOURCE_DIRS.values(),
    ]
    for path in base_dirs:
        path.mkdir(parents=True, exist_ok=True)
    for region in (regions or tuple(REGIONS)):
        processed_region_dir(region).mkdir(parents=True, exist_ok=True)
        stats_region_dir(region).mkdir(parents=True, exist_ok=True)
        insitu_region_dir(region).mkdir(parents=True, exist_ok=True)


def summary() -> str:
    return (
        f"PROJECT_ROOT     = {PROJECT_ROOT}\n"
        f"DATA_ROOT        = {DATA_ROOT}\n"
        f"GEE_EXPORTS_ROOT = {GEE_EXPORTS_ROOT}\n"
        f"OUTPUTS_ROOT     = {OUTPUTS_ROOT}"
    )
