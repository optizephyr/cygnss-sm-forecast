"""Shared UTC calendar and physical rainfall transformations."""

import numpy as np
import zarr
from scipy.ndimage import convolve

from configs.constants import DATE_END, DATE_START, REGIONS, TRAIN_END
from configs.paths import processed_region_dir
from src.utils.time_utils import date_range, doy_clim_idx

DATES = date_range(DATE_START, DATE_END)
ISO = np.array([d.isoformat() for d in DATES])
DOY = np.array(list(map(doy_clim_idx, DATES)))
TRAIN = int(ISO.searchsorted(TRAIN_END, side="right"))


def open_store(region, name):
    g = zarr.open_group(str(processed_region_dir(region) / f"{name}.zarr"), mode="r")
    key = "init_date" if name == "nwp_daily" else "date"
    if name.endswith("_daily") and not np.array_equal(g[key][:], ISO):
        raise ValueError(f"{name}: calendar mismatch")
    if key == "init_date" and (
        g.attrs["init_utc_hour"] != 12 or not np.array_equal(g["lead"][:], np.arange(1, 11))
    ):
        raise ValueError("Expected 12Z leads 1..10")
    for k, a in g.arrays():
        if a.ndim >= 2 and name.endswith("_daily"):
            prefix = (len(ISO), 10) if key == "init_date" else (len(ISO),)
            if a.shape[:-2] != prefix:
                raise ValueError(f"{name}/{k}: incompatible time or lead dimensions")
        if a.ndim >= 2 and a.shape[-2:] != REGIONS[region].canvas_shape:
            raise ValueError(f"{name}/{k}: canvas mismatch")
    return g


def log_rain(tp, neighborhood=False, *, land=None):
    """Average physical rainfall over finite neighbors before log1p."""
    tp = np.asarray(tp, dtype=np.float64)
    if neighborhood:
        kernel = np.ones((1,) * (tp.ndim - 2) + (3, 3))
        ok = np.isfinite(tp)
        if land is not None:
            if land.shape != tp.shape[-2:]:
                raise ValueError("Rainfall and land grid mismatch")
            ok &= np.asarray(land, dtype=bool)
        n = convolve(ok.astype(float), kernel, mode="constant")
        total = convolve(np.where(ok, tp, 0), kernel, mode="constant")
        tp = np.divide(total, n, out=np.full_like(total, np.nan), where=n > 0)
    return np.log1p(tp).astype("f4")
