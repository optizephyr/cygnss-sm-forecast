"""Read-only audit of regional products with a temporary 3x3 full-calendar fit."""

import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import zarr

from configs import paths
from configs.constants import CYGNSS_TRAIN_MIN_RAW_DAYS, REGIONS, ZARR_TIME_CHUNK
from src.data.daily import TRAIN, open_store
from src.data.dataset import PixelSequenceDataset
from src.data.fit_region import fit_region
from src.utils.io_zarr import default_compressor


def audit(region):
    static = open_store(region, "static")
    regional = static["regional_land_mask"][:].astype(bool)
    valid = static["valid_land_mask"][:].astype(bool)
    box = static["regional_land_mask_box"][:].astype(bool)
    np.testing.assert_array_equal(regional, box & static["country_center_mask"][:].astype(bool))
    vod = open_store(region, "amsr2_daily")["amsr2_vod"][:TRAIN]
    count = np.isfinite(vod).sum(0)
    np.testing.assert_array_equal(count, static["vod_valid_days"][:])
    np.testing.assert_allclose(
        static["vod_clim"][:],
        np.divide(
            np.nansum(vod, axis=0, dtype=float),
            count,
            out=np.full(count.shape, np.nan),
            where=count > 0,
        ),
    )
    print(
        region,
        "VOD missing B",
        int((valid & (count == 0)).sum()),
        "irrigation B",
        static.attrs["irrigation_B_low_high"],
    )
    days = np.isfinite(open_store(region, "cyg_daily")["cyg_sm"][:TRAIN]).sum(0)
    np.testing.assert_array_equal(days, static["cyg_raw_days"][:])
    np.testing.assert_array_equal(valid, regional & (days >= CYGNSS_TRAIN_MIN_RAW_DAYS))
    np.testing.assert_allclose(static["cyg_valid_rate"][:], days / TRAIN)
    print(region, "A", regional.sum(), "B", valid.sum(), flush=True)
    for product in ("smap", "cyg", "amsr2", "target"):
        store = open_store(region, product + "_daily")
        if product != "target":
            for key, arr in store.arrays():
                if arr.ndim == 3 and (
                    arr.chunks != (ZARR_TIME_CHUNK, *valid.shape)
                    or arr.compressor.get_config() != default_compressor().get_config()
                ):
                    raise ValueError(f"{key} storage contract mismatch")
        names = ["smapl4_sm_surf", "smapl4_sm_root"] if product == "target" else [product + "_sm"]
        for name in names:
            a = store[name][:]
            if (
                not np.isfinite(a).any()
                or np.nanmin(a) < 0
                or np.nanmax(a) > (1 if product == "target" else np.float32(0.7))
            ):
                raise ValueError(f"{name} outside physical range")
            print(name, "days with observations", np.isfinite(a).any((1, 2)).sum(), flush=True)


def smoke(region):
    """Exercise production readers, fit and Dataset on a small real spatial subset."""
    stores = {
        k: open_store(region, k)
        for k in (
            "static",
            "cyg_daily",
            "smap_daily",
            "met_era5_daily",
            "nwp_daily",
            "target_daily",
            "amsr2_daily",
        )
    }
    static = stores["static"]
    mask = static["valid_land_mask"][:].astype(bool) & np.isfinite(static["vod_clim"][:])
    r, c = np.argwhere(mask)[mask.sum() // 2]
    small = replace(REGIONS[region], canvas_shape=(3, 3))
    with (
        TemporaryDirectory() as root,
        patch.multiple(
            paths, PROCESSED_DIR=Path(root) / "processed", STATS_DIR=Path(root) / "stats"
        ),
        patch.dict(REGIONS, {region: small}),
    ):
        for name, g in stores.items():
            out = zarr.open_group(
                str(paths.processed_region_dir(region) / (name + ".zarr")), mode="w"
            )
            out.attrs.update(dict(g.attrs))
            for k, v in g.arrays():
                data = v[..., r - 1 : r + 2, c - 1 : c + 2] if v.ndim >= 2 else v[:]
                out.array(k, data)
        fit_region(region)
        for stage, group in [("s1", "g3_amsr2"), ("s2", "g4_cyg_smap"), ("s3", "rt3_cyg_smap")]:
            ds = PixelSequenceDataset(region, stage, group, "test")
            sample = ds[0]
            print(region, stage, "shapes", [a.shape for a in sample], flush=True)
            if (
                not all(np.isfinite(a).all() for a in sample[:-1])
                or not np.isfinite(sample[-1]).any()
            ):
                raise ValueError(f"Unusable {stage} sample")
            if stage == "s3":
                ds.rain_diagnostics(ds.refs[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", choices=REGIONS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    for region in [args.region] if args.region else REGIONS:
        audit(region)
        if args.smoke:
            smoke(region)
