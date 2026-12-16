"""Unit tests for GEE NOAA/GFS0P25 Stage-3 NWP ingestion (`src/data/ingest_nwp_gee.py`)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
import zarr
from rasterio.crs import CRS as RasterioCRS
from rasterio.transform import Affine

from configs.constants import (
    DATE_END,
    DATE_START,
    GEE_NODATA_VALUE,
    NWP_FUT_MAX_STEP_H,
    NWP_INIT_UTC_HOUR,
    PREPROCESS_SCHEMA_VERSION,
    REGIONS,
)
from src.data.ingest_nwp_gee import (
    NWP_GEE_EXPECTED_FILES,
    NWP_GEE_VARS,
    ingest_nwp_gfs_gee,
    magnus_dewpoint_k,
    parse_nwp_band_desc,
)
from src.utils.grid import expected_canvas_geotransform
from src.utils.time_utils import date_range

GEE_EASE2_WKT = (
    'PROJCS["WGS 84 / NSIDC EASE-Grid 2.0 Global",'
    'GEOGCS["WGS 84",DATUM["WGS_1984",'
    'SPHEROID["WGS 84",6378137,298.257223563]],'
    'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],'
    'PROJECTION["Cylindrical_Equal_Area"],'
    'PARAMETER["standard_parallel_1",30],'
    'PARAMETER["central_meridian",0],'
    'PARAMETER["false_easting",0],'
    'PARAMETER["false_northing",0],'
    'UNIT["metre",1]]'
)


def _write_nwp_tif(
    path: Path,
    region: str,
    bands: list[tuple[str, np.ndarray]],
    *,
    crs_wkt: str = GEE_EASE2_WKT,
    nodata: float | None = GEE_NODATA_VALUE,
) -> None:
    h, w = REGIONS[region].canvas_shape
    x0, dx, b, y0, d, dy = expected_canvas_geotransform(region)
    transform = Affine(dx, b, x0, d, dy, y0)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=len(bands),
        dtype="float32",
        crs=RasterioCRS.from_wkt(crs_wkt),
        transform=transform,
        nodata=nodata,
    ) as dst:
        for idx, (desc, arr) in enumerate(bands, start=1):
            dst.write(arr.astype(np.float32), idx)
            dst.set_band_description(idx, desc)


def _valid_lead_bands(
    region: str,
    ymd: str,
    lead: int,
    *,
    tp: float = 3.5,
    t2m: float = 295.0,
    d2m: float = 285.0,
    ssrd: float = 210.0,
) -> list[tuple[str, np.ndarray]]:
    h, w = REGIONS[region].canvas_shape
    ltag = f"l{lead:02d}"
    return [
        (f"{ymd}__{ltag}__nwp_tp", np.full((h, w), tp, dtype=np.float32)),
        (f"{ymd}__{ltag}__nwp_t2m", np.full((h, w), t2m, dtype=np.float32)),
        (f"{ymd}__{ltag}__nwp_d2m", np.full((h, w), d2m, dtype=np.float32)),
        (f"{ymd}__{ltag}__nwp_ssrd", np.full((h, w), ssrd, dtype=np.float32)),
    ]


class TestIngestNwpGee(unittest.TestCase):
    def test_parse_nwp_band_desc(self) -> None:
        self.assertEqual(parse_nwp_band_desc("20180801__l01__nwp_tp"), ("20180801", 1, "nwp_tp"))
        self.assertEqual(parse_nwp_band_desc("20260801__l10__nwp_ssrd"), ("20260801", 10, "nwp_ssrd"))
        for bad in (
            "",
            None,
            "20180801__l00__nwp_tp",
            "20180801__l11__nwp_tp",
            "20180801__l01__nwp_ssr",
            "20180801__nwp_tp",
        ):
            with self.assertRaises(ValueError):
                parse_nwp_band_desc(bad)

    def test_magnus_dewpoint_physical_accuracy(self) -> None:
        # RH = 100% -> Td == T
        td_sat = magnus_dewpoint_k(np.array([-20.0, 0.0, 20.0, 40.0]), np.full(4, 100.0))
        np.testing.assert_allclose(td_sat, np.array([253.15, 273.15, 293.15, 313.15]), atol=1e-4)

        # T = 20 C, RH = 50% -> Td ~= 9.27 C (282.42 K)
        td_mid = float(magnus_dewpoint_k(20.0, 50.0))
        self.assertAlmostEqual(td_mid, 282.42, places=1)

        # Hyper-arid RH = 0% clamped to 0.1% -> finite and strictly <= T2m
        td_dry = float(magnus_dewpoint_k(35.0, 0.0))
        self.assertTrue(np.isfinite(td_dry))
        self.assertLess(td_dry, 35.0 + 273.15)

    def test_ingest_4d_zarr_and_gates(self) -> None:
        region = "r3_cn"
        h, w = REGIONS[region].canvas_shape
        n_days = len(date_range(DATE_START, DATE_END))

        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "gee"
            out_dir = Path(tmp) / "out"
            src_dir.mkdir()

            p1 = src_dir / f"nwp_gfs_{region}_y1_2018_2019_l01_02.tif"
            p2 = src_dir / f"nwp_gfs_{region}_y8_2025_2026_l09_10.tif"

            b1 = _valid_lead_bands(region, "20180801", 1, tp=5.0, t2m=300.0, d2m=290.0, ssrd=240.0)
            # Mark one pixel explicitly as -9999 to verify NoData -> NaN decoding
            b1[0][1][0, 0] = GEE_NODATA_VALUE
            b1 += _valid_lead_bands(region, "20180801", 2, tp=1.2, t2m=298.0, d2m=288.0, ssrd=200.0)
            _write_nwp_tif(p1, region, b1)

            b2 = _valid_lead_bands(region, "20260801", 10, tp=0.0, t2m=299.5, d2m=291.0, ssrd=255.0)
            _write_nwp_tif(p2, region, b2)

            # 1. Strict completeness must reject partial file count (!= 40)
            self.assertEqual(NWP_GEE_EXPECTED_FILES, 40)
            with self.assertRaises(ValueError):
                ingest_nwp_gfs_gee(region, src_dir=src_dir, out_dir=out_dir, strict_completeness=True)

            # 2. Partial-years ingest writes valid 4D Zarr with expected metadata
            rep = ingest_nwp_gfs_gee(region, src_dir=src_dir, out_dir=out_dir, strict_completeness=False)
            self.assertEqual(rep["n_files"], 2)
            self.assertEqual(rep["total_bands_read"], 12)

            z = zarr.open_group(str(out_dir / "nwp_daily.zarr"), mode="r")
            self.assertEqual(z.attrs["nwp_source"], "gee_noaa_gfs0p25")
            self.assertEqual(z.attrs["rad_mode"], "ssrd")
            self.assertEqual(z.attrs["init_utc_hour"], NWP_INIT_UTC_HOUR)
            self.assertEqual(z.attrs["max_step_h"], NWP_FUT_MAX_STEP_H)
            self.assertEqual(z.attrs["preprocess_schema_version"], PREPROCESS_SCHEMA_VERSION)
            self.assertEqual(z["init_date"].shape, (n_days,))
            self.assertEqual(list(z["lead"][:]), list(range(1, 11)))
            for v in NWP_GEE_VARS:
                self.assertEqual(z[v].shape, (n_days, 10, h, w))

            tp_0_0 = z["nwp_tp"][0, 0]
            self.assertTrue(np.isnan(tp_0_0[0, 0]))
            self.assertAlmostEqual(float(tp_0_0[1, 1]), 5.0, places=4)
            self.assertAlmostEqual(float(z["nwp_ssrd"][n_days - 1, 9, 0, 0]), 255.0, places=4)

            # 3. Duplicate (init_date, lead, var) must raise AND preserve prior valid Zarr
            p_dup = src_dir / f"nwp_gfs_{region}_dup.tif"
            _write_nwp_tif(p_dup, region, _valid_lead_bands(region, "20180801", 1))
            with self.assertRaises(ValueError):
                ingest_nwp_gfs_gee(region, src_dir=src_dir, out_dir=out_dir, strict_completeness=False)
            z_after = zarr.open_group(str(out_dir / "nwp_daily.zarr"), mode="r")
            self.assertAlmostEqual(float(z_after["nwp_tp"][0, 0, 1, 1]), 5.0, places=4)
            p_dup.unlink()

            # 4. Dewpoint > T2m physical inconsistency must be rejected
            p_bad_d2m = src_dir / f"nwp_gfs_{region}_bad_d2m.tif"
            _write_nwp_tif(
                p_bad_d2m,
                region,
                _valid_lead_bands(region, "20180802", 1, t2m=290.0, d2m=292.0),
            )
            with self.assertRaises(ValueError):
                ingest_nwp_gfs_gee(region, src_dir=src_dir, out_dir=out_dir, strict_completeness=False)
            p_bad_d2m.unlink()

            # 5. All-NaN outage init_date rejected by default, accepted when whitelisted
            p_nan = src_dir / f"nwp_gfs_{region}_nan_day.tif"
            nan_bands = [
                (name, np.full((h, w), GEE_NODATA_VALUE, dtype=np.float32))
                for name, _ in _valid_lead_bands(region, "20190314", 3)
            ]
            _write_nwp_tif(p_nan, region, nan_bands)
            with self.assertRaises(ValueError):
                ingest_nwp_gfs_gee(
                    region, src_dir=src_dir, out_dir=out_dir, strict_completeness=False, max_all_nan_slices=0
                )
            rep_ok = ingest_nwp_gfs_gee(
                region,
                src_dir=src_dir,
                out_dir=out_dir,
                strict_completeness=False,
                max_all_nan_slices=0,
                allowed_missing_init_dates={"2019-03-14"},
            )
            self.assertEqual(rep_ok["vars"]["nwp_tp"]["n_all_nan_slices_read"], 1)
            self.assertEqual(rep_ok["vars"]["nwp_tp"]["n_all_nan_slices_by_lead"]["l03"], 1)
            p_nan.unlink()

            # 6. Missing explicit NoData tag must be rejected
            p_no_nd = src_dir / f"nwp_gfs_{region}_no_nd.tif"
            _write_nwp_tif(p_no_nd, region, _valid_lead_bands(region, "20180803", 1), nodata=None)
            with self.assertRaises(ValueError):
                ingest_nwp_gfs_gee(region, src_dir=src_dir, out_dir=out_dir, strict_completeness=False)


if __name__ == "__main__":
    unittest.main()
