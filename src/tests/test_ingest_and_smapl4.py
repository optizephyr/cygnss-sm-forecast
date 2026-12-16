"""Comprehensive unit tests for strict/atomic GEE GeoTIFF ingestion and native SMAP L4 4x4 pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import rasterio
import zarr
from rasterio.crs import CRS as RasterioCRS
from rasterio.transform import Affine

from configs.constants import (
    DATE_END,
    DATE_START,
    GEE_NODATA_VALUE,
    GRID_X0_M,
    GRID_Y0_M,
    PREPROCESS_SCHEMA_VERSION,
    REGIONS,
    STATIC_GEE_LEGACY_REQUIRED_BANDS,
)
from src.data.ingest_gee import _atomic_update_zarr, _ingest_daily_stack, ingest_static, run_ingest
from src.data.smap_l4_native import (
    SMAPL4_9KM_CELL_M,
    SMAPL4_9KM_NCOLS,
    SMAPL4_9KM_NROWS,
    SMAPL4_EXPECTED_UTC_TIMESTAMPS,
    aggregate_smapl4_day_4x4,
    aggregate_smapl4_day_4x4_with_flags,
    build_opendap_subset_url,
    group_granules_by_utc_date,
    ingest_smapl4_native_dir,
    parse_smapl4_filename_datetime,
    read_smapl4_granule_slice,
    region_9km_slice,
    verify_smapl4_9km_nesting,
    verify_smapl4_regional_nesting,
)
from src.utils.grid import expected_canvas_geotransform
from src.utils.time_utils import date_range

REPO_ROOT = Path(__file__).resolve().parents[2]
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


def _write_test_tif(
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
            if desc is not None:
                dst.set_band_description(idx, desc)


def _write_gee_smapl4_day(src: Path, region: str) -> None:
    img = np.full(REGIONS[region].canvas_shape, 0.25, dtype=np.float32)
    _write_test_tif(
        src / f"smapl4_{region}_y5.tif",
        region,
        [("20230715__smapl4_sm_surf", img), ("20230715__smapl4_sm_root", img)],
    )


def _write_native_day(
    dst_dir: Path,
    region: str,
    ymd: str,
    *,
    surf_val: float = 0.30,
    root_val: float = 0.40,
    root_peak: float | None = None,
) -> None:
    sl = region_9km_slice(region)
    x = GRID_X0_M + (np.arange(*sl.cols) + 0.5) * SMAPL4_9KM_CELL_M
    y = GRID_Y0_M - (np.arange(*sl.rows) + 0.5) * SMAPL4_9KM_CELL_M
    surf = np.full(sl.shape, surf_val, dtype=np.float32)
    root = np.full(sl.shape, root_val, dtype=np.float32)
    surf[:4, 4:8] = -9999.0  # ocean fill block
    if root_peak is not None:
        root[:4, :4] = root_peak
    for ts in SMAPL4_EXPECTED_UTC_TIMESTAMPS:
        fp = dst_dir / f"SMAP_L4_SM_gph_{ymd}T{ts}_Vv8010_001.{region}.nc4"
        with h5py.File(fp, "w") as f:
            f.create_dataset("x", data=x.astype(np.float32))
            f.create_dataset("y", data=y.astype(np.float32))
            grp = f.create_group("Geophysical_Data")
            for name, data in (("sm_surface", surf), ("sm_rootzone", root)):
                grp.create_dataset(name, data=data).attrs["_FillValue"] = np.float32(-9999.0)


class TestIngestGeeContracts(unittest.TestCase):
    def _make_valid_static_bands(
        self, region: str, *, ocean_val: float = GEE_NODATA_VALUE
    ) -> list[tuple[str, np.ndarray]]:
        h, w = REGIONS[region].canvas_shape
        ocean = np.zeros((h, w), dtype=bool)
        ocean[0, :5] = True

        def fill(val: float) -> np.ndarray:
            arr = np.full((h, w), val, dtype=np.float32)
            arr[ocean] = ocean_val
            return arr

        lf = np.full((h, w), 0.9, dtype=np.float32)
        lf[ocean] = 0.0
        return [
            ("elev_mean", fill(250.0)),
            ("elev_std", fill(35.0)),
            ("sand", fill(40.0)),
            ("clay", fill(25.0)),
            ("bdod", fill(1.35)),
            ("lai_clim", fill(2.1)),
            ("land_frac", lf),
            ("lake_cover", np.zeros((h, w), dtype=np.float32)),
            ("glacier_mask", np.zeros((h, w), dtype=np.float32)),
            ("era5_valid_frac", lf),
            ("st4_train_max", fill(285.0)),
        ]

    def test_static_ingest_nodata_ocean_version_and_crs_guard(self) -> None:
        region = "r3_cn"
        with tempfile.TemporaryDirectory() as td:
            src_dir, out_dir = Path(td) / "src", Path(td) / "out"
            src_dir.mkdir()
            out_dir.mkdir()

            tif = src_dir / f"static_{region}.tif"
            _write_test_tif(tif, region, self._make_valid_static_bands(region))
            summary = ingest_static(region, src_dir, out_dir)
            self.assertEqual(summary["schema_version"], PREPROCESS_SCHEMA_VERSION)

            g_static = zarr.open_group(str(out_dir / "static.zarr"), mode="r")
            self.assertEqual(g_static.attrs["preprocess_schema_version"], PREPROCESS_SCHEMA_VERSION)
            self.assertEqual(g_static["elev_mean"].attrs["preprocess_schema_version"], PREPROCESS_SCHEMA_VERSION)
            elev = g_static["elev_mean"][:]
            lf = g_static["land_frac"][:]
            # Ocean nodata (-9999) MUST become NaN (never 0 or -9999), while land_frac ocean stays 0.0
            self.assertTrue(np.isnan(elev[0, :5]).all())
            self.assertAlmostEqual(float(elev[5, 5]), 250.0, places=4)
            self.assertEqual(float(lf[0, 0]), 0.0)

            # Wrong CRS must be rejected AND must NOT overwrite the previously validated Zarr
            bad_wkt = RasterioCRS.from_epsg(3857).to_wkt()
            _write_test_tif(tif, region, self._make_valid_static_bands(region), crs_wkt=bad_wkt)
            with self.assertRaises(ValueError):
                ingest_static(region, src_dir, out_dir)
            g_after = zarr.open_group(str(out_dir / "static.zarr"), mode="r")
            self.assertAlmostEqual(float(g_after["elev_mean"][5, 5]), 250.0, places=4)

    def test_static_ingest_rejects_legacy_schema_and_implicit_nodata(self) -> None:
        region = "r3_cn"
        with tempfile.TemporaryDirectory() as td:
            src_dir, out_dir = Path(td) / "src", Path(td) / "out"
            src_dir.mkdir()
            out_dir.mkdir()
            tif = src_dir / f"static_{region}.tif"

            # 1. Legacy 7-band static (missing lake_cover/glacier_mask/era5_valid_frac/st4_train_max) MUST fail formally
            full_bands = self._make_valid_static_bands(region)
            legacy_bands = [b for b in full_bands if b[0] in STATIC_GEE_LEGACY_REQUIRED_BANDS]
            _write_test_tif(tif, region, legacy_bands, nodata=GEE_NODATA_VALUE)
            with self.assertRaises(ValueError):
                ingest_static(region, src_dir, out_dir)

            # 2. Full 11-band static with implicit nodata=None MUST fail formally
            full_nan_ocean = self._make_valid_static_bands(region, ocean_val=np.nan)
            _write_test_tif(tif, region, full_nan_ocean, nodata=None)
            with self.assertRaises(ValueError):
                ingest_static(region, src_dir, out_dir)

            # 3. Legacy 7-band static with nodata=None succeeds ONLY with explicit allow_legacy_schema=True
            legacy_nan_ocean = [b for b in full_nan_ocean if b[0] in STATIC_GEE_LEGACY_REQUIRED_BANDS]
            _write_test_tif(tif, region, legacy_nan_ocean, nodata=None)
            rep = ingest_static(region, src_dir, out_dir, allow_legacy_schema=True)
            self.assertEqual(rep["schema_version"], "legacy_v1")
            g = zarr.open_group(str(out_dir / "static.zarr"), mode="r")
            self.assertEqual(g.attrs["preprocess_schema_version"], "legacy_v1")

    def test_run_ingest_formal_met_5band_and_selective_legacy_era5_target(self) -> None:
        region = "r3_cn"
        h, w = REGIONS[region].canvas_shape
        with tempfile.TemporaryDirectory() as td:
            src_dir, out_dir = Path(td) / "src", Path(td) / "out"
            src_dir.mkdir()
            out_dir.mkdir()

            # Valid formal 11-band static
            _write_test_tif(src_dir / f"static_{region}.tif", region, self._make_valid_static_bands(region))

            # Legacy Float32-NaN era5_target (nodata=None)
            sm = np.full((h, w), 0.30, dtype=np.float32)
            sm[0, 0] = np.nan
            _write_test_tif(
                src_dir / f"era5_target_{region}_y1.tif",
                region,
                [
                    ("20180801__era5_sm_surf", sm),
                    ("20180801__era5_sm_shal", sm),
                    ("20180801__era5_sm_root", sm),
                ],
                nodata=None,
            )

            # Legacy 4-band era5_met (missing met_ssr)
            tp = np.full((h, w), 5.0, dtype=np.float32)
            t2m = np.full((h, w), 295.0, dtype=np.float32)
            d2m = np.full((h, w), 285.0, dtype=np.float32)
            ssrd = np.full((h, w), 220.0, dtype=np.float32)
            ssr = np.full((h, w), 175.0, dtype=np.float32)
            _write_test_tif(
                src_dir / f"era5_met_{region}_y1.tif",
                region,
                [
                    ("20180801__met_tp", tp),
                    ("20180801__met_t2m", t2m),
                    ("20180801__met_d2m", d2m),
                    ("20180801__met_ssrd", ssrd),
                ],
                nodata=GEE_NODATA_VALUE,
            )

            # Formal mode rejects nodata=None era5_target
            with self.assertRaises(ValueError):
                run_ingest(region, src_dir=src_dir, out_dir=out_dir, strict_completeness=False)

            # Even with allow_legacy_era5_target=True, 4-band era5_met (missing met_ssr) MUST fail!
            with self.assertRaises(ValueError):
                run_ingest(
                    region,
                    src_dir=src_dir,
                    out_dir=out_dir,
                    strict_completeness=False,
                    allow_legacy_era5_target=True,
                )

            # Once era5_met has all 5 formal bands, selective reuse of legacy era5_target succeeds
            _write_test_tif(
                src_dir / f"era5_met_{region}_y1.tif",
                region,
                [
                    ("20180801__met_tp", tp),
                    ("20180801__met_t2m", t2m),
                    ("20180801__met_d2m", d2m),
                    ("20180801__met_ssrd", ssrd),
                    ("20180801__met_ssr", ssr),
                ],
                nodata=GEE_NODATA_VALUE,
            )
            rep = run_ingest(
                region,
                src_dir=src_dir,
                out_dir=out_dir,
                strict_completeness=False,
                allow_legacy_era5_target=True,
            )
            self.assertIn("met_ssr", rep["era5_met"]["vars"])
            z_met = zarr.open_group(str(out_dir / "met_era5_daily.zarr"), mode="r")
            self.assertEqual(z_met.attrs["preprocess_schema_version"], PREPROCESS_SCHEMA_VERSION)
            z_tgt = zarr.open_group(str(out_dir / "target_daily.zarr"), mode="r")
            self.assertEqual(z_tgt.attrs["preprocess_schema_version"], "legacy_era5_target_v1")

    def test_daily_stack_completeness_duplicates_whole_day_nan_and_smapl4_gt090(self) -> None:
        region = "r3_cn"
        h, w = REGIONS[region].canvas_shape
        all_dates = date_range(DATE_START, DATE_END)
        self.assertEqual(len(all_dates), 2923)

        with tempfile.TemporaryDirectory() as td:
            src_dir, out_dir = Path(td) / "src", Path(td) / "out"
            src_dir.mkdir()
            out_dir.mkdir()

            base_arr = np.full((h, w), 0.30, dtype=np.float32)
            base_arr[0, 0] = GEE_NODATA_VALUE
            org_arr = np.full((h, w), 0.76, dtype=np.float32)  # Valid ERA5 organic soil > 0.70, <= 0.80

            p1 = src_dir / f"era5_target_{region}_y1.tif"
            p2 = src_dir / f"era5_target_{region}_y2.tif"
            _write_test_tif(
                p1, region,
                [("20180801__era5_sm_surf", base_arr), ("20180802__era5_sm_surf", org_arr)],
            )
            _write_test_tif(
                p2, region,
                [("20180803__era5_sm_surf", base_arr), ("20180804__era5_sm_surf", base_arr)],
            )

            # 1. Strict mode rejects missing yearly files (2 != 8)
            with self.assertRaises(ValueError):
                _ingest_daily_stack(
                    region, [p1, p2], ("era5_sm_surf",), out_dir / "target_daily.zarr",
                    {"era5_sm_surf": "sm_era5"}, strict_completeness=True,
                )

            # 2. Non-strict subset mode succeeds and accepts organic soil 0.76 under sm_era5
            rep = _ingest_daily_stack(
                region, [p1, p2], ("era5_sm_surf",), out_dir / "target_daily.zarr",
                {"era5_sm_surf": "sm_era5"}, strict_completeness=False,
            )
            self.assertEqual(rep["vars"]["era5_sm_surf"]["n_unique_dates_read"], 4)
            z = zarr.open_group(str(out_dir / "target_daily.zarr"), mode="r")
            self.assertTrue(np.isnan(z["era5_sm_surf"][0, 0, 0]))
            self.assertAlmostEqual(float(z["era5_sm_surf"][1, 5, 5]), 0.76, places=4)

            # 3. Duplicate (date, var) must raise AND preserve prior valid Zarr
            p_dup = src_dir / f"era5_target_{region}_y3_dup.tif"
            _write_test_tif(p_dup, region, [("20180801__era5_sm_surf", base_arr)])
            with self.assertRaises(ValueError):
                _ingest_daily_stack(
                    region, [p1, p_dup], ("era5_sm_surf",), out_dir / "target_daily.zarr",
                    {"era5_sm_surf": "sm_era5"}, strict_completeness=False,
                )
            z_after = zarr.open_group(str(out_dir / "target_daily.zarr"), mode="r")
            self.assertAlmostEqual(float(z_after["era5_sm_surf"][1, 5, 5]), 0.76, places=4)

            # 4. Malformed band name must raise (not silently skip)
            p_bad = src_dir / f"era5_target_{region}_bad.tif"
            _write_test_tif(p_bad, region, [("0_20180801_badname", base_arr)])
            with self.assertRaises(ValueError):
                _ingest_daily_stack(
                    region, [p_bad], ("era5_sm_surf",), out_dir / "target_daily.zarr",
                    {"era5_sm_surf": "sm_era5"}, strict_completeness=False,
                )

            # 5. 2-day file where Day 1 is valid and Day 2 is 100% NoData (whole-day all-NaN placeholder)
            # MUST be rejected by default (max_all_nan_days=0), even in non-strict mode!
            all_nodata = np.full((h, w), GEE_NODATA_VALUE, dtype=np.float32)
            p_2d = src_dir / f"era5_target_{region}_day2_nan.tif"
            _write_test_tif(
                p_2d, region,
                [("20180801__era5_sm_surf", base_arr), ("20180802__era5_sm_surf", all_nodata)],
            )
            with self.assertRaises(ValueError):
                _ingest_daily_stack(
                    region, [p_2d], ("era5_sm_surf",), out_dir / "target_daily.zarr",
                    {"era5_sm_surf": "sm_era5"}, strict_completeness=False,
                )
            # Explicitly whitelisting that missing date allows ingest and records n_all_nan_days_read == 1
            rep_allow = _ingest_daily_stack(
                region, [p_2d], ("era5_sm_surf",), out_dir / "target_daily.zarr",
                {"era5_sm_surf": "sm_era5"}, strict_completeness=False,
                allowed_missing_dates={"2018-08-02"},
            )
            self.assertEqual(rep_allow["vars"]["era5_sm_surf"]["n_all_nan_days_read"], 1)

            # 6. SMAP L4 >0.90 (e.g. 0.925) is accepted under [0.0, 1.0] and logs gt090 count
            smap_arr = np.full((h, w), 0.35, dtype=np.float32)
            smap_arr[3, 3] = 0.925
            p_smap = src_dir / f"smapl4_{region}_y1.tif"
            _write_test_tif(p_smap, region, [("20180801__smapl4_sm_root", smap_arr)])
            rep_smap = _ingest_daily_stack(
                region, [p_smap], ("smapl4_sm_root",), out_dir / "target_daily.zarr",
                {"smapl4_sm_root": "sm_smapl4"}, strict_completeness=False,
            )
            self.assertEqual(rep_smap["vars"]["smapl4_sm_root"]["n_px_gt090"], 1)
            self.assertEqual(rep_smap["vars"]["smapl4_sm_root"]["n_days_gt090"], 1)

            # 7. require_smapl4=True raises when smapl4 files are absent (even with skip_missing=True)
            empty_src = Path(td) / "empty_src"
            empty_src.mkdir()
            with self.assertRaises(FileNotFoundError):
                run_ingest(region, src_dir=empty_src, out_dir=out_dir, skip_missing=True, require_smapl4=True)

    def test_real_r3_cn_static_matches_schema_contract(self) -> None:
        real_src = REPO_ROOT / "data/raw/gee_exports/cygnss_36km_r3_cn"
        tif_path = real_src / "static_r3_cn.tif"
        if not tif_path.is_file():
            self.skipTest("Real static_r3_cn.tif not present")
        with rasterio.open(tif_path) as src:
            is_formal = src.count >= 11 and src.nodata is not None and abs(float(src.nodata) - GEE_NODATA_VALUE) < 1e-3
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "out"
            out_dir.mkdir()
            if is_formal:
                rep = ingest_static("r3_cn", real_src, out_dir)
                self.assertEqual(rep["schema_version"], PREPROCESS_SCHEMA_VERSION)
            else:
                with self.assertRaises(ValueError):
                    ingest_static("r3_cn", real_src, out_dir)
                rep = ingest_static("r3_cn", real_src, out_dir, allow_legacy_schema=True)
                self.assertEqual(rep["schema_version"], "legacy_v1")


class TestSmapL4Native4x4(unittest.TestCase):
    def test_exact_9km_nesting_and_regional_slices(self) -> None:
        x = GRID_X0_M + (np.arange(SMAPL4_9KM_NCOLS, dtype=np.float64) + 0.5) * SMAPL4_9KM_CELL_M
        y = GRID_Y0_M - (np.arange(SMAPL4_9KM_NROWS, dtype=np.float64) + 0.5) * SMAPL4_9KM_CELL_M
        verify_smapl4_9km_nesting(x, y)

        # Shifted or 9024.13 m non-nested spacing must be rejected
        x_bad = GRID_X0_M + (np.arange(SMAPL4_9KM_NCOLS, dtype=np.float64) + 0.5) * 9024.13
        with self.assertRaises(ValueError):
            verify_smapl4_9km_nesting(x_bad, y)

        for region, exp_r, exp_c, exp_shape in [
            ("r1_us", (284, 504), (576, 1160), (220, 584)),
            ("r2_au", (932, 1340), (3092, 3624), (408, 532)),
            ("r3_cn", (284, 596), (2988, 3280), (312, 292)),
        ]:
            sl = region_9km_slice(region)
            self.assertEqual(sl.rows, exp_r)
            self.assertEqual(sl.cols, exp_c)
            self.assertEqual(sl.shape, exp_shape)
            verify_smapl4_regional_nesting(x[sl.cols[0] : sl.cols[1]], y[sl.rows[0] : sl.rows[1]], region)

    def test_independent_layer_coverage_8step_and_gt090_flags(self) -> None:
        # 1 x 3 grid of 36km cells -> 4 x 12 grid of 9km subpixels, 8 steps
        surf = np.full((8, 4, 12), np.nan, dtype=np.float32)
        root = np.full((8, 4, 12), np.nan, dtype=np.float32)

        # Cell (0, 0): surf has 15/16 valid (0.30), root has only 1/16 valid (0.40).
        surf[:, 0:4, 0:4] = 0.30
        surf[0, 0, 0] = 0.93
        surf[1, 0, 0] = np.nan  # incomplete subpixel in an otherwise valid block
        root[:, 0, 0] = 0.40

        # Cell (0, 1): surf has only 1/16 valid (0.30), root has 16/16 valid with 1 subpixel having
        # a SINGLE 3h step = 0.93 and remaining 7 steps = 0.30 (9km daily mean = 0.37875 <= 0.90!) -> r_flag MUST be 1!
        surf[:, 0, 4] = 0.30
        root[:, 0:4, 4:8] = 0.30
        root[0, 0, 4] = 0.93

        # Cell (0, 2): 8/16 valid for both, EXCEPT 1 subpixel in surf misses 1 of 8 steps -> drops to 7/16 -> masked!
        surf[:, 0:2, 8:12] = 0.25
        surf[0, 0, 8] = np.nan
        surf[0, 0, 9] = 0.93  # complete subpixel in a rejected block
        root[:, 0:2, 8:12] = 0.35

        s36, r36, s_flag, r_flag = aggregate_smapl4_day_4x4_with_flags(
            surf, root, timestamps_hhmmss=SMAPL4_EXPECTED_UTC_TIMESTAMPS
        )
        self.assertEqual(s36.shape, (1, 3))
        self.assertAlmostEqual(float(s36[0, 0]), 0.30, places=5)
        self.assertEqual(int(s_flag[0, 0]), 0)
        self.assertTrue(np.isnan(r36[0, 0]))

        self.assertTrue(np.isnan(s36[0, 1]))
        sub_mean = (0.93 + 7 * 0.30) / 8.0
        expected_r1 = (15 * 0.30 + sub_mean) / 16.0
        self.assertLess(expected_r1, 0.90)
        self.assertAlmostEqual(float(r36[0, 1]), expected_r1, places=5)
        self.assertEqual(int(s_flag[0, 1]), 0)
        self.assertEqual(int(r_flag[0, 1]), 1)

        self.assertTrue(np.isnan(s36[0, 2]))  # 7/16 < 50%
        self.assertEqual(int(s_flag[0, 2]), 0)
        self.assertAlmostEqual(float(r36[0, 2]), 0.35, places=5)  # 8/16 == 50%
        self.assertEqual(int(r_flag[0, 2]), 0)

        # Incomplete timestamps must raise
        with self.assertRaises(ValueError):
            aggregate_smapl4_day_4x4(surf, root, timestamps_hhmmss=SMAPL4_EXPECTED_UTC_TIMESTAMPS[:-1])

    def test_filename_parsing_grouping_and_opendap_url(self) -> None:
        ymd, hms = parse_smapl4_filename_datetime("SMAP_L4_SM_gph_20230715T013000_Vv8010_001.h5")
        self.assertEqual((ymd, hms), ("20230715", "013000"))

        with self.assertRaises(ValueError):
            parse_smapl4_filename_datetime("invalid_filename.h5")

        p1 = Path("SMAP_L4_SM_gph_20230715T013000_Vv8010_001.h5")
        p2 = Path("SMAP_L4_SM_gph_20230715T043000_Vv8010_001.h5")
        p_dup = Path("copy_20230715T013000.nc4")
        grouped = group_granules_by_utc_date([p2, p1])
        self.assertEqual([t for t, _ in grouped["20230715"]], ["013000", "043000"])
        with self.assertRaises(ValueError):
            group_granules_by_utc_date([p1, p_dup])

        url = build_opendap_subset_url(
            "https://opendap.earthdata.nasa.gov/collections/C1/granules/SMAP_L4_SM_gph_20230715T013000_Vv8010_001.h5",
            "r3_cn",
        )
        self.assertIn(".dap.nc4?dap4.ce=", url)
        self.assertIn("/x[2988:3279]", url)
        self.assertIn("/y[284:595]", url)
        self.assertIn("/Geophysical_Data/sm_surface[284:595][2988:3279]", url)
        self.assertIn("/Geophysical_Data/sm_rootzone[284:595][2988:3279]", url)

    def test_native_end_to_end_ingest_atomic_and_all_nan_guard(self) -> None:
        region = "r3_cn"

        with tempfile.TemporaryDirectory() as td:
            src_dir, out_dir = Path(td) / "native", Path(td) / "out"
            src_dir.mkdir()
            out_dir.mkdir()

            # Pre-seed target_daily.zarr with era5_sm_surf to confirm atomic preservation
            h_c, w_c = REGIONS[region].canvas_shape
            all_dates = date_range(DATE_START, DATE_END)
            era5_seed = np.full((len(all_dates), h_c, w_c), 0.27, dtype=np.float32)
            _atomic_update_zarr(
                out_dir / "target_daily.zarr",
                {"era5_sm_surf": (era5_seed, "float32", None)},
                preserve_existing=False,
            )

            _write_native_day(src_dir, region, "20230715", surf_val=0.31, root_val=0.42, root_peak=0.92)

            # Strict mode rejects 1-day directory (1 != 2923)
            with self.assertRaises(ValueError):
                ingest_smapl4_native_dir(region, src_dir, out_dir=out_dir, strict_completeness=True)

            # Non-strict mode ingests 2023-07-15 cleanly and preserves era5_sm_surf
            rep = ingest_smapl4_native_dir(region, src_dir, out_dir=out_dir, strict_completeness=False)
            self.assertEqual(rep["n_days_processed"], 1)
            z = zarr.open_group(str(out_dir / "target_daily.zarr"), mode="r")
            idx = next(i for i, d in enumerate(all_dates) if d.isoformat() == "2023-07-15")
            self.assertAlmostEqual(float(z["era5_sm_surf"][idx, 2, 2]), 0.27, places=4)
            self.assertAlmostEqual(float(z["smapl4_sm_surf"][idx, 0, 0]), 0.31, places=4)
            self.assertTrue(np.isnan(z["smapl4_sm_surf"][idx, 0, 1]))
            self.assertAlmostEqual(float(z["smapl4_sm_root"][idx, 0, 0]), 0.92, places=4)
            self.assertEqual(int(z["smapl4_root_gt090_flag"][idx, 0, 0]), 1)
            self.assertEqual(int(z["smapl4_root_gt090_flag"][idx, 2, 2]), 0)

            # Adding an all-NaN day (2023-07-16 filled with -9999) MUST be rejected by default
            _write_native_day(src_dir, region, "20230716", surf_val=-9999.0, root_val=-9999.0)
            with self.assertRaises(ValueError):
                ingest_smapl4_native_dir(region, src_dir, out_dir=out_dir, strict_completeness=False)

    def test_surface_only_3h_peak_count_is_persisted(self) -> None:
        region = "r3_cn"
        with tempfile.TemporaryDirectory() as td:
            src = Path(td)
            _write_native_day(src, region, "20230715")
            with h5py.File(next(src.glob("*T013000*.nc4")), "r+") as f:
                f["Geophysical_Data/sm_surface"][0, 0] = 0.93
            report = ingest_smapl4_native_dir(region, src, out_dir=src / "out", strict_completeness=False)
            z = zarr.open_group(report["zarr_path"], mode="r")
            key = "n_36km_blocks_any_3h_gt090"
            for name, expected in (("smapl4_sm_surf", 1), ("smapl4_sm_root", 0)):
                self.assertEqual(report["vars"][name][key], expected)
                self.assertEqual(z[name].attrs[key], expected)
                self.assertEqual(z[name].attrs["n_36km_px_gt090"], 0)

    def test_unlabelled_smapl4_requires_explicit_switch(self) -> None:
        region = "r3_cn"
        with tempfile.TemporaryDirectory() as td:
            src, out = Path(td) / "src", Path(td) / "out"
            src.mkdir()
            _write_native_day(src, region, "20230715")
            _write_gee_smapl4_day(src, region)
            # Older GEE exports have SMAP arrays but no group-level source.
            path = out / "target_daily.zarr"
            legacy = zarr.open_group(str(path), mode="w")
            for name in ("smapl4_sm_surf", "smapl4_sm_root"):
                legacy.create_dataset(name, data=np.array([0.25], dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "--force-smapl4-source-switch"):
                ingest_smapl4_native_dir(region, src, out_dir=out, strict_completeness=False)
            with self.assertRaisesRegex(ValueError, "--force-smapl4-source-switch"):
                run_ingest(region, src_dir=src, out_dir=out, skip_missing=True, smapl4_source="gee")
            self.assertEqual(zarr.open_group(str(path), mode="r")["smapl4_sm_root"][0], 0.25)
            ingest_smapl4_native_dir(
                region, src, out_dir=out, strict_completeness=False, force_smapl4_source_switch=True
            )
            self.assertEqual(zarr.open_group(str(path), mode="r").attrs["smapl4_source"], "native_nsidc_4x4")

    def test_native_rechecks_source_if_gee_commits_during_aggregation(self) -> None:
        region = "r3_cn"
        with tempfile.TemporaryDirectory() as td:
            src, out = Path(td) / "src", Path(td) / "out"
            src.mkdir()
            _write_native_day(src, region, "20230715")
            _write_gee_smapl4_day(src, region)

            # Schedule a real GEE commit at the first granule read, without relying on timing.
            def read_with_gee_commit(path, *args, **kwargs):
                if "T013000" in path.name:
                    run_ingest(
                        region, src_dir=src, out_dir=out, skip_missing=True,
                        smapl4_source="gee", strict_completeness=False,
                    )
                return read_smapl4_granule_slice(path, *args, **kwargs)

            with patch("src.data.smap_l4_native.read_smapl4_granule_slice", read_with_gee_commit):
                with self.assertRaisesRegex(ValueError, "--force-smapl4-source-switch"):
                    ingest_smapl4_native_dir(region, src, out_dir=out, strict_completeness=False)
            z = zarr.open_group(str(out / "target_daily.zarr"), mode="r")
            self.assertEqual(z.attrs["smapl4_source"], "gee_area_weighted")
            self.assertNotIn("smapl4_root_gt090_flag", z)

    def test_smapl4_source_isolation_prevents_silent_gee_overwrite(self) -> None:
        region = "r3_cn"
        h_c, w_c = REGIONS[region].canvas_shape
        all_dates = date_range(DATE_START, DATE_END)
        idx = next(i for i, d in enumerate(all_dates) if d.isoformat() == "2023-07-15")

        with tempfile.TemporaryDirectory() as td:
            native_dir, gee_dir, out_dir = Path(td) / "native", Path(td) / "gee", Path(td) / "out"
            native_dir.mkdir()
            gee_dir.mkdir()
            out_dir.mkdir()

            # 1. Ingest native 4x4 SMAP L4 (root=0.925 at (0,0), flag=1)
            _write_native_day(native_dir, region, "20230715", root_peak=0.925)
            ingest_smapl4_native_dir(region, native_dir, out_dir=out_dir, strict_completeness=False)

            # 2. Drop a GEE smapl4 GeoTIFF (root=0.25) into gee_dir and run default run_ingest (smapl4_source='none')
            _write_gee_smapl4_day(gee_dir, region)
            run_ingest(region, src_dir=gee_dir, out_dir=out_dir, skip_missing=True, strict_completeness=False)

            z = zarr.open_group(str(out_dir / "target_daily.zarr"), mode="r")
            self.assertEqual(z.attrs["smapl4_source"], "native_nsidc_4x4")
            self.assertAlmostEqual(float(z["smapl4_sm_root"][idx, 0, 0]), 0.925, places=4)
            self.assertIn("smapl4_root_gt090_flag", z)

            # 3. Reject source conflicts before any other product can be committed.
            gee_sm = np.full((h_c, w_c), 0.25, dtype=np.float32)
            _write_test_tif(
                gee_dir / f"era5_target_{region}_y5.tif",
                region,
                [(f"20230715__era5_sm_{layer}", gee_sm) for layer in ("surf", "shal", "root")],
            )
            with self.assertRaisesRegex(ValueError, "--force-smapl4-source-switch"):
                run_ingest(
                    region,
                    src_dir=gee_dir,
                    out_dir=out_dir,
                    skip_missing=True,
                    smapl4_source="gee",
                    strict_completeness=False,
                )

            self.assertNotIn("era5_sm_root", zarr.open_group(str(out_dir / "target_daily.zarr"), mode="r"))

            # 4. Explicit force_smapl4_source_switch=True switches source cleanly and removes stale native flag
            run_ingest(
                region,
                src_dir=gee_dir,
                out_dir=out_dir,
                skip_missing=True,
                smapl4_source="gee",
                force_smapl4_source_switch=True,
                strict_completeness=False,
            )
            z2 = zarr.open_group(str(out_dir / "target_daily.zarr"), mode="r")
            self.assertEqual(z2.attrs["smapl4_source"], "gee_area_weighted")
            self.assertAlmostEqual(float(z2["era5_sm_root"][idx, 0, 0]), 0.25, places=4)
            self.assertEqual(z2["smapl4_sm_root"].attrs["source"], "gee_smapl4_area_weighted")
            self.assertAlmostEqual(float(z2["smapl4_sm_root"][idx, 0, 0]), 0.25, places=4)
            self.assertNotIn("smapl4_root_gt090_flag", z2)

            # 5. Reverse native ingest without force flag MUST also refuse overwriting GEE source
            with self.assertRaises(ValueError):
                ingest_smapl4_native_dir(region, native_dir, out_dir=out_dir, strict_completeness=False)
            ingest_smapl4_native_dir(
                region,
                native_dir,
                out_dir=out_dir,
                strict_completeness=False,
                force_smapl4_source_switch=True,
            )
            z3 = zarr.open_group(str(out_dir / "target_daily.zarr"), mode="r")
            self.assertEqual(z3.attrs["smapl4_source"], "native_nsidc_4x4")
            self.assertIn("smapl4_root_gt090_flag", z3)

    def test_real_native_hdf5_granule_slice_if_present(self) -> None:
        h5_path = REPO_ROOT / "data/raw/smap_l4_v8/SMAP_L4_SM_gph_20230715T013000_Vv8010_001.h5"
        if not h5_path.is_file():
            self.skipTest("Real native SPL4SMGP HDF5 granule not present")
        for region, exp_gt090 in [("r1_us", 114), ("r2_au", 15), ("r3_cn", 54)]:
            s, r = read_smapl4_granule_slice(h5_path, region, verify_nesting=True)
            self.assertEqual(s.shape, region_9km_slice(region).shape)
            self.assertEqual(r.shape, region_9km_slice(region).shape)
            self.assertEqual(int((np.isfinite(r) & (r > 0.90)).sum()), exp_gt090)


if __name__ == "__main__":
    unittest.main()
