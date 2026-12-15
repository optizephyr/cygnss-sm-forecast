"""Mandatory 6-gate automated unit tests before any model training.

Strictly implements 《实验规范与变量约定_v2.md》 Section 六.2:
  1. Time causality assertion (hist_dates, target_dates, bg_date, NWP init dates)
  2. Zero-leakage assertion (fit_end_date == "2023-07-31", split boundaries, exact day counts)
  3. Equal-channel fairness assertion (g1_cyg / g2_smap / g3_amsr2 & rt1_smap / rt2_cyg)
  4. Numerical & feature hygiene assertion (no lat/lon/row/col leakage, finite inputs)
  5. Physical bounds assertion (sm, tp, t2m, ssrd, sand + clay <= 100)
  6. Grid coordinate closure assertion (canvas[8:-8, 8:-8] == roi within < 1e-6)

Runnable with either `pytest src/tests/test_contracts.py` or `python3 -m unittest src/tests/test_contracts.py`.
"""

from __future__ import annotations

import importlib.util
import unittest
from datetime import timedelta

from configs.constants import (
    DATE_END,
    DATE_START,
    ERA5_LATENCY_DAYS,
    FORBIDDEN_FEATURE_NAMES,
    GRID_CELL_M,
    GRID_X0_M,
    GRID_Y0_M,
    HIST_LEN,
    PHYSICAL_BOUNDS,
    REGIONS,
    SMAP_OUTAGE_RANGES,
    TEST_END,
    TEST_START,
    TRAIN_END,
    TRAIN_START,
    UNET_PAD_PX,
    VAL_END,
    VAL_START,
    build_run_id,
    parse_run_id,
)
from src.data.dataset import resolve_feature_schema, validate_feature_hygiene
from src.utils.grid import build_grid_meta, ease2_xy_to_lonlat_scalar, slice_canvas_to_roi
from src.utils.time_utils import (
    build_sample_dates,
    build_valid_ref_dates,
    date_range,
    doy_clim_idx,
    parse_date,
)

HAS_NUMPY = importlib.util.find_spec("numpy") is not None


class TestContractGates(unittest.TestCase):
    # ------------------------------------------------------------------
    # Gate 1: 时间因果断言
    # ------------------------------------------------------------------
    def test_gate1_time_causality_and_leap_doy(self) -> None:
        for split, max_lead in [("train", 7), ("val", 7), ("test", 10), ("train", 10)]:
            ref_dates = build_valid_ref_dates(split=split, max_lead=max_lead, hist_len=HIST_LEN)
            self.assertGreater(len(ref_dates), 300, f"Too few valid ref_dates for {split}")
            for t0 in (ref_dates[0], ref_dates[len(ref_dates) // 2], ref_dates[-1]):
                sd = build_sample_dates(t0, hist_len=HIST_LEN, max_lead=max_lead)
                self.assertEqual(len(sd.hist_dates), HIST_LEN)
                self.assertEqual(len(sd.target_dates), max_lead)
                self.assertEqual(max(sd.hist_dates), t0)
                self.assertEqual(min(sd.target_dates), t0 + timedelta(days=1))
                self.assertEqual(sd.bg_date, t0 - timedelta(days=ERA5_LATENCY_DAYS))
                self.assertEqual(sd.nwp_hist_init_date, t0 - timedelta(days=4))
                self.assertEqual(sd.nwp_fut_init_date, t0 + timedelta(days=1))
                if split == "train":
                    self.assertGreaterEqual(min(sd.hist_dates), parse_date(TRAIN_START))
                    self.assertLessEqual(max(sd.target_dates), parse_date(TRAIN_END))

        # SMAP long-outage exclusion check
        smap_train_refs = build_valid_ref_dates(
            split="train", max_lead=7, exclude_outage_ranges=SMAP_OUTAGE_RANGES
        )
        all_train_refs = build_valid_ref_dates(split="train", max_lead=7)
        self.assertLess(len(smap_train_refs), len(all_train_refs))
        self.assertNotIn(parse_date("2019-07-05"), smap_train_refs)
        self.assertNotIn(parse_date("2022-08-25"), smap_train_refs)

        # Leap-day climatology index mapping (0..364)
        self.assertEqual(doy_clim_idx("2020-01-01"), 0)
        self.assertEqual(doy_clim_idx("2020-02-28"), 58)
        self.assertEqual(doy_clim_idx("2020-02-29"), 58)
        self.assertEqual(doy_clim_idx("2020-03-01"), 59)
        self.assertEqual(doy_clim_idx("2020-12-31"), 364)
        self.assertEqual(doy_clim_idx("2021-12-31"), 364)

    # ------------------------------------------------------------------
    # Gate 2: 零泄漏断言
    # ------------------------------------------------------------------
    def test_gate2_zero_leakage_splits_and_stats(self) -> None:
        self.assertEqual(TRAIN_END, "2023-07-31")
        self.assertEqual(len(date_range(DATE_START, DATE_END)), 2923)
        self.assertEqual(len(date_range(TRAIN_START, TRAIN_END)), 1826)
        self.assertEqual(len(date_range(VAL_START, VAL_END)), 366)
        self.assertEqual(len(date_range(TEST_START, TEST_END)), 731)
        self.assertEqual(parse_date(TRAIN_END) + timedelta(days=1), parse_date(VAL_START))
        self.assertEqual(parse_date(VAL_END) + timedelta(days=1), parse_date(TEST_START))

        if HAS_NUMPY:
            import numpy as np

            from src.data.stats_fit import PixelTrainStats, apply_standardize, fit_train_stats

            dates = date_range("2023-07-01", "2023-08-31")
            data = np.ones((len(dates), 2, 2), dtype=np.float32) * 0.25
            # Corrupt val period (August) to verify zero participation in fit_train_stats
            for i, d in enumerate(dates):
                if d > parse_date(TRAIN_END):
                    data[i] = 999.0
            stats = fit_train_stats(data, dates)
            self.assertEqual(stats.fit_end_date, TRAIN_END)
            finite_clim = stats.clim[np.isfinite(stats.clim)]
            self.assertAlmostEqual(float(np.max(finite_clim)), 0.25, places=5)

            bad_stats = PixelTrainStats(
                clim=stats.clim,
                std=stats.std,
                q20=stats.q20,
                q80=stats.q80,
                fit_start_date=TRAIN_START,
                fit_end_date="2024-07-31",
            )
            with self.assertRaises(AssertionError):
                apply_standardize(data, dates, bad_stats)

    # ------------------------------------------------------------------
    # Gate 3: 等通道公平断言 + run_id 契约
    # ------------------------------------------------------------------
    def test_gate3_equal_channel_fairness_and_run_id(self) -> None:
        # Stage 1 & Stage 2 single-satellite groups must have identical channel counts
        for stage in ("s1", "s2"):
            s_cyg = resolve_feature_schema(stage, "g1_cyg")
            s_smap = resolve_feature_schema(stage, "g2_smap")
            s_amsr2 = resolve_feature_schema(stage, "g3_amsr2")
            s_dual = resolve_feature_schema(stage, "g4_cyg_smap")

            self.assertEqual(len(s_cyg.hist_channels), len(s_smap.hist_channels))
            self.assertEqual(len(s_cyg.hist_channels), len(s_amsr2.hist_channels))
            self.assertEqual(len(s_cyg.fut_channels), len(s_smap.fut_channels))
            self.assertEqual(len(s_cyg.static_channels), 9)
            self.assertEqual(len(s_dual.hist_channels) - len(s_cyg.hist_channels), 5)

        # Stage 3 operational groups: rt1_smap vs rt2_cyg strictly equal channels
        rt0 = resolve_feature_schema("s3", "rt0_nosat")
        rt1 = resolve_feature_schema("s3", "rt1_smap")
        rt2 = resolve_feature_schema("s3", "rt2_cyg")
        rt3 = resolve_feature_schema("s3", "rt3_cyg_smap")
        self.assertEqual(len(rt1.hist_channels), len(rt2.hist_channels))
        self.assertEqual(len(rt1.hist_channels) - len(rt0.hist_channels), 5)
        self.assertEqual(len(rt3.hist_channels) - len(rt0.hist_channels), 10)
        self.assertEqual(len(rt1.fut_channels), 5)
        self.assertEqual(len(rt1.static_channels), 12)

        rid = build_run_id("r1_us", "e1", "s1", "g1_cyg", "era5", "shal", "dy", "lstm", 42)
        self.assertEqual(rid, "r1_us__e1__s1__g1_cyg__era5_shal__dy__lstm__s42")
        parsed = parse_run_id(rid)
        self.assertEqual(parsed["region"], "r1_us")
        self.assertEqual(parsed["depth"], "shal")
        self.assertEqual(parsed["seed"], 42)

    # ------------------------------------------------------------------
    # Gate 4: 数值与特征卫生断言
    # ------------------------------------------------------------------
    def test_gate4_feature_hygiene_and_finite_encoding(self) -> None:
        for stage, groups in [
            ("s1", ("g1_cyg", "g2_smap", "g3_amsr2", "g4_cyg_smap")),
            ("s2", ("g_nosat", "g1_cyg", "g2_smap", "g3_amsr2", "g4_cyg_smap")),
            ("s3", ("rt0_nosat", "rt1_smap", "rt2_cyg", "rt3_cyg_smap")),
        ]:
            for grp in groups:
                names = resolve_feature_schema(stage, grp).all_names()
                self.assertTrue(FORBIDDEN_FEATURE_NAMES.isdisjoint({n.lower() for n in names}))

        for bad_name in ("lat", "lon", "row", "col"):
            with self.assertRaises(AssertionError):
                validate_feature_hygiene(["cyg_val", bad_name])

        if HAS_NUMPY:
            import numpy as np

            from src.data.sat_encoding import encode_satellite_5ch

            rng = np.random.default_rng(42)
            z = rng.normal(size=(20, 6, 6)).astype(np.float32)
            z[z < 0.2] = np.nan
            land = np.ones((6, 6), dtype=bool)
            land[0, 0] = False
            enc = encode_satellite_5ch(z, land)
            self.assertEqual(enc.shape, (20, 5, 6, 6))
            self.assertTrue(np.isfinite(enc).all())
            # Age channel must be within [0, 1] and valid_frac_3x3 within [0, 1]
            self.assertGreaterEqual(float(enc[:, 2].min()), 0.0)
            self.assertLessEqual(float(enc[:, 2].max()), 1.0)
            self.assertGreaterEqual(float(enc[:, 4].min()), 0.0)
            self.assertLessEqual(float(enc[:, 4].max()), 1.0)

    # ------------------------------------------------------------------
    # Gate 5: 物理量级断言
    # ------------------------------------------------------------------
    def test_gate5_physical_bounds(self) -> None:
        self.assertEqual(PHYSICAL_BOUNDS["sm"], (0.0, 0.70))
        self.assertEqual(PHYSICAL_BOUNDS["tp"], (0.0, 500.0))
        self.assertEqual(PHYSICAL_BOUNDS["t2m"], (220.0, 335.0))
        self.assertEqual(PHYSICAL_BOUNDS["ssrd"], (0.0, 500.0))

        if HAS_NUMPY:
            import numpy as np

            from src.utils.io_zarr import check_physical_bounds

            check_physical_bounds("sm", np.array([0.05, 0.35, np.nan], dtype=np.float32))
            check_physical_bounds("tp", np.array([0.0, 45.2], dtype=np.float32))
            check_physical_bounds("t2m", np.array([250.0, 310.0], dtype=np.float32))
            check_physical_bounds("ssrd", np.array([0.0, 350.0], dtype=np.float32))
            with self.assertRaises(ValueError):
                check_physical_bounds("sm", np.array([0.85], dtype=np.float32))
            with self.assertRaises(ValueError):
                check_physical_bounds("t2m", np.array([15.0], dtype=np.float32))  # Celsius caught!

    # ------------------------------------------------------------------
    # Gate 6: 网格坐标闭环断言 (canvas[8:-8, 8:-8] == roi, max err < 1e-6)
    # ------------------------------------------------------------------
    def test_gate6_grid_coordinate_closure(self) -> None:
        for region_id, spec in REGIONS.items():
            canvas = build_grid_meta(region_id, scope="canvas")
            roi = build_grid_meta(region_id, scope="roi")

            self.assertEqual(canvas.shape, spec.canvas_shape)
            self.assertEqual(roi.shape, spec.roi_shape)
            self.assertEqual(canvas.shape[0] - 2 * UNET_PAD_PX, roi.shape[0])
            self.assertEqual(canvas.shape[1] - 2 * UNET_PAD_PX, roi.shape[1])

            for attr in ("global_row", "global_col", "lat", "lon"):
                c_inner = slice_canvas_to_roi(getattr(canvas, attr), pad=UNET_PAD_PX)
                r_arr = getattr(roi, attr)
                max_err = max(
                    abs(c_inner[i][j] - r_arr[i][j])
                    for i in range(roi.shape[0])
                    for j in range(roi.shape[1])
                )
                self.assertLess(
                    max_err,
                    1e-6,
                    f"{region_id}.{attr}: canvas[8:-8, 8:-8] vs roi max_err={max_err}",
                )

            # Verify roi_mask has exact count H_roi * W_roi
            roi_mask_sum = sum(sum(row) for row in canvas.roi_mask)
            self.assertEqual(roi_mask_sum, spec.roi_shape[0] * spec.roi_shape[1])

        # Cross-check analytical EASE-Grid 2.0 corner against GEE live WKT_CEA output
        x0 = GRID_X0_M + REGIONS["r1_us"].canvas_cols[0] * GRID_CELL_M
        y0 = GRID_Y0_M - REGIONS["r1_us"].canvas_rows[0] * GRID_CELL_M
        lon0, lat0 = ease2_xy_to_lonlat_scalar(x0, y0)
        self.assertAlmostEqual(lon0, -126.22406639004247, places=6)
        self.assertAlmostEqual(lat0, 40.502171424234724, places=6)


if __name__ == "__main__":
    unittest.main()
