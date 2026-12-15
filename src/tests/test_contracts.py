"""Mandatory 6-gate automated unit tests before any model training.

Strictly implements 《实验规范与变量约定_v2.md》（v2.1 审阅修订版） Section 六:
  1. Time causality, exact ref_date counts, calibration isolation, and TIGGE 12Z/252h contract
  2. Zero-leakage assertion (fit_end_date == "2023-07-31", seasonal q20_doy/q80_doy, calib overlap)
  3. Equal-channel fairness (S1/S2 Exp3 2x2 A/B/C/D / S3) & legal (target, depth) enforcement
  4. Numerical & feature hygiene + fixed-calendar satellite latency masking
  5. Physical bounds, AMSR2 percent->volumetric guard, precip error & same-station tendency checks
  6. Grid coordinate closure, strict center bounds, U-Net <400k params & 100% ROI tile coverage

Runnable with either `pytest src/tests/test_contracts.py` or `python3 -m unittest src/tests/test_contracts.py`.
"""

from __future__ import annotations

import importlib.util
import unittest
from collections import Counter
from datetime import timedelta
from pathlib import Path

from configs.constants import (
    CYGNSS_CALIB_END,
    DATE_END,
    DATE_START,
    DECODER_TIME_FEATURE_NAMES,
    ERA5_LATENCY_DAYS,
    FORBIDDEN_FEATURE_NAMES,
    GRID_CELL_M,
    GRID_X0_M,
    GRID_Y0_M,
    HIST_LEN,
    NWP_FUT_MAX_STEP_H,
    NWP_HIST_MAX_STEP_H,
    NWP_INIT_UTC_HOUR,
    PHYSICAL_BOUNDS,
    REGIONS,
    SMAP_OUTAGE_RANGES,
    TEST_END,
    TEST_START,
    TRAIN_END,
    TRAIN_START,
    UNET_BASE_CH,
    UNET_CENTER_SIZE,
    UNET_PAD_PX,
    VAL_END,
    VAL_ISOLATED_START_BY_HIST,
    VAL_START,
    build_run_id,
    parse_run_id,
)
from src.data.dataset import resolve_feature_schema, validate_feature_hygiene
from src.data.download_nwp import build_tigge_request
from src.models.unet import count_unet_params_analytical, sliding_window_tile_coords
from src.utils.grid import (
    build_grid_meta,
    ease2_xy_to_lonlat_scalar,
    rowcol_to_xy_center,
    slice_canvas_to_roi,
)
from src.utils.time_utils import (
    build_sample_dates,
    build_valid_ref_dates,
    date_range,
    doy_clim_idx,
    parse_date,
    val_isolated_start_date,
)

HAS_NUMPY = importlib.util.find_spec("numpy") is not None


class TestContractGates(unittest.TestCase):
    # ------------------------------------------------------------------
    # Gate 1: 时间因果、精确样本日、标定隔离与 NWP 12Z/252h 断言
    # ------------------------------------------------------------------
    def test_gate1_time_causality_and_leap_doy(self) -> None:
        expected_counts = {
            ("train", 7): 1806,
            ("val", 7): 359,
            ("test", 7): 724,
            ("train", 10): 1803,
            ("val", 10): 356,
            ("test", 10): 721,
        }
        for (split, max_lead), exp_n in expected_counts.items():
            ref_dates = build_valid_ref_dates(split=split, max_lead=max_lead, hist_len=HIST_LEN)
            self.assertEqual(len(ref_dates), exp_n, f"Unexpected ref_date count for {(split, max_lead)}")
            for t0 in (ref_dates[0], ref_dates[len(ref_dates) // 2], ref_dates[-1]):
                sd = build_sample_dates(t0, hist_len=HIST_LEN, max_lead=max_lead)
                self.assertEqual(len(sd.hist_dates), HIST_LEN)
                self.assertEqual(len(sd.target_dates), max_lead)
                self.assertEqual(max(sd.hist_dates), t0)
                self.assertEqual(min(sd.target_dates), t0 + timedelta(days=1))
                self.assertEqual(sd.bg_date, t0 - timedelta(days=ERA5_LATENCY_DAYS))
                self.assertEqual(sd.nwp_init_utc_hour, NWP_INIT_UTC_HOUR)
                self.assertEqual(sd.nwp_hist_init_date, t0 - timedelta(days=ERA5_LATENCY_DAYS))
                self.assertEqual(sd.nwp_fut_init_date, t0)
                self.assertEqual(sd.nwp_hist_max_step_h, NWP_HIST_MAX_STEP_H)
                self.assertEqual(sd.nwp_fut_max_step_h, 12 + 24 * max_lead)
                if split == "train":
                    self.assertGreaterEqual(min(sd.hist_dates), parse_date(TRAIN_START))
                    self.assertLessEqual(max(sd.target_dates), parse_date(TRAIN_END))

        # SMAP long-outage exact training counts (1727 for 7d, 1724 for 10d)
        smap_train_7 = build_valid_ref_dates(
            split="train", max_lead=7, exclude_outage_ranges=SMAP_OUTAGE_RANGES
        )
        smap_train_10 = build_valid_ref_dates(
            split="train", max_lead=10, exclude_outage_ranges=SMAP_OUTAGE_RANGES
        )
        self.assertEqual(len(smap_train_7), 1727)
        self.assertEqual(len(smap_train_10), 1724)
        self.assertNotIn(parse_date("2019-07-05"), smap_train_7)
        self.assertNotIn(parse_date("2022-08-25"), smap_train_7)

        # Calibration-isolated validation start dates (hist_len 7/14/30 + 7d forward fill)
        for hlen, exp_iso in VAL_ISOLATED_START_BY_HIST.items():
            iso_dt = val_isolated_start_date(hist_len=hlen)
            self.assertEqual(iso_dt.isoformat(), exp_iso)
            val_iso = build_valid_ref_dates(split="val", max_lead=10, hist_len=hlen, min_ref_date=iso_dt)
            self.assertEqual(val_iso[0], iso_dt)

        # Leap-day climatology index mapping (0..364) and exact training DOY distribution
        self.assertEqual(doy_clim_idx("2020-01-01"), 0)
        self.assertEqual(doy_clim_idx("2020-02-28"), 58)
        self.assertEqual(doy_clim_idx("2020-02-29"), 58)
        self.assertEqual(doy_clim_idx("2020-03-01"), 59)
        self.assertEqual(doy_clim_idx("2020-12-31"), 364)
        self.assertEqual(doy_clim_idx("2021-12-31"), 364)

        train_doy_counts = Counter(doy_clim_idx(d) for d in date_range(TRAIN_START, TRAIN_END))
        self.assertEqual(train_doy_counts[58], 6)
        self.assertEqual(sum(1 for k, v in train_doy_counts.items() if k != 58 and v == 5), 364)

        # TIGGE request enforces 12Z/252h (or 00Z/264h) and defaults to standard TIGGE ssr(176)
        req = build_tigge_request("r1_us", "2024-08-01", "2024-08-02", Path("/tmp/test.grib2"))
        self.assertEqual(req["time"], "12:00:00")
        self.assertEqual(req["param"], "167/168/176/228228")
        self.assertTrue(req["step"].endswith(f"/{NWP_FUT_MAX_STEP_H}"))
        with self.assertRaises(ValueError):
            build_tigge_request("r1_us", "2024-08-01", "2024-08-02", Path("/tmp/t.grib2"), max_step_h=240)
        with self.assertRaises(ValueError):
            build_tigge_request(
                "r1_us", "2024-08-01", "2024-08-02", Path("/tmp/t.grib2"), init_time="00:00:00", max_step_h=252
            )

    # ------------------------------------------------------------------
    # Gate 2: 零泄漏断言 + CYGNSS 标定重叠核查 + 31 天同期分位
    # ------------------------------------------------------------------
    def test_gate2_zero_leakage_splits_and_stats(self) -> None:
        self.assertEqual(TRAIN_END, "2023-07-31")
        self.assertEqual(len(date_range(DATE_START, DATE_END)), 2923)
        self.assertEqual(len(date_range(TRAIN_START, TRAIN_END)), 1826)
        self.assertEqual(len(date_range(VAL_START, VAL_END)), 366)
        self.assertEqual(len(date_range(TEST_START, TEST_END)), 731)
        self.assertEqual(parse_date(TRAIN_END) + timedelta(days=1), parse_date(VAL_START))
        self.assertEqual(parse_date(VAL_END) + timedelta(days=1), parse_date(TEST_START))

        calib_end = parse_date(CYGNSS_CALIB_END)
        val_overlap = sum(1 for d in date_range(VAL_START, VAL_END) if d <= calib_end)
        test_overlap = sum(1 for d in date_range(TEST_START, TEST_END) if d <= calib_end)
        self.assertEqual(val_overlap, 107)
        self.assertEqual(test_overlap, 0)

        if HAS_NUMPY:
            import numpy as np

            from src.data.stats_fit import PixelTrainStats, apply_standardize, fit_train_stats

            dates = date_range("2023-07-01", "2023-08-31")
            data = np.ones((len(dates), 2, 2), dtype=np.float32) * 0.25
            for i, d in enumerate(dates):
                if d > parse_date(TRAIN_END):
                    data[i] = 999.0
            stats = fit_train_stats(data, dates)
            self.assertEqual(stats.fit_end_date, TRAIN_END)
            self.assertEqual(stats.q20_doy.shape, (365, 2, 2))
            self.assertEqual(stats.q80_doy.shape, (365, 2, 2))
            finite_clim = stats.clim[np.isfinite(stats.clim)]
            self.assertAlmostEqual(float(np.max(finite_clim)), 0.25, places=5)
            finite_q80 = stats.q80_doy[np.isfinite(stats.q80_doy)]
            self.assertAlmostEqual(float(np.max(finite_q80)), 0.25, places=5)

            # Verify unclipped target option works without clipping extremes
            z_unclipped = apply_standardize(data, dates, stats, clip_val=None)
            self.assertGreater(float(np.max(z_unclipped)), 5.0)

            bad_stats = PixelTrainStats(
                clim=stats.clim,
                std=stats.std,
                q20_doy=stats.q20_doy,
                q80_doy=stats.q80_doy,
                q20_annual=stats.q20_annual,
                q80_annual=stats.q80_annual,
                fit_start_date=TRAIN_START,
                fit_end_date="2024-07-31",
            )
            with self.assertRaises(AssertionError):
                apply_standardize(data, dates, bad_stats)

    # ------------------------------------------------------------------
    # Gate 3: 等通道公平断言 + 实验 3 2x2 槽位一致 + 合法目标-土层断言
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

        # Stage 2 Exp 3 primary 2x2 (fixed SMAP): A vs C and B vs D keep identical Decoder slots
        e3a = resolve_feature_schema("s2", "e3a_smap_nofut")
        e3b = resolve_feature_schema("s2", "e3b_dual_nofut")
        e3c = resolve_feature_schema("s2", "g2_smap")
        e3d = resolve_feature_schema("s2", "g4_cyg_smap")
        self.assertEqual(e3a.hist_channels, e3c.hist_channels)
        self.assertEqual(e3b.hist_channels, e3d.hist_channels)
        self.assertEqual(e3a.fut_channels, e3c.fut_channels)
        self.assertEqual(len(e3a.fut_channels), 4 + len(DECODER_TIME_FEATURE_NAMES))
        self.assertFalse(e3a.fut_met_enabled)
        self.assertFalse(e3b.fut_met_enabled)
        self.assertTrue(e3c.fut_met_enabled)
        self.assertTrue(e3d.fut_met_enabled)

        # Stage 2 Exp 3 supplementary 4 groups (no SMAP)
        s1_nf = resolve_feature_schema("s2", "e3s1_histmet_only")
        s2_nf = resolve_feature_schema("s2", "e3s2_histmet_cyg")
        s3_f = resolve_feature_schema("s2", "g_nosat")
        s4_f = resolve_feature_schema("s2", "g1_cyg")
        self.assertEqual(s1_nf.hist_channels, s3_f.hist_channels)
        self.assertEqual(s2_nf.hist_channels, s4_f.hist_channels)
        self.assertEqual(s1_nf.fut_channels, s3_f.fut_channels)
        self.assertFalse(s1_nf.fut_met_enabled)
        self.assertFalse(s2_nf.fut_met_enabled)
        self.assertTrue(s3_f.fut_met_enabled)
        self.assertTrue(s4_f.fut_met_enabled)

        # Stage 3 operational groups: rt1_smap vs rt2_cyg strictly equal channels
        rt0 = resolve_feature_schema("s3", "rt0_nosat")
        rt1 = resolve_feature_schema("s3", "rt1_smap")
        rt2 = resolve_feature_schema("s3", "rt2_cyg")
        rt3 = resolve_feature_schema("s3", "rt3_cyg_smap")
        self.assertEqual(len(rt1.hist_channels), len(rt2.hist_channels))
        self.assertEqual(len(rt1.hist_channels) - len(rt0.hist_channels), 5)
        self.assertEqual(len(rt3.hist_channels) - len(rt0.hist_channels), 10)
        self.assertEqual(len(rt1.fut_channels), 5 + len(DECODER_TIME_FEATURE_NAMES))
        self.assertEqual(len(rt1.static_channels), 12)

        # run_id legal combinations and explicit rejection of nonexistent smapl4_shal
        rid = build_run_id("r1_us", "e3", "s2", "e3b_dual_nofut", "era5", "shal", "y", "encdec_lstm", 42)
        self.assertEqual(rid, "r1_us__e3__s2__e3b_dual_nofut__era5_shal__y__encdec_lstm__s42")
        parsed = parse_run_id(rid)
        self.assertEqual(parsed["group"], "e3b_dual_nofut")
        self.assertEqual(parsed["depth"], "shal")
        self.assertEqual(parsed["seed"], 42)

        # SMAP L4 valid depths: surf and root only
        build_run_id("r1_us", "e1", "s1", "g1_cyg", "smapl4", "surf", "y", "lstm", 42)
        build_run_id("r1_us", "e1", "s1", "g1_cyg", "smapl4", "root", "y", "lstm", 42)
        with self.assertRaises(ValueError):
            build_run_id("r1_us", "e1", "s1", "g1_cyg", "smapl4", "shal", "y", "lstm", 42)

    # ------------------------------------------------------------------
    # Gate 4: 数值与特征卫生断言 + 固定日历轴延迟屏蔽
    # ------------------------------------------------------------------
    def test_gate4_feature_hygiene_and_finite_encoding(self) -> None:
        for stage, groups in [
            ("s1", ("g1_cyg", "g2_smap", "g3_amsr2", "g4_cyg_smap", "b3_latest_cyg")),
            (
                "s2",
                (
                    "e3a_smap_nofut",
                    "e3b_dual_nofut",
                    "e3s1_histmet_only",
                    "e3s2_histmet_cyg",
                    "g_nosat",
                    "g1_cyg",
                    "g2_smap",
                    "g3_amsr2",
                    "g4_cyg_smap",
                ),
            ),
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

            from src.data.sat_encoding import encode_satellite_5ch, encode_window_with_latency

            rng = np.random.default_rng(42)
            z = rng.normal(size=(30, 6, 6)).astype(np.float32)
            z[z < 0.2] = np.nan
            land = np.ones((6, 6), dtype=bool)
            land[0, 0] = False
            enc = encode_satellite_5ch(z, land)
            self.assertEqual(enc.shape, (30, 5, 6, 6))
            self.assertTrue(np.isfinite(enc).all())
            self.assertGreaterEqual(float(enc[:, 2].min()), 0.0)
            self.assertLessEqual(float(enc[:, 2].max()), 1.0)
            self.assertGreaterEqual(float(enc[:, 4].min()), 0.0)
            self.assertLessEqual(float(enc[:, 4].max()), 1.0)

            # Fixed-calendar latency masking must zero mask on the final L days and increment age
            z_all = np.ones((30, 4, 4), dtype=np.float32)
            land_all = np.ones((4, 4), dtype=bool)
            w_lat2 = encode_window_with_latency(z_all, land_all, ref_idx=25, latency_days=2, hist_len=14)
            self.assertEqual(w_lat2.shape, (14, 5, 4, 4))
            self.assertEqual(float(w_lat2[-1, 1].max()), 0.0)  # t0 masked
            self.assertEqual(float(w_lat2[-2, 1].max()), 0.0)  # t0-1 masked
            self.assertEqual(float(w_lat2[-3, 1].min()), 1.0)  # t0-2 available
            self.assertAlmostEqual(float(w_lat2[-1, 2, 0, 0]), 2.0 / 7.0, places=5)

    # ------------------------------------------------------------------
    # Gate 5: 物理量级、AMSR2 百分数安全换算、降水误差与同集合站点断言
    # ------------------------------------------------------------------
    def test_gate5_physical_bounds_and_units(self) -> None:
        self.assertEqual(PHYSICAL_BOUNDS["sm"], (0.0, 0.70))
        self.assertEqual(PHYSICAL_BOUNDS["tp"], (0.0, 500.0))
        self.assertEqual(PHYSICAL_BOUNDS["t2m"], (220.0, 335.0))
        self.assertEqual(PHYSICAL_BOUNDS["ssrd"], (0.0, 500.0))

        if HAS_NUMPY:
            import numpy as np

            from src.data.stats_fit import convert_amsr2_sm_to_volumetric
            from src.eval.bootstrap import moving_block_bootstrap_calendar
            from src.eval.metrics import (
                daily_abs_precip_error_sum,
                pixel_site_aggregate_tendency,
            )
            from src.utils.io_zarr import check_physical_bounds

            check_physical_bounds("sm", np.array([0.05, 0.35, np.nan], dtype=np.float32))
            check_physical_bounds("tp", np.array([0.0, 45.2], dtype=np.float32))
            check_physical_bounds("t2m", np.array([250.0, 310.0], dtype=np.float32))
            check_physical_bounds("ssrd", np.array([0.0, 350.0], dtype=np.float32))
            with self.assertRaises(ValueError):
                check_physical_bounds("sm", np.array([0.85], dtype=np.float32))
            with self.assertRaises(ValueError):
                check_physical_bounds("t2m", np.array([15.0], dtype=np.float32))

            # AMSR2 percent -> volumetric conversion & double-scaling guard
            vol = convert_amsr2_sm_to_volumetric(np.array([25.0, 40.0, 85.0]), units_attr="percent")
            self.assertAlmostEqual(float(vol[0]), 0.25, places=5)
            self.assertAlmostEqual(float(vol[1]), 0.40, places=5)
            self.assertTrue(np.isnan(vol[2]))  # 0.85 exceeds 0.70 physical bound
            vol_again = convert_amsr2_sm_to_volumetric(vol[:2], units_attr="percent")
            self.assertAlmostEqual(float(vol_again[0]), 0.25, places=5)  # not double-divided!

            # Daily abs precip error catches timing mismatch (Day 1 30mm vs Day 5 30mm -> 60mm, not 0)
            err_sum = float(daily_abs_precip_error_sum([0, 0, 0, 0, 30], [30, 0, 0, 0, 0]))
            self.assertAlmostEqual(err_sum, 60.0, places=5)

            # Same-station-subset tendency avoids composition jump when station 2 drops out
            tend = float(pixel_site_aggregate_tendency([0.20, 0.50], [0.25, np.nan]))
            self.assertAlmostEqual(tend, 0.05, places=5)

            # Full-calendar block bootstrap works cleanly with missing days preserved
            arr_a = np.array([0.1] * 40, dtype=np.float64)
            arr_b = np.array([0.2] * 40, dtype=np.float64)
            arr_a[10:20] = np.nan
            res = moving_block_bootstrap_calendar(
                n_calendar_days=40,
                stat_fn=lambda idx: float(np.nanmean(arr_b[idx] - arr_a[idx])),
                block_days=7,
                n_resamples=50,
            )
            self.assertAlmostEqual(res.diff_a_minus_b, 0.1, places=5)
            self.assertTrue(res.significant_05)

    # ------------------------------------------------------------------
    # Gate 6: 网格坐标闭环、严格中心边界、U-Net 参数量 (<40万) 与滑窗 100% 覆盖断言
    # ------------------------------------------------------------------
    def test_gate6_grid_closure_and_unet_contracts(self) -> None:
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

            roi_mask_sum = sum(sum(row) for row in canvas.roi_mask)
            self.assertEqual(roi_mask_sum, spec.roi_shape[0] * spec.roi_shape[1])

            # Verify strict_center_rows / cols match exact pixel centers inside [roi_lat] x [roi_lon]
            lat_min, lat_max = spec.roi_lat
            lon_min, lon_max = spec.roi_lon
            sr0, sr1 = spec.strict_center_rows
            sc0, sc1 = spec.strict_center_cols
            _, lat_top = ease2_xy_to_lonlat_scalar(*rowcol_to_xy_center(sr0, sc0))
            _, lat_bot = ease2_xy_to_lonlat_scalar(*rowcol_to_xy_center(sr1 - 1, sc0))
            lon_left, _ = ease2_xy_to_lonlat_scalar(*rowcol_to_xy_center(sr0, sc0))
            lon_right, _ = ease2_xy_to_lonlat_scalar(*rowcol_to_xy_center(sr0, sc1 - 1))
            self.assertTrue(lat_min <= lat_bot <= lat_top <= lat_max)
            self.assertTrue(lon_min <= lon_left <= lon_right <= lon_max)

            # Verify U-Net sliding-window tiles guarantee 100% coverage of every ROI pixel
            h_roi, w_roi = spec.roi_shape
            tiles = sliding_window_tile_coords(h_roi, w_roi)
            covered = [[0] * w_roi for _ in range(h_roi)]
            for r0, c0 in tiles:
                self.assertGreaterEqual(r0, 0)
                self.assertGreaterEqual(c0, 0)
                self.assertLessEqual(r0 + UNET_CENTER_SIZE, h_roi)
                self.assertLessEqual(c0 + UNET_CENTER_SIZE, w_roi)
                for r in range(r0, r0 + UNET_CENTER_SIZE):
                    for c in range(c0, c0 + UNET_CENTER_SIZE):
                        covered[r][c] += 1
            self.assertTrue(
                all(covered[r][c] >= 1 for r in range(h_roi) for c in range(w_roi)),
                f"Uncovered ROI pixels detected for {region_id}",
            )

        # Verify MinimalUNet2D(base_ch=UNET_BASE_CH=16) stays strictly < 400k params across all groups
        self.assertEqual(UNET_BASE_CH, 16)
        for c_in, t_out in [(79, 7), (149, 7), (132, 10), (202, 10), (272, 10)]:
            n_params = count_unet_params_analytical(c_in, t_out, base_ch=UNET_BASE_CH)
            self.assertLess(n_params, 400_000, f"U-Net exceeded 400k params: {n_params}")

        # Cross-check analytical EASE-Grid 2.0 corner against GEE live WKT_CEA output
        x0 = GRID_X0_M + REGIONS["r1_us"].canvas_cols[0] * GRID_CELL_M
        y0 = GRID_Y0_M - REGIONS["r1_us"].canvas_rows[0] * GRID_CELL_M
        lon0, lat0 = ease2_xy_to_lonlat_scalar(x0, y0)
        self.assertAlmostEqual(lon0, -126.22406639004247, places=6)
        self.assertAlmostEqual(lat0, 40.502171424234724, places=6)


if __name__ == "__main__":
    unittest.main()
