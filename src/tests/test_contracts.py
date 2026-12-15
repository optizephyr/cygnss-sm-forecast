"""Mandatory 6-gate automated unit tests before any model training.

Strictly implements 《实验规范与变量约定_v2.md》（v2.2 最终冻结版） Section 四:
  1. Time causality, exact outage-filtered sample counts (1677/1674 common), isolation dates, ECDS/GFS
  2. Zero-leakage assertion + split covered/uncovered climatology & fallback tests (no silent event fallback)
  3. Fixed dual-satellite slot equal-width fairness (Exp3 14/7/9=417,409; Exp4 15/8/12=421,505),
     schema zero-masking, legal (target, depth), and SHA-256 run directory collision guard
  4. Feature hygiene, fixed-calendar latency masking, center-excluded 8-neighbor ring, global-phase CF5B
  5. Physical bounds (sm_sat/sm_era5/sm_smapl4/ssr), deterministic AMSR2 percent conversion,
     pre-masked event metrics & consecutive event extraction, directional & TOST Bootstrap
  6. Grid coordinate closure, strict center bounds, U-Net <400k params & 100% ROI tile coverage

Runnable with `.venv/bin/python -m unittest -v src/tests/test_contracts.py`.
"""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
import warnings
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
    VAL_ISOLATED_START_HIST30_AGE14,
    VAL_ISOLATED_START_TABLE,
    VAL_START,
    build_run_dir_name,
    build_run_id,
    parse_run_id,
)
from src.data.dataset import apply_schema_masks, resolve_feature_schema, validate_feature_hygiene
from src.data.download_nwp import (
    ECDS_TIGGE_DATASET,
    build_gfs_aws_urls,
    build_tigge_ecds_call,
    build_tigge_request,
    download_tigge,
)
from src.models.unet import count_unet_params_analytical, sliding_window_tile_coords
from src.train.trainer import TrainConfig, prepare_run_dir
from src.utils.grid import (
    build_grid_meta,
    ease2_xy_to_lonlat_scalar,
    rowcol_to_xy_center,
    slice_canvas_to_roi,
)
from src.utils.time_utils import (
    build_common_window_ref_dates,
    build_sample_dates,
    build_valid_ref_dates,
    date_range,
    doy_clim_idx,
    parse_date,
    val_isolated_start_date,
)

HAS_NUMPY = importlib.util.find_spec("numpy") is not None


def _encdec_lstm_params_analytical(c_hist: int, c_fut: int, c_static: int, h: int = 128) -> int:
    def _lstm(in_dim: int) -> int:
        return 4 * (in_dim * h + h * h + 2 * h)

    return _lstm(c_hist + c_static) + _lstm(h) + _lstm(c_fut + c_static) + _lstm(h) + h + 1


class TestContractGates(unittest.TestCase):
    # ------------------------------------------------------------------
    # Gate 1: 时间因果、精确断档样本数、隔离起点与 ECDS/GFS 请求断言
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

        # Exact SMAP outage-filtered counts under `overlap_days >= min(hist_len, 8)` & 3-window intersection
        for max_lead, exp_by_win, exp_common in [
            (7, {7: 1744, 14: 1727, 30: 1679}, 1677),
            (10, {7: 1741, 14: 1724, 30: 1676}, 1674),
        ]:
            for hl, exp_n in exp_by_win.items():
                got = build_valid_ref_dates(
                    split="train", max_lead=max_lead, hist_len=hl, exclude_outage_ranges=SMAP_OUTAGE_RANGES
                )
                self.assertEqual(len(got), exp_n)
            common = build_common_window_ref_dates(
                split="train", max_lead=max_lead, exclude_outage_ranges=SMAP_OUTAGE_RANGES
            )
            self.assertEqual(len(common), exp_common)
            self.assertNotIn(parse_date("2019-06-25"), common)
            self.assertNotIn(parse_date("2022-08-12"), common)

        # Calibration-isolated validation start dates across all 6 (hist_len, max_age) combinations
        for (hlen, max_age), exp_iso in VAL_ISOLATED_START_TABLE.items():
            iso_dt = val_isolated_start_date(hist_len=hlen, max_age_days=max_age)
            self.assertEqual(iso_dt.isoformat(), exp_iso)
            if max_age == 7:
                self.assertEqual(VAL_ISOLATED_START_BY_HIST[hlen], exp_iso)
                val_iso = build_valid_ref_dates(split="val", max_lead=10, hist_len=hlen, min_ref_date=iso_dt)
                self.assertEqual(val_iso[0], iso_dt)
        self.assertEqual(
            val_isolated_start_date(hist_len=30, max_age_days=14).isoformat(),
            VAL_ISOLATED_START_HIST30_AGE14,
        )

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

        # ECDS `tigge-forecasts` 3-argument separation, start/end date format, mock client, and GFS backup
        ds_name, req, target_str = build_tigge_ecds_call(
            "r1_us", "2024-08-01", "2024-08-03", Path("/tmp/test.grib2")
        )
        self.assertEqual(ds_name, "tigge-forecasts")
        self.assertEqual(ds_name, ECDS_TIGGE_DATASET)
        self.assertNotIn("dataset", req)
        self.assertNotIn("target", req)
        self.assertEqual(req["date"], "2024-08-01/2024-08-03")
        self.assertEqual(req["time"], "12:00")
        self.assertEqual(req["param"], ["167", "168", "176", "228228"])
        self.assertEqual(req["step"][-1], str(NWP_FUT_MAX_STEP_H))
        self.assertEqual(target_str, "/tmp/test.grib2")

        recorded: list[tuple] = []

        class _MockCDSClient:
            def retrieve(self, dataset, request, target):
                recorded.append((dataset, request, target))

        with tempfile.TemporaryDirectory() as td:
            out_p = download_tigge(
                "r1_us", "2024-08-01", "2024-08-02", client=_MockCDSClient(), out_dir=Path(td)
            )
            self.assertEqual(len(recorded), 1)
            self.assertEqual(recorded[0][0], "tigge-forecasts")
            self.assertEqual(recorded[0][1]["date"], "2024-08-01/2024-08-02")
            self.assertEqual(recorded[0][2], str(out_p))

        with self.assertRaises(ValueError):
            build_tigge_request("r1_us", "2024-08-01", "2024-08-02", max_step_h=240)
        with self.assertRaises(ValueError):
            build_tigge_request("r1_us", "2024-08-01", "2024-08-02", init_time="00:00:00", max_step_h=252)
        gfs_urls = build_gfs_aws_urls("2024-08-01", init_time="12:00:00", max_step_h=252)
        self.assertEqual(len(gfs_urls), 42)
        self.assertTrue(gfs_urls[-1].endswith("gfs.t12z.pgrb2.0p25.f252"))

    # ------------------------------------------------------------------
    # Gate 2: 零泄漏断言 + 气候态覆盖/缺测拆分与回退策略验证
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
        self.assertEqual(sum(1 for d in date_range(VAL_START, VAL_END) if d <= calib_end), 107)
        self.assertEqual(sum(1 for d in date_range(TEST_START, TEST_END) if d <= calib_end), 0)

        if HAS_NUMPY:
            import numpy as np

            from src.data.stats_fit import PixelTrainStats, apply_standardize, fit_train_stats

            dates = date_range("2023-07-01", "2023-08-31")
            data = np.ones((len(dates), 2, 2), dtype=np.float32) * 0.25
            for i, d in enumerate(dates):
                if d > parse_date(TRAIN_END):
                    data[i] = 999.0

            # 1) No-fallback + min_valid_samples=1: Aug 1..15 covered (dist <= 15), Aug 16..31 uncovered (NaN)
            stats_nofb = fit_train_stats(data, dates, min_valid_samples=1, clim_fallback="none")
            self.assertEqual(stats_nofb.fit_end_date, TRAIN_END)
            self.assertEqual(stats_nofb.q20_doy.shape, (365, 2, 2))
            self.assertAlmostEqual(float(np.nanmax(stats_nofb.clim)), 0.25, places=5)
            self.assertAlmostEqual(float(np.nanmax(stats_nofb.q80_doy)), 0.25, places=5)

            z_unclipped = apply_standardize(data, dates, stats_nofb, clip_val=None)
            z_clipped = apply_standardize(data, dates, stats_nofb, clip_val=5.0)
            aug_covered = [i for i, d in enumerate(dates) if parse_date("2023-08-01") <= d <= parse_date("2023-08-15")]
            aug_uncovered = [i for i, d in enumerate(dates) if d >= parse_date("2023-08-16")]
            self.assertTrue(np.isfinite(z_unclipped[aug_covered]).all())
            self.assertGreater(float(np.max(z_unclipped[aug_covered])), 5.0)
            self.assertAlmostEqual(float(np.max(z_clipped[aug_covered])), 5.0, places=5)
            self.assertTrue(np.isnan(z_unclipped[aug_uncovered]).all())

            # 2) expand_61 covers Aug 16..30 (dist <= 30) while leaving Jan 1 NaN, and NEVER fills q20_doy
            stats_61 = fit_train_stats(data, dates, min_valid_samples=3, clim_fallback="expand_61")
            doy_aug20 = doy_clim_idx("2023-08-20")
            doy_jan01 = doy_clim_idx("2023-01-01")
            self.assertEqual(int(stats_61.clim_fallback_code[doy_aug20, 0, 0]), 1)
            self.assertAlmostEqual(float(stats_61.clim[doy_aug20, 0, 0]), 0.25, places=5)
            self.assertTrue(np.isnan(stats_61.q20_doy[doy_aug20, 0, 0]))  # no silent fallback on event quantiles
            self.assertEqual(int(stats_61.clim_fallback_code[doy_jan01, 0, 0]), 3)
            self.assertTrue(np.isnan(stats_61.clim[doy_jan01, 0, 0]))

            # 3) expand_61_then_annual fills Jan 1 clim with code 2, while q20_doy remains NaN
            stats_ann = fit_train_stats(data, dates, min_valid_samples=3, clim_fallback="expand_61_then_annual")
            self.assertEqual(int(stats_ann.clim_fallback_code[doy_jan01, 0, 0]), 2)
            self.assertAlmostEqual(float(stats_ann.clim[doy_jan01, 0, 0]), 0.25, places=5)
            self.assertTrue(np.isnan(stats_ann.q20_doy[doy_jan01, 0, 0]))

            # 4) All-missing pixel stays NaN with fallback code 3
            data_nan = np.full_like(data, np.nan)
            stats_empty = fit_train_stats(data_nan, dates, min_valid_samples=3, clim_fallback="expand_61_then_annual")
            self.assertTrue(np.isnan(stats_empty.clim).all())
            self.assertTrue((stats_empty.clim_fallback_code == 3).all())

            # 5) Leakage guard rejects stats fit past TRAIN_END
            bad_stats = PixelTrainStats(
                clim=stats_nofb.clim,
                std=stats_nofb.std,
                q20_doy=stats_nofb.q20_doy,
                q80_doy=stats_nofb.q80_doy,
                q20_annual=stats_nofb.q20_annual,
                q80_annual=stats_nofb.q80_annual,
                clim_fallback_code=stats_nofb.clim_fallback_code,
                fit_start_date=TRAIN_START,
                fit_end_date="2024-07-31",
            )
            with self.assertRaises(AssertionError):
                apply_standardize(data, dates, bad_stats)

    # ------------------------------------------------------------------
    # Gate 3: 固定双星槽位等参数、掩码置零、合法目标-土层与 SHA-256 防覆盖
    # ------------------------------------------------------------------
    def test_gate3_equal_channel_fairness_and_run_id(self) -> None:
        # Stage 1 single-satellite equal channel counts
        s1_cyg = resolve_feature_schema("s1", "g1_cyg")
        s1_smap = resolve_feature_schema("s1", "g2_smap")
        s1_amsr2 = resolve_feature_schema("s1", "g3_amsr2")
        s1_dual = resolve_feature_schema("s1", "g4_cyg_smap")
        self.assertEqual(len(s1_cyg.hist_channels), 5)
        self.assertEqual(len(s1_smap.hist_channels), 5)
        self.assertEqual(len(s1_amsr2.hist_channels), 5)
        self.assertEqual(len(s1_dual.hist_channels), 10)

        # Stage 2 Exp 3: ALL 8 factorial groups share exact 14 hist, 7 fut, 9 static -> 417,409 params
        exp3_all_8 = (
            "e3a_smap_nofut",
            "e3b_dual_nofut",
            "g2_smap",
            "g4_cyg_smap",
            "e3s1_histmet_only",
            "e3s2_histmet_cyg",
            "g_nosat",
            "g1_cyg",
        )
        for grp in exp3_all_8:
            sch = resolve_feature_schema("s2", grp)
            self.assertEqual(len(sch.hist_channels), 14, f"{grp} hist width mismatch")
            self.assertEqual(len(sch.fut_channels), 4 + len(DECODER_TIME_FEATURE_NAMES))
            self.assertEqual(len(sch.static_channels), 9)
            self.assertEqual(
                _encdec_lstm_params_analytical(len(sch.hist_channels), len(sch.fut_channels), len(sch.static_channels)),
                417_409,
            )

        # Standalone AMSR2 comparator (9th group) + radiation alignment mode check
        sch_amsr2_ssr = resolve_feature_schema("s2", "g3_amsr2", rad_mode="ssr")
        self.assertEqual(len(sch_amsr2_ssr.hist_channels), 9)
        self.assertIn("met_ssr_z", sch_amsr2_ssr.hist_channels)
        self.assertIn("met_ssr_z", sch_amsr2_ssr.fut_channels)

        # Stage 3 Exp 4: ALL 4 operational groups share exact 15 hist, 8 fut, 12 static -> 421,505 params
        for grp in ("rt0_nosat", "rt1_smap", "rt2_cyg", "rt3_cyg_smap"):
            sch = resolve_feature_schema("s3", grp)
            self.assertEqual(len(sch.hist_channels), 15, f"{grp} hist width mismatch")
            self.assertEqual(len(sch.fut_channels), 5 + len(DECODER_TIME_FEATURE_NAMES))
            self.assertEqual(len(sch.static_channels), 12)
            self.assertEqual(
                _encdec_lstm_params_analytical(len(sch.hist_channels), len(sch.fut_channels), len(sch.static_channels)),
                421_505,
            )

        if HAS_NUMPY:
            import numpy as np

            # Verify apply_schema_masks strictly zeroes closed satellite & future-met slots
            sch_a = resolve_feature_schema("s2", "e3a_smap_nofut")
            x_h = np.ones((2, 14, 14), dtype=np.float32) * 3.0
            x_f1 = np.ones((2, 10, 7), dtype=np.float32) * 2.0
            x_f2 = x_f1.copy()
            x_f2[..., :4] = -9.0  # perturb future meteorology before masking
            h_m, f_m1 = apply_schema_masks(x_h, x_f1, sch_a)
            _, f_m2 = apply_schema_masks(x_h, x_f2, sch_a)
            self.assertTrue((h_m[..., 5:10] == 0.0).all())  # CYGNSS slot zeroed
            self.assertTrue((h_m[..., 0:5] == 3.0).all())  # SMAP slot preserved
            self.assertTrue((f_m1[..., :4] == 0.0).all())  # future met zeroed
            self.assertTrue((f_m1[..., 4:] == 2.0).all())  # decoder time codes preserved
            self.assertTrue(np.array_equal(f_m1, f_m2))    # invariant to future-met perturbation

        # Legal run_id & explicit rejection of nonexistent smapl4_shal
        rid = build_run_id("r1_us", "e3", "s2", "e3b_dual_nofut", "era5", "shal", "y", "encdec_lstm", 42)
        dir_name = build_run_dir_name(rid, "abcdef0123456789" * 4)
        parsed = parse_run_id(dir_name)
        self.assertEqual(parsed["group"], "e3b_dual_nofut")
        self.assertEqual(parsed["cfg_prefix"], "abcdef01")
        with self.assertRaises(ValueError):
            build_run_id("r1_us", "e1", "s1", "g1_cyg", "smapl4", "shal", "y", "lstm", 42)

        # Full SHA-256 config collision guard in prepare_run_dir
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            cfg1 = TrainConfig(run_id=rid, latency_cyg=1, latency_smap=1)
            cfg2 = TrainConfig(run_id=rid, latency_cyg=3, latency_smap=1)
            d1, sha1 = prepare_run_dir(cfg1, base_runs_dir=base)
            d2, sha2 = prepare_run_dir(cfg2, base_runs_dir=base)
            self.assertNotEqual(sha1, sha2)
            self.assertNotEqual(d1, d2)
            # Re-writing exact same config succeeds; corrupting stored sha triggers FileExistsError
            prepare_run_dir(cfg1, base_runs_dir=base)
            cfg_file = d1 / "config_resolved.yaml"
            cfg_file.write_text(cfg_file.read_text(encoding="utf-8").replace(sha1, "0" * 64), encoding="utf-8")
            with self.assertRaises(FileExistsError):
                prepare_run_dir(cfg1, base_runs_dir=base)

    # ------------------------------------------------------------------
    # Gate 4: 特征卫生、延迟屏蔽、去中心 8 邻域与全局日历降频断言
    # ------------------------------------------------------------------
    def test_gate4_feature_hygiene_and_finite_encoding(self) -> None:
        for stage, groups in [
            ("s1", ("g1_cyg", "g2_smap", "g3_amsr2", "g4_cyg_smap", "b3_latest_cyg", "g0_lead0_dual")),
            ("s2", ("e3a_smap_nofut", "e3b_dual_nofut", "e3s1_histmet_only", "e3s2_histmet_cyg", "g2_smap", "g4_cyg_smap")),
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
            from src.eval.counterfactual import (
                apply_cf2_no_age,
                apply_cf3_shuffle,
                apply_latest_matched_sparse_hist,
            )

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

            # Center-excluded 8-neighbor ring eliminates center-pixel history bypass
            z_iso = np.full((4, 3, 3), np.nan, dtype=np.float32)
            z_iso[:, 1, 1] = [0.3, 0.5, 0.8, 0.6]
            land3 = np.ones((3, 3), dtype=bool)
            enc_inc = encode_satellite_5ch(z_iso, land3, exclude_center_3x3=False)
            enc_exc = encode_satellite_5ch(z_iso, land3, exclude_center_3x3=True)
            self.assertAlmostEqual(float(enc_inc[2, 3, 1, 1]), 0.8, places=5)
            self.assertEqual(float(enc_exc[:, 3, 1, 1].max()), 0.0)  # zero leak from center pixel
            self.assertEqual(float(enc_exc[:, 4, 1, 1].max()), 0.0)

            # Fixed-calendar latency masking
            z_all = np.ones((30, 4, 4), dtype=np.float32)
            land_all = np.ones((4, 4), dtype=bool)
            w_lat2 = encode_window_with_latency(z_all, land_all, ref_idx=25, latency_days=2, hist_len=14)
            self.assertEqual(float(w_lat2[-1, 1].max()), 0.0)
            self.assertEqual(float(w_lat2[-2, 1].max()), 0.0)
            self.assertEqual(float(w_lat2[-3, 1].min()), 1.0)
            self.assertAlmostEqual(float(w_lat2[-1, 2, 0, 0]), 2.0 / 7.0, places=5)

            # Exp 5B latest-matched sparse hist: global phase consistency, latest val/age match, zero lookahead
            z_cal = np.arange(40, dtype=np.float32)[:, None, None] * np.ones((1, 2, 2), dtype=np.float32)
            z_cal[25] = np.nan  # latest valid for ref_idx=25 is t=24 (age=1/7)
            land2 = np.ones((2, 2), dtype=bool)
            w_25 = apply_latest_matched_sparse_hist(z_cal, land2, ref_idx=25, hist_len=14, step_days=3, phase_offset=0)
            w_26 = apply_latest_matched_sparse_hist(z_cal, land2, ref_idx=26, hist_len=14, step_days=3, phase_offset=0)
            # Base global phase at earlier calendar day t=18 (idx 6 in w_25, idx 5 in w_26): both kept!
            self.assertEqual(float(w_25[6, 1, 0, 0]), 1.0)
            self.assertEqual(float(w_26[5, 1, 0, 0]), 1.0)
            # Final val and age at ref_idx=25 match unperturbed daily series (val=24, age=1/7)
            self.assertAlmostEqual(float(w_25[-1, 0, 0, 0]), 24.0, places=5)
            self.assertAlmostEqual(float(w_25[-1, 2, 0, 0]), 1.0 / 7.0, places=5)
            # Zero lookahead: modifying t=26..39 does not change w_25
            z_cal_pert = z_cal.copy()
            z_cal_pert[26:] = -999.0
            w_25_pert = apply_latest_matched_sparse_hist(
                z_cal_pert, land2, ref_idx=25, hist_len=14, step_days=3, phase_offset=0
            )
            self.assertTrue(np.array_equal(w_25, w_25_pert))

            # Exp 5A channel-name-safe indexing on Stage 2 14-channel dual-sat tensors (cyg_age=7, smap_age=2)
            sch_dual = resolve_feature_schema("s2", "g4_cyg_smap")
            sch_smap_only = resolve_feature_schema("s2", "e3a_smap_nofut")
            x14 = np.arange(2 * 14 * 14, dtype=np.float32).reshape(2, 14, 14)
            x14_no_age = apply_cf2_no_age(x14, 0.5, schema=sch_dual, sat="cyg")
            self.assertTrue((x14_no_age[..., 7] == 0.5).all())
            self.assertTrue(np.array_equal(x14_no_age[..., :7], x14[..., :7]))  # SMAP untouched (incl idx 2)
            self.assertTrue(np.array_equal(x14_no_age[..., 8:], x14[..., 8:]))  # met untouched
            x14_shuf = apply_cf3_shuffle(x14, seed=42, schema=sch_dual, sat="cyg")
            self.assertTrue(np.array_equal(x14_shuf[..., :5], x14[..., :5]))    # SMAP untouched
            self.assertTrue(np.array_equal(x14_shuf[..., 10:], x14[..., 10:]))  # met untouched
            self.assertFalse(np.array_equal(x14_shuf[..., 5:10], x14[..., 5:10]))
            # Refuses disabled satellite slot and refuses ambiguous wide tensors without schema
            with self.assertRaises(ValueError):
                apply_cf2_no_age(x14, 0.5, schema=sch_smap_only, sat="cyg")
            with self.assertRaises(ValueError):
                apply_cf3_shuffle(x14, seed=42, schema=sch_smap_only, sat="cyg")
            with self.assertRaises(ValueError):
                apply_cf2_no_age(x14, 0.5)
            with self.assertRaises(ValueError):
                apply_cf3_shuffle(x14, seed=42)

    # ------------------------------------------------------------------
    # Gate 5: 物理量级、确定性 AMSR2 换算、前置掩码事件与有向/TOST Bootstrap
    # ------------------------------------------------------------------
    def test_gate5_physical_bounds_and_units(self) -> None:
        self.assertEqual(PHYSICAL_BOUNDS["sm"], (0.0, 0.70))
        self.assertEqual(PHYSICAL_BOUNDS["sm_sat"], (0.0, 0.70))
        self.assertEqual(PHYSICAL_BOUNDS["sm_era5"], (0.0, 0.80))
        self.assertEqual(PHYSICAL_BOUNDS["sm_smapl4"], (0.0, 1.0))
        self.assertEqual(PHYSICAL_BOUNDS["tp"], (0.0, 1000.0))
        self.assertEqual(PHYSICAL_BOUNDS["t2m"], (220.0, 335.0))
        self.assertEqual(PHYSICAL_BOUNDS["ssrd"], (0.0, 500.0))
        self.assertEqual(PHYSICAL_BOUNDS["ssr"], (0.0, 500.0))

        if HAS_NUMPY:
            import numpy as np

            from src.data.stats_fit import convert_amsr2_sm_to_volumetric
            from src.eval.bootstrap import (
                evaluate_fixed_sequence_leads,
                locate_sustained_below_threshold_latency,
                moving_block_bootstrap_calendar,
            )
            from src.eval.metrics import (
                binary_event_metrics,
                daily_abs_precip_error_sum,
                evaluate_event_warnings_with_opportunities,
                extract_consecutive_events,
                four_group_paired_mae_summary,
                lead_k_hit_rate,
                paired_mae_diff,
                pixel_site_aggregate_tendency,
                summarize_physical_tendency_metrics,
                threshold_event_with_mask,
            )
            from src.utils.io_zarr import check_physical_bounds

            check_physical_bounds("sm", np.array([0.05, 0.35, np.nan], dtype=np.float32))
            check_physical_bounds("sm_era5", np.array([0.05, 0.766, np.nan], dtype=np.float32))
            check_physical_bounds("sm_smapl4", np.array([0.05, 0.932, np.nan], dtype=np.float32))
            check_physical_bounds("tp", np.array([0.0, 45.2], dtype=np.float32))
            check_physical_bounds("t2m", np.array([250.0, 310.0], dtype=np.float32))
            check_physical_bounds("ssrd", np.array([0.0, 350.0], dtype=np.float32))
            check_physical_bounds("ssr", np.array([0.0, 280.0], dtype=np.float32))
            with self.assertRaises(ValueError):
                check_physical_bounds("sm", np.array([0.75], dtype=np.float32))
            with self.assertRaises(ValueError):
                check_physical_bounds("sm_era5", np.array([0.85], dtype=np.float32))
            with self.assertRaises(ValueError):
                check_physical_bounds("sm_smapl4", np.array([1.05], dtype=np.float32))
            with self.assertRaises(ValueError):
                check_physical_bounds("t2m", np.array([15.0], dtype=np.float32))
            with self.assertRaises(ValueError):
                check_physical_bounds("sm_era5", np.array([np.nan, np.nan], dtype=np.float32))
            with self.assertRaises(ValueError):
                check_physical_bounds("sm_era5", np.array([0.2, np.inf], dtype=np.float32))

            # Deterministic AMSR2 percent -> volumetric conversion (chunk-invariant + unit update)
            vol, unit_out = convert_amsr2_sm_to_volumetric(np.array([25.0, 40.0, 85.0]), units_attr="percent")
            self.assertEqual(unit_out, "m^3/m^3")
            self.assertAlmostEqual(float(vol[0]), 0.25, places=5)
            self.assertAlmostEqual(float(vol[1]), 0.40, places=5)
            self.assertTrue(np.isnan(vol[2]))
            # Chunk invariance: [0.3, 0.5] labeled "percent" divides deterministically just like [0.3, 0.5, 20.0]
            with warnings.catch_warnings(record=True) as wlog:
                warnings.simplefilter("always")
                v_small, _ = convert_amsr2_sm_to_volumetric(np.array([0.3, 0.5]), units_attr="percent")
                self.assertEqual(len(wlog), 1)
            v_big, _ = convert_amsr2_sm_to_volumetric(np.array([0.3, 0.5, 20.0]), units_attr="percent")
            self.assertAlmostEqual(float(v_small[0]), float(v_big[0]), places=6)
            # Passing updated unit "m^3/m^3" preserves values without re-dividing
            vol_same, _ = convert_amsr2_sm_to_volumetric(vol[:2], units_attr=unit_out)
            self.assertAlmostEqual(float(vol_same[0]), 0.25, places=5)
            # Missing or unknown unit raises ValueError
            with self.assertRaises(ValueError):
                convert_amsr2_sm_to_volumetric(np.array([25.0]), units_attr=None)
            with self.assertRaises(ValueError):
                convert_amsr2_sm_to_volumetric(np.array([25.0]), units_attr="unknown_unit")

            # Pre-masked event comparison & NaN-safe binary metrics
            ev_obs, m_obs = threshold_event_with_mask([0.10, np.nan, 0.30], [0.20, 0.20, 0.20], op="<")
            ev_prd, m_prd = threshold_event_with_mask([0.12, 0.15, 0.25], [0.20, 0.20, 0.20], op="<")
            bm = binary_event_metrics(ev_prd, ev_obs, valid_mask=(m_obs & m_prd))
            self.assertAlmostEqual(bm["tpr"], 1.0, places=5)
            self.assertAlmostEqual(bm["csi"], 1.0, places=5)
            self.assertEqual(bm["n_valid"], 2)
            # Direct float array with NaN must NOT turn NaN into True!
            bm_nan = binary_event_metrics([1.0, 0.0], [1.0, np.nan])
            self.assertAlmostEqual(bm_nan["tpr"], 1.0, places=5)
            self.assertAlmostEqual(bm_nan["csi"], 1.0, places=5)
            self.assertEqual(bm_nan["n_valid"], 1)
            # All-invalid and zero-denominator guards
            bm_empty = binary_event_metrics([True, False], [True, False], valid_mask=[False, False])
            self.assertTrue(np.isnan(bm_empty["csi"]))
            bm_zero = binary_event_metrics([False, False], [False, False])
            self.assertTrue(np.isnan(bm_zero["csi"]))

            # Consecutive event extraction (merge 1 normal day, do NOT merge NaN or opposite anomaly)
            runs = extract_consecutive_events(
                event_bool_1d=[True, True, False, True, True, False, True, True],
                valid_mask_1d=[True, True, True, True, True, False, True, True],
            )
            self.assertEqual(runs, [(0, 4), (6, 7)])  # idx 2 merges (valid normal), idx 5 breaks (NaN)
            self.assertAlmostEqual(lead_k_hit_rate([3, 1, None, 2], n_eligible_events=4, k_days=2), 0.5, places=5)

            # Daily abs precip error & same-station + comparable-profile tendency
            self.assertAlmostEqual(float(daily_abs_precip_error_sum([0, 0, 0, 0, 30], [30, 0, 0, 0, 0])), 60.0)
            self.assertAlmostEqual(float(pixel_site_aggregate_tendency([0.20, 0.50], [0.25, np.nan])), 0.05)
            # Profile composition change on station 0 (shal_10_20 -> shal_20only) excludes station 0
            tend_prof = float(
                pixel_site_aggregate_tendency(
                    [0.20, 0.30],
                    [0.28, 0.32],
                    profile_tag_init=["shal_10_20", "shal_10_20"],
                    profile_tag_fut=["shal_20only", "shal_10_20"],
                )
            )
            self.assertAlmostEqual(tend_prof, 0.02, places=5)

            # Physical tendency requires explicit physical threshold (no silent 0.5 sigma trap)
            phys_s = summarize_physical_tendency_metrics([0.02, 0.03], [0.02, 0.03], sig_thresh_m3m3=0.015)
            self.assertAlmostEqual(phys_s["dir_hit_phys_sig"], 1.0, places=5)
            with self.assertRaises(ValueError):
                summarize_physical_tendency_metrics([0.02], [0.02], sig_thresh_m3m3=0.0)

            # 4-group paired MAE summary separates Eligible Set E (failure rates) from Joint Set J
            fg = four_group_paired_mae_summary(
                pred_a=[0.21, 0.29],
                pred_b=[0.22, 0.21],
                pred_c=[0.22, np.nan],
                pred_d=[0.23, 0.22],
                obs=[0.20, 0.20],
            )
            self.assertEqual(fg["n_eligible"], 2)
            self.assertEqual(fg["n_joint"], 1)
            self.assertFalse(fg["full_eligible_estimable"])
            self.assertAlmostEqual(fg["fail_rates"]["C"], 0.5, places=5)
            self.assertAlmostEqual(fg["diff_a_minus_b"], -0.010, places=5)
            self.assertAlmostEqual(fg["diff_c_minus_d"], -0.010, places=5)
            self.assertAlmostEqual(fg["interaction_cd_minus_ab"], 0.0, places=5)
            p2 = paired_mae_diff([0.21, 0.30], [0.22, np.nan], [0.20, 0.20])
            self.assertAlmostEqual(p2["diff_a_minus_b"], -0.010, places=5)
            self.assertAlmostEqual(p2["fail_rate_b"], 0.5, places=5)

            # Opportunity-table event warnings covering 7 boundary cases (H=10 -> full tol Day 2..8)
            obs_ev = np.zeros(30, dtype=bool)
            obs_val = np.ones(30, dtype=bool)
            obs_ev[10:12] = True  # Event 1 at onset=10
            obs_ev[18:20] = True  # Event 2 at onset=18 (separated by >1 normal day)
            # Scheduled releases r=0..25; for Event 1 (onset=10), r=3..9 cover full tol d=2..8 (r=2 gives d=9 censored!)
            pred_runs = {}
            # 3 consecutive runs r=6,7,8 warn Event 1 at onset=10 (lead 4,3,2 -> merged into 1 track, earliest lead=4)
            for r in (6, 7, 8):
                pe = np.zeros(10, dtype=bool)
                pe[10 - r : 12 - r] = True
                pred_runs[r] = (pe, np.ones(10, dtype=bool))
            # Release r=17 warns Event 2 only 1 day ahead (lead=1 < k=3), plus last-day-only anomaly at idx 9
            pe17 = np.zeros(10, dtype=bool)
            pe17[1:3] = True  # global 18..19 (lead=1)
            pe17[9] = True    # last-day-only anomaly (NOT a 2-day event!)
            pred_runs[17] = (pe17, np.ones(10, dtype=bool))
            ev_res = evaluate_event_warnings_with_opportunities(
                obs_ev, obs_val, list(range(26)), pred_runs, horizon_days=10, k_days=3
            )
            self.assertEqual(ev_res["n_true_events_total"], 2)
            self.assertEqual(ev_res["n_eligible_events"], 2)
            self.assertEqual(ev_res["n_hits"], 1)  # Event 1 hit at lead 4>=3; Event 2 missed at k=3 (only lead=1)
            self.assertEqual(ev_res["n_misses"], 1)
            self.assertAlmostEqual(ev_res["lead_k_hit_rate"], 0.5, places=5)
            # Single release r=2 only: Event 1 at onset=10 has d=9 (censored at H=10!), never counted as miss
            ev_cens = evaluate_event_warnings_with_opportunities(
                obs_ev[:15], obs_val[:15], [2], {}, horizon_days=10, k_days=1
            )
            self.assertEqual(ev_cens["n_censored_events"], 1)
            self.assertEqual(ev_cens["n_eligible_events"], 0)
            # Earlier release r=2 censored (d=9) while later release r=3 has full opportunity (d=8) -> eligible!
            ev_recov = evaluate_event_warnings_with_opportunities(
                obs_ev[:15], obs_val[:15], [2, 3], {}, horizon_days=10, k_days=1
            )
            self.assertEqual(ev_recov["n_eligible_events"], 1)
            self.assertEqual(ev_recov["n_misses"], 1)

            # Bootstrap Gate 1: Ineligible original sample (29 < 30 days) MUST halt immediately
            res_inelig = moving_block_bootstrap_calendar(
                60,
                lambda idx: 0.003 if int(np.sum(idx < 29)) >= 30 else float("nan"),
                block_days=14,
                n_resamples=500,
                seed=42,
                alpha=0.025,
                delta=0.002,
            )
            self.assertEqual(res_inelig.status, "obs_inestimable")
            self.assertFalse(res_inelig.improved_above_zero)
            self.assertFalse(res_inelig.improved_above_delta)

            # Bootstrap Gate 3: Selective missingness (97.01% valid > 95%) caught by worst-case tail check with 0 warnings
            with warnings.catch_warnings(record=True) as bwlog:
                warnings.simplefilter("always")
                res_sel = moving_block_bootstrap_calendar(
                    60,
                    lambda idx: float("nan") if int(np.sum(idx < 29)) < 5 else (int(np.sum(idx < 29)) - 4.5) / 1000.0,
                    block_days=14,
                    n_resamples=2000,
                    seed=42,
                    alpha=0.025,
                )
            self.assertEqual(len(bwlog), 0, f"Unexpected warnings in bootstrap Gate 3: {[str(w.message) for w in bwlog]}")
            self.assertEqual(res_sel.status, "ci_inestimable_tail_risk")
            self.assertTrue(res_sel.tail_sensitive_to_missing)
            self.assertFalse(res_sel.improved_above_zero)

            # Tiny missingness (< alpha/2 = 1.25%) with strongly positive draws stays finite and passes cleanly
            call_cnt = {"n": 0}

            def _rare_miss_positive(idx) -> float:
                call_cnt["n"] += 1
                # First call is full_idx (obs_val); make 1 out of 200 resamples NaN (0.5% < 1.25%)
                if call_cnt["n"] == 2:
                    return float("nan")
                return 0.006 + 0.0001 * float(np.mean(idx % 5))

            res_rare = moving_block_bootstrap_calendar(
                60, _rare_miss_positive, block_days=7, n_resamples=200, seed=7, alpha=0.025, delta=0.002
            )
            self.assertEqual(res_rare.status, "ok")
            self.assertFalse(res_rare.tail_sensitive_to_missing)
            self.assertTrue(res_rare.improved_above_zero)
            self.assertTrue(res_rare.improved_above_delta)

            # Fixed-sequence evaluation: Day 1 pass, Day 2 fail, Day 3 pass -> confirmatory_lead_days == 1
            rng_b = np.random.default_rng(12)
            pos_s = rng_b.uniform(0.004, 0.008, size=60)
            zero_s = rng_b.uniform(-0.002, 0.002, size=60)
            r_d1 = moving_block_bootstrap_calendar(60, lambda idx: float(np.mean(pos_s[idx])), block_days=7, n_resamples=100, alpha=0.025)
            r_d2 = moving_block_bootstrap_calendar(60, lambda idx: float(np.mean(zero_s[idx])), block_days=7, n_resamples=100, alpha=0.025)
            r_d3 = moving_block_bootstrap_calendar(60, lambda idx: float(np.mean(pos_s[idx])), block_days=7, n_resamples=100, alpha=0.025)
            seq = evaluate_fixed_sequence_leads({1: r_d1, 2: r_d2, 3: r_d3})
            self.assertEqual(seq["confirmatory_lead_days"], 1)
            self.assertEqual(seq["per_lead_status"][3], "not_tested_after_stop")
            self.assertFalse(seq["passed_all_tested_leads"])

            # Non-monotonic latency backward scan: 0.0030 -> 0.0015 -> 0.0024 -> 0.0018 (delta=0.002)
            lat_b = locate_sustained_below_threshold_latency([0, 1, 2, 3], [0.0030, 0.0015, 0.0024, 0.0018], delta=0.002)
            self.assertEqual(lat_b["boundary_latency"], 3)
            self.assertEqual(lat_b["status"], "highest_tested_only_no_extrapolation")
            lat_b2 = locate_sustained_below_threshold_latency(
                [0, 1, 2, 3], [0.0030, 0.0015, 0.0024, 0.0018], delta=0.002, min_tail_levels=2
            )
            self.assertIsNone(lat_b2["boundary_latency"])
            self.assertEqual(lat_b2["status"], "insufficient_tail_levels")
            lat_ok = locate_sustained_below_threshold_latency([0, 1, 2, 3], [0.0030, 0.0015, 0.0012, 0.0009], delta=0.002)
            self.assertEqual(lat_ok["boundary_latency"], 1)
            self.assertEqual(lat_ok["status"], "localized")

            # Directional & TOST Bootstrap: [-0.010, -0.004] is degraded, NOT equivalent!
            deg_series = rng_b.uniform(-0.010, -0.004, size=60)
            res_deg = moving_block_bootstrap_calendar(
                n_calendar_days=60,
                stat_fn=lambda idx: float(np.mean(deg_series[idx])),
                block_days=7,
                n_resamples=100,
                delta=0.002,
            )
            self.assertEqual(res_deg.status, "ok")
            self.assertTrue(res_deg.significant_two_sided)
            self.assertTrue(res_deg.degraded_below_zero)
            self.assertFalse(res_deg.improved_above_zero)
            self.assertTrue(res_deg.below_delta_upper)
            self.assertFalse(res_deg.equivalent_within_delta)

            # Tight zero-centered series within [-0.002, +0.002] supports TOST equivalence
            eq_series = rng_b.uniform(-0.0005, 0.0005, size=60)
            res_eq = moving_block_bootstrap_calendar(
                n_calendar_days=60,
                stat_fn=lambda idx: float(np.mean(eq_series[idx])),
                block_days=7,
                n_resamples=100,
                delta=0.002,
            )
            self.assertEqual(res_eq.status, "ok")
            self.assertTrue(res_eq.equivalent_within_delta)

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

        self.assertEqual(UNET_BASE_CH, 16)
        for c_in, t_out in [(79, 7), (149, 7), (132, 10), (202, 10), (272, 10)]:
            n_params = count_unet_params_analytical(c_in, t_out, base_ch=UNET_BASE_CH)
            self.assertLess(n_params, 400_000, f"U-Net exceeded 400k params: {n_params}")

        x0 = GRID_X0_M + REGIONS["r1_us"].canvas_cols[0] * GRID_CELL_M
        y0 = GRID_Y0_M - REGIONS["r1_us"].canvas_rows[0] * GRID_CELL_M
        lon0, lat0 = ease2_xy_to_lonlat_scalar(x0, y0)
        self.assertAlmostEqual(lon0, -126.22406639004247, places=6)
        self.assertAlmostEqual(lat0, 40.502171424234724, places=6)


if __name__ == "__main__":
    unittest.main()
