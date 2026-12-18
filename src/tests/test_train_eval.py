"""End-to-end regression tests for Batch-1 training, baselines, invariance, and evaluation."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import zarr

from configs import paths
from configs.constants import REGIONS, STATIC_PHYSICAL_RAW_VARS, TRAIN_END, build_run_id
from src.data.daily import ISO
from src.data.dataset import PixelSequenceDataset
from src.eval.run_eval import evaluate_exp3_2x2, evaluate_exp5a_frozen, evaluate_run_grid
from src.train.baselines import fit_causal_oof_lead0_lgbm, run_statistical_baselines
from src.train.trainer import (
    FastPixelTensorCache,
    TrainConfig,
    assert_model_param_contract,
    build_torch_model,
    count_trainable_params,
    train_lgbm_pixel_run,
    train_torch_pixel_run,
)


@pytest.fixture
def mini_region(tmp_path, monkeypatch):
    """Build a minimal 20x20 canvas (4x4 ROI) region with synthetic processed & stats Zarrs."""
    region = "r1_us"
    shape = (20, 20)
    roi_shape = (4, 4)
    monkeypatch.setitem(
        REGIONS, region, replace(REGIONS[region], canvas_shape=shape, roi_shape=roi_shape)
    )
    monkeypatch.setattr(paths, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(paths, "STATS_DIR", tmp_path / "stats")

    rng = np.random.default_rng(7)
    stats = zarr.open_group(str(paths.stats_region_dir(region) / "train.zarr"), mode="w")
    stats.attrs.update(
        fit_end_date=TRAIN_END, region=region, rain_neighbors="canvas_land_mask"
    )

    def _make_store(name: str):
        g = zarr.open_group(str(paths.processed_region_dir(region) / f"{name}.zarr"), mode="w")
        if name.endswith("_daily"):
            g.array("init_date" if name == "nwp_daily" else "date", ISO)
        return g

    def _add_stat(key: str, std_val: float = 0.05):
        p = stats.require_group(key)
        p.attrs["fit_end_date"] = TRAIN_END
        p.full("clim", shape=(365, *shape), fill_value=0.2, dtype="f4")
        p.full("std", shape=shape, fill_value=std_val, dtype="f4")
        if key.startswith("era5_sm_"):
            p.array("sig_thresh_m3m3", np.linspace(0.005, 0.02, 10).astype("f4"))

    static = _make_store("static")
    static.attrs["fit_end_date"] = TRAIN_END
    for name in STATIC_PHYSICAL_RAW_VARS:
        static.full(name, shape=shape, fill_value=1.0, dtype="f4")
        stats.require_group(name).attrs.update(mean=0.5, std=1.0)
    static.ones("canvas_land_mask", shape=shape, dtype="i4")
    mask = np.zeros(shape, dtype="i4")
    mask[8:-8, 8:-8] = 1
    static.array("valid_land_mask", mask)
    static.array("regional_land_mask", mask)
    static.zeros("smm_q_surf_bin", shape=shape, dtype="i4")
    static.zeros("smm_q_bin", shape=shape, dtype="i4")
    static.zeros("vod_q_bin", shape=shape, dtype="i4")
    static.zeros("elev_std_bin", shape=shape, dtype="i4")
    static.zeros("irrig_crop_bin", shape=shape, dtype="i4")

    n_days = len(ISO)
    t_store = _make_store("target_daily")
    base_sm = (0.25 + 0.04 * rng.standard_normal((n_days, *shape))).astype("f4")
    for layer in ("surf", "shal", "root"):
        t_store.array(f"era5_sm_{layer}", base_sm)
        _add_stat(f"era5_sm_{layer}", std_val=0.04)

    for sat, rate in (("cyg", 0.7), ("smap", 0.5), ("amsr2", 0.8)):
        s_store = _make_store(f"{sat}_daily")
        arr = base_sm.copy()
        arr[rng.random(arr.shape) > rate] = np.nan
        s_store.array(f"{sat}_sm", arr)
        _add_stat(f"{sat}_sm", std_val=0.05)

    m_store = _make_store("met_era5_daily")
    for k, val in (("met_tp", 2.0), ("met_t2m", 290.0), ("met_d2m", 280.0), ("met_ssrd", 200.0)):
        m_store.full(k, shape=(n_days, *shape), fill_value=val, dtype="f4")
        if k != "met_tp":
            _add_stat(k, std_val=5.0)
    _add_stat("met_log_tp", std_val=1.0)
    _add_stat("met_log_tp_3x3", std_val=1.0)

    n_store = _make_store("nwp_daily")
    n_store.attrs.update(init_utc_hour=12, rad_mode="ssrd")
    n_store.array("lead", np.arange(1, 11, dtype="i4"))
    for k, base in (("nwp_tp", 1.5), ("nwp_t2m", 291.0), ("nwp_d2m", 281.0), ("nwp_ssrd", 195.0)):
        arr = (base + 0.5 * rng.standard_normal((n_days, 10, *shape))).astype("f4")
        if k == "nwp_tp":
            arr = np.maximum(arr, 0.0)
        else:
            # Inject missing NWP on a few train/val days to exercise mask_missing_nwp
            arr[20, 3, :, :] = np.nan
            arr[1900, 7, :, :] = np.nan
        n_store.array(k, arr)
    for var, std_val in (
        ("nwp_log_tp", 1.0),
        ("nwp_log_tp_3x3", 1.0),
        ("nwp_t2m", 5.0),
        ("nwp_d2m", 5.0),
        ("nwp_ssrd", 5.0),
    ):
        for lead in range(1, 11):
            _add_stat(f"{var}/lead_{lead}", std_val=std_val)

    zarr.consolidate_metadata(stats.store)
    return region, tmp_path / "runs"


def test_fast_cache_matches_pixel_dataset_bit_for_bit(mini_region):
    region, _ = mini_region
    cases = [
        ("s1", "g4_cyg_smap", "val", {}),
        ("s1", "g4_cyg_smap", "val", {"hist_len": 7, "latencies": {"cyg": 7, "smap": 2}}),
        ("s2", "e3a_smap_nofut", "val", {}),
        ("s2", "g4_cyg_smap", "val", {"latencies": {"cyg": 3, "smap": 1}}),
        (
            "s3",
            "rt3_cyg_smap",
            "train",
            {"latencies": {"cyg": 5, "smap": 2}, "hist_met_mode": "fixed_old_12z_12_132h"},
        ),
        (
            "s3",
            "rt3_cyg_smap",
            "val",
            {
                "latencies": {"cyg": 4, "smap": 1},
                "hist_met_mode": "rolling_daily_12z_12_36h",
                "swap_rain": True,
                "max_age_days": 14,
            },
        ),
        (
            "s3",
            "rt3_cyg_smap",
            "val",
            {"latencies": {"cyg": 6, "smap": 0}, "hist_met_mode": "fixed", "swap_rain": True},
        ),
        (
            "s3",
            "rt3_cyg_smap",
            "val",
            {"latencies": {"cyg": 2, "smap": 1}, "hist_met_mode": "fixed", "lead0": True},
        ),
        (
            "s3",
            "rt0_nosat",
            "val",
            {"hist_met_mode": "rolling", "lead0": True},
        ),
    ]
    for stage, group, split, kw in cases:
        ds = PixelSequenceDataset(region, stage, group, split, depth="surf", **kw)
        cache = FastPixelTensorCache(ds)
        assert cache.fast_mode is True
        check_days = sorted({0, min(5, len(ds.refs) - 1), len(ds.refs) - 1})
        if split == "train" and 20 in ds.refs:
            check_days.append(ds.refs.index(20))
        for day_i in check_days:
            xh_b, xf_b, xs_b, y_b = cache.get_date_batch(int(ds.refs[day_i]))
            for pix_i in (0, len(ds.pixels) // 2, len(ds.pixels) - 1):
                h, f, s, y = ds[day_i * len(ds.pixels) + pix_i]
                np.testing.assert_allclose(xh_b[pix_i], h, rtol=0, atol=1e-6, equal_nan=True)
                np.testing.assert_allclose(xf_b[pix_i], f, rtol=0, atol=1e-6, equal_nan=True)
                np.testing.assert_allclose(xs_b[pix_i], s, rtol=0, atol=1e-6, equal_nan=True)
                np.testing.assert_allclose(y_b[pix_i], y, rtol=0, atol=1e-6, equal_nan=True)
        # Also verify sample_epoch_batches yields tensors matching get_date_batch shapes & finiteness
        rng = np.random.default_rng(123)
        xb_h, xb_f, xb_s, xb_y = next(cache.sample_epoch_batches(64, 32, rng))
        assert xb_h.shape == (32, ds.hist_len, len(ds.schema.hist_channels))
        assert xb_f.shape == (32, ds.horizon, len(ds.schema.fut_channels))
        assert xb_s.shape == (32, 12 if stage == "s3" else 9)
        assert xb_y.shape == (32, 1 if ds.lead0 else ds.horizon)
        assert np.isfinite(xb_h).all() and np.isfinite(xb_f).all() and np.isfinite(xb_s).all()


def test_param_count_contracts():
    from src.data.dataset import resolve_feature_schema

    m_s1_single = build_torch_model("lstm", resolve_feature_schema("s1", "g1_cyg"), t_out=7)
    assert_model_param_contract("lstm", resolve_feature_schema("s1", "g1_cyg"), count_trainable_params(m_s1_single))

    m_s1_dual = build_torch_model("lstm", resolve_feature_schema("s1", "g4_cyg_smap"), t_out=7)
    assert_model_param_contract("lstm", resolve_feature_schema("s1", "g4_cyg_smap"), count_trainable_params(m_s1_dual))

    for grp in ("e3a_smap_nofut", "e3b_dual_nofut", "g2_smap", "g4_cyg_smap", "g_nosat", "g1_cyg"):
        sc = resolve_feature_schema("s2", grp)
        m = build_torch_model("encdec_lstm", sc, t_out=10)
        assert_model_param_contract("encdec_lstm", sc, count_trainable_params(m))

    for grp in ("rt0_nosat", "rt1_smap", "rt2_cyg", "rt3_cyg_smap"):
        sc = resolve_feature_schema("s3", grp)
        m = build_torch_model("encdec_lstm", sc, t_out=10)
        assert_model_param_contract("encdec_lstm", sc, count_trainable_params(m))


def test_train_eval_exp3_exp5a_and_baselines_end_to_end(mini_region):
    region, runs_dir = mini_region

    # 1. Causal OOF Lead-0 + statistical baselines
    l0 = fit_causal_oof_lead0_lgbm(
        region,
        "s1",
        "g0_lead0_smap",
        "surf",
        n_folds=2,
        max_samples_per_fold=500,
        eval_splits=("val",),
        base_runs_dir=runs_dir,
    )
    assert np.isfinite(l0["oof_train_z"]).any()
    b_res = run_statistical_baselines(
        region, "s1", "surf", lead0_bundle=l0, eval_splits=("val",), base_runs_dir=runs_dir
    )
    assert {"b0_clim", "b1_persist_anom", "b1_persist_phys", "b2_lin_decay", "b2_ar1"} <= set(b_res)

    # 2. Train Stage-2 EncDecLSTM on all 4 Exp-3 groups (2 epochs, tiny batch for fast test)
    summaries = {}
    for grp in ("e3a_smap_nofut", "e3b_dual_nofut", "g2_smap", "g4_cyg_smap"):
        rid = build_run_id(region, "e3", "s2", grp, "era5", "surf", "y", "encdec_lstm", 42)
        cfg = TrainConfig(
            run_id=rid,
            max_epochs=2,
            patience=2,
            batch_size=128,
            max_samples_per_epoch=512,
            seed=42,
        )
        summaries[grp] = train_torch_pixel_run(
            cfg,
            region=region,
            stage="s2",
            group=grp,
            depth="surf",
            model_name="encdec_lstm",
            eval_splits=("val",),
            device_str="cpu",
            base_runs_dir=runs_dir,
        )
        assert summaries[grp]["param_count"] == 417_409
        if grp in ("e3a_smap_nofut", "e3b_dual_nofut"):
            assert summaries[grp]["invariance_post"]["closed_fut_invariance_max_diff"] == 0.0
        assert Path(summaries[grp]["preds"]["val"]).is_dir()
        assert Path(summaries[grp]["preds"]["val_isolated_selected"]).is_dir()

    # 3. Evaluate grid + slices + Exp 3 2x2 Block Bootstrap
    ev_d = evaluate_run_grid(Path(summaries["g4_cyg_smap"]["preds"]["val"]), include_slices=True)
    assert np.isfinite(ev_d["mean_mae_phys"])
    assert "smap_age" in ev_d["slices"] and "post_storm" in ev_d["slices"]

    exp3 = evaluate_exp3_2x2(
        Path(summaries["e3a_smap_nofut"]["preds"]["val"]),
        Path(summaries["e3b_dual_nofut"]["preds"]["val"]),
        Path(summaries["g2_smap"]["preds"]["val"]),
        Path(summaries["g4_cyg_smap"]["preds"]["val"]),
        n_resamples=50,
    )
    assert exp3["by_lead"][1]["four_group_E_J"]["full_eligible_estimable"] is True
    assert "confirmatory_lead_days" in exp3["fixed_sequence_with_fut_C_minus_D"]

    # 4. Evaluate Exp 5A frozen temporal sensitivity on g4_cyg_smap
    exp5a = evaluate_exp5a_frozen(
        Path(summaries["g4_cyg_smap"]["run_dir"]), split="val", shuffle_repeats=2, device_str="cpu"
    )
    assert np.isfinite(exp5a["cf0_orig"]["mean_mae_phys"])
    assert np.isfinite(exp5a["cf3_shuffle"]["mean_mae_phys"])

    # 5. Train LGBM run
    rid_lgb = build_run_id(region, "e1", "s1", "g1_cyg", "era5", "surf", "y", "lgbm", 42)
    lgb_sum = train_lgbm_pixel_run(
        TrainConfig(run_id=rid_lgb, max_samples_per_epoch=400, seed=42),
        region=region,
        stage="s1",
        group="g1_cyg",
        depth="surf",
        max_val_samples=200,
        n_jobs=1,
        eval_splits=("val",),
        base_runs_dir=runs_dir,
    )
    assert np.isfinite(lgb_sum["best_val_phys_mae"])
    assert json.loads((Path(lgb_sum["run_dir"]) / "run_summary.json").read_text())["model"] == "lgbm"
