"""Batch 2 contracts, synthetic data only."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import zarr

from configs.constants import QUANTILES, REGIONS, build_run_id
from src.data.dataset import PixelSequenceDataset, UNetPatchDataset
from src.eval.events import evaluate_pixel_events
from src.eval.exp4_operational import TRACKS, latency_boundaries, rain_swap_errors, scenarios
from src.eval.metrics import probability_metrics
from src.eval.reports import CONTRACTS, bh_fdr, write_reports
from src.models.unet import MinimalUNet2D
from src.train.trainer import (
    FastPixelTensorCache,
    TrainConfig,
    build_torch_model,
    count_trainable_params,
    predict_torch_to_zarr,
    train_unet_run,
    unet_center_loss,
)

pytest_plugins = ["src.tests.test_train_eval"]


def test_unet_loss_and_mosaic():
    assert count_trainable_params(MinimalUNet2D(302, 10)) < 400000
    x = torch.full((2, 2, 32, 32), 100.0, requires_grad=True)
    y = torch.zeros(2, 2, 16, 16)
    valid = torch.zeros_like(y, dtype=torch.bool)
    valid[:, 0] = True
    valid[0, 1, 0, 0] = True
    y[:, 0] = 98
    loss = unet_center_loss(x, y, valid)
    assert loss.item() == 51
    loss.backward()
    assert x.grad.count_nonzero() == 513
    assert not x.grad[:, :, :8].any()
    patches = UNetPatchDataset(SimpleNamespace(region="r1_us", split="val"))
    pred = np.zeros((len(patches.tiles), 1, 32, 32))
    pred[:, :, 8:24, 8:24] = 3
    assert np.all(patches.mosaic(pred) == 3)


def test_unet_run(tmp_path, monkeypatch):
    from src.data.dataset import resolve_feature_schema
    from src.train import trainer

    region = "r1_us"
    monkeypatch.setitem(
        REGIONS, region, replace(REGIONS[region], roi_shape=(17, 19), canvas_shape=(33, 35))
    )

    def dataset(region, stage, group, split, **kw):
        shape = (33, 35)
        mask = np.zeros(shape, bool)
        mask[8:-8, 8:-8] = True
        fields = (
            np.ones((14, *shape, 5), "f4"),
            np.zeros((7, *shape, 0), "f4"),
            np.ones((*shape, 9), "f4"),
            np.ones((7, *shape), "f4"),
        )
        return SimpleNamespace(
            region=region,
            schema=resolve_feature_schema(stage, group),
            split=split,
            mask=mask,
            pixels=np.argwhere(mask),
            refs=[2200],
            hist_len=14,
            horizon=7,
            lead0=False,
            depth="surf",
            cache_nwp=lambda: None,
            fields=lambda ref: fields,
            stats={"era5_sm_surf": {"clim": np.zeros((365, *shape)), "std": np.ones(shape)}},
        )

    monkeypatch.setattr(trainer, "PixelSequenceDataset", dataset)
    summary = train_unet_run(
        TrainConfig("tiny", max_epochs=1, max_samples_per_epoch=512),
        region=region,
        stage="s1",
        group="g1_cyg",
        depth="surf",
        base_runs_dir=tmp_path,
        device_str="cpu",
    )
    assert summary["best_isolated_epoch"] == 1
    assert np.isfinite(zarr.open(summary["preds"]["val"])["pred_phys"][:]).all()


@pytest.mark.parametrize("stage,name", [("s1", "ealstm_q"), ("s2", "encdec_ealstm_q")])
def test_quantiles(mini_region, stage, name):
    region, folder = mini_region
    ds = PixelSequenceDataset(region, stage, "g1_cyg", "val")
    ds.refs = ds.refs[:33]
    cache = FastPixelTensorCache(ds)
    model = build_torch_model(name, ds.schema, ds.horizon)
    g = zarr.open(
        str(predict_torch_to_zarr(model, name, cache, "cpu", folder / "q.zarr", attrs={}))
    )
    np.testing.assert_allclose(g["quantile"][:], QUANTILES)
    for key in ("pred_phys", "pred_z"):
        assert g[key + "_q"].chunks == (32, 1, 7, 4, 4)
        assert g[key + "_q"].shape == (33, ds.horizon, 7, 4, 4)
        np.testing.assert_allclose(g[key + "_q"][:, :, 3], g[key][:])
    m = probability_metrics(np.arange(7)[None, :], np.array([3]))
    assert m["picp_80"] == m["picp_90"] == 1
    assert m["mpiw_80"] == 4 and m["mpiw_90"] == 6
    assert m["crps_approx"] == 2 * m["pinball"]


def test_dual_track_and_swap():
    grid = list(scenarios())
    assert len(set(grid)) == 192
    for s in grid:
        assert s.latency("rt1_smap") == (0, s.smap)
        assert s.latency("rt3_cyg_smap", True) == (
            (0, 0) if s.track == TRACKS[1] else (s.cyg, s.smap)
        )
    x = np.ones((4, 2))
    y = x * 0
    y[0] = np.nan
    errors = rain_swap_errors(5 * x, x, 4 * x, 3 * x, y)
    assert (errors["paired_diff"] == 3).all() and (errors["n"] == 3).all()
    curve = [dict(cyg=i, lead=1, upper=0.004 if i == 5 else 0.001) for i in range(8)]
    for point in curve:
        point["full_eligible_estimable"] = True
    assert next(latency_boundaries(curve))["all_points_full_eligible"]
    curve[2]["full_eligible_estimable"] = False
    conditional = next(latency_boundaries(curve))
    assert conditional["boundary_latency"] == 6
    assert not conditional["all_points_full_eligible"]


@pytest.mark.parametrize("group,latest", [("cf5b_cyg_3d", False), ("cf5b_cyg_latest_match", True)])
def test_subsampling(mini_region, group, latest):
    from src.eval.counterfactual import (
        apply_fixed_phase_subsampling,
        apply_latest_matched_sparse_hist,
    )

    region, _ = mini_region
    ds = PixelSequenceDataset(region, "s1", group, "train", sub_step_days=3, sub_phase=2)
    ds.refs = ds.refs[40:43]
    ref = ds.refs[1]
    raw = ds.sat["cyg"][: ref + 3]
    z = ds._z("cyg_sm", raw, np.arange(len(raw)))
    z[ref + 1 :] = 999
    expect = (
        apply_latest_matched_sparse_hist(z, ds.land, ref, phase_offset=2)
        if latest
        else apply_fixed_phase_subsampling(z, ds.land, 3, 2)[ref - 13 : ref + 1]
    )
    cache = FastPixelTensorCache(ds)
    np.testing.assert_allclose(ds.fields(ref)[0], expect.transpose(0, 2, 3, 1))
    np.testing.assert_allclose(
        cache.get_date_batch(ref)[0], expect[:, :, cache.rows, cache.cols].transpose(2, 0, 1)
    )
    batch = next(cache.sample_epoch_batches(6, 6, np.random.default_rng(0)))
    assert batch[0].shape == (6, 14, 5)


@pytest.mark.parametrize("h", [7, 10])
def test_opportunities(h):
    obs = np.zeros(h + 1)
    obs[h - 3 : h - 1] = -2
    pred = obs[None, 1:]
    q = np.ones_like(obs)
    event = evaluate_pixel_events(pred, [1], obs, -q, q)["dry"]
    assert event["warnings"][h - 4]["lead_k_hit_rate"] == 1
    assert np.isnan(event["daily"][h - 3]["tpr"])
    assert event["daily"][h - 3]["n_pos"] == 1
    assert (
        evaluate_pixel_events(pred * np.nan, [1], obs, -q, q)["dry"]["warnings"][1]["n_misses"] == 1
    )
    obs[:] = 0
    obs[-2:] = -2
    assert (
        evaluate_pixel_events(pred, [1], obs, -q, q)["dry"]["warnings"][1]["n_censored_events"] == 1
    )


def test_reports(tmp_path):
    rid = build_run_id("r1_us", "e1", "s1", "g1_cyg", "era5", "surf", "y", "unet", 42)
    row = dict(run_id=rid, p_value=0.02)
    write_reports(tmp_path, [row], [row], [row], [row])
    for name, cols in CONTRACTS.items():
        assert tuple(pd.read_parquet(tmp_path / (name + ".parquet")).columns) == cols
    np.testing.assert_allclose(bh_fdr([0.04, np.nan, 0.01]), [0.04, np.nan, 0.02])


def test_factorial_and_grid_contract(mini_region):
    from src.eval.reports import grid_rows
    from src.eval.run_eval import evaluate_exp3_factorial, evaluate_run_grid
    from src.train.batches import GROUPS
    from src.train.trainer import save_predictions_zarr

    region, folder = mini_region
    ds = PixelSequenceDataset(region, "s2", "g2_smap", "val")
    ds.refs = ds.refs[:30]
    cache = FastPixelTensorCache(ds)
    paths = {}
    for j, group in enumerate(GROUPS):
        rid = build_run_id(region, "e3", "s2", group, "era5", "surf", "y", "encdec_lstm", 42)
        paths[group] = save_predictions_zarr(
            folder / (group + ".zarr"),
            cache,
            np.full((30, 16, 10), j),
            attrs=dict(region=region, group=group, depth="surf", run_id=rid, model="encdec_lstm"),
        )
    result = evaluate_exp3_factorial(paths, n_resamples=10)
    assert len(result["pairs"]) == 100
    assert len(result["mae_by_lead"]) == 9
    assert result["primary"]["by_lead"][1]["spatial_median_B_minus_D"]["diff"] < 0
    grid = evaluate_run_grid(paths["g2_smap"])
    assert len(grid["slices"]["delta_mag"]) == 4
    assert sum(x["n_pixel_days"] for x in grid["slices"]["age_smap_x_age_cyg"].values()) == 480
    write_reports(folder, grid_rows(grid), pairs=result["pairs"])
    assert pd.read_parquet(folder / "pairwise_sig.parquet").p_fdr.notna().all()


def test_treeshap_native():
    from src.models.lgbm import LGBMForecaster

    x = np.random.default_rng(12).normal(size=(64, 2))
    model = LGBMForecaster((1,), params={"n_estimators": 3, "min_child_samples": 4, "n_jobs": 1})
    model.fit(x, {1: x[:, 0]})
    summary = model.treeshap_summary(x, ["a", "b"], batch_size=8)
    expected = model.models[1].predict(x, pred_contrib=True)
    np.testing.assert_allclose(summary[1]["a"]["mean_abs_shap"], abs(expected[:, 0]).mean())


def test_separate_climatologies_and_sample_gate():
    from src.eval.events import daily_scores

    obs = np.r_[np.zeros(10), np.ones(10), np.nan]
    pred = obs + 3
    scores = daily_scores(pred, obs, 0.5, pred_threshold=3.5)
    assert scores["n_pos"] == scores["n_neg"] == 10
    assert scores["roc_auc"] == scores["tpr"] == scores["csi"] == 1
    assert scores["fpr"] == 0
    small = daily_scores(pred[1:], obs[1:], 0.5, pred_threshold=3.5)
    assert small["inestimable_reason"] and np.isnan(small["tpr"])
    x = np.full(11, 0.6)
    x[4:6] = 0
    q = np.ones_like(x)
    result = evaluate_pixel_events(
        x[None, 1:] + 3, [1], x, q * 0.2, q * 0.8, pred_q20=q * 3.2, pred_q80=q * 3.8
    )
    assert result["dry"]["warnings"][3]["n_hits"] == 1


def test_site_gain_direction_and_fdr(tmp_path):
    from src.eval.reports import site_pairs

    def rows(group, gain):
        for i in range(5):
            for mode in ("phys", "anom"):
                yield dict(
                    region="r1_us",
                    depth="surf",
                    root_depth_class="full",
                    pixel_site_id=str(i),
                    lead=1,
                    site_ref_mode=mode,
                    group=group,
                    run_id=group,
                    acc=gain,
                    kge=gain,
                    mae_state=1 - gain,
                    mae_delta=1 - gain,
                    r_delta=gain,
                    dir_hit_phys_sig=gain,
                    dir_hit_sig=gain,
                )

    pairs = site_pairs(list(rows("smap", 0)), list(rows("dual", 0.2)))
    assert sum(a["metric"] == "acc" for a in pairs) == 1
    assert {"kge", "dir_hit_sig", "mae_delta"} <= {a["metric"] for a in pairs}
    assert all(a["diff_value"] > 0 for a in pairs)
    write_reports(
        tmp_path, pairs=[*pairs, dict(p_value=0.01, p_fdr=np.nan, inference="fixed_sequence")]
    )
    table = pd.read_parquet(tmp_path / "pairwise_sig.parquet")
    assert np.isnan(table.p_fdr.iloc[-1])
    assert table.p_fdr.iloc[0] == pairs[0]["p_fdr"]


@pytest.mark.parametrize("name", ["encdec_lstm", "encdec_ealstm", "encdec_ealstm_q"])
def test_initial_decoder_one_step(name):
    from src.data.dataset import resolve_feature_schema

    model = build_torch_model(name, resolve_feature_schema("s3", "rt1_smap"), 1, lead0=True).eval()
    h, f, s = torch.randn(2, 14, 15), torch.randn(2, 10, 8), torch.randn(2, 12)
    with torch.no_grad():
        y = model(h, f, s)
        assert y.shape[:2] == (2, 1)
        torch.testing.assert_close(y, model(h, torch.zeros_like(f), s))


def test_unlock_preserves_weights(mini_region, monkeypatch):
    from hashlib import sha256
    from pathlib import Path

    from configs import paths
    from src.train import batches

    region, folder = mini_region
    monkeypatch.setattr(batches, "RUNS_DIR", folder)
    monkeypatch.setattr(paths, "RUNS_DIR", folder)
    original = PixelSequenceDataset.__init__

    def small(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self.refs = self.refs[-2:]

    monkeypatch.setattr(PixelSequenceDataset, "__init__", small)
    args = SimpleNamespace(test=False, dry_run=False, epochs=1, device="cpu")

    def fit():
        return batches.Batch(args, region, "surf").fit("s2", "g2_smap", "encdec_ealstm_q", 42)

    result = fit()
    root = Path(result["run_dir"])

    def hashes():
        return {p.name: sha256(p.read_bytes()).hexdigest() for p in root.glob("*.pt")}

    before = hashes()
    assert len(before) == 2
    monkeypatch.setattr(batches, "train_torch_pixel_run", lambda *a, **kw: pytest.fail("retrained"))
    args.test = True
    unlocked = fit()
    assert before == hashes()
    for key in ("test", "test_isolated_selected"):
        g = zarr.open(unlocked["preds"][key], mode="r")
        assert g.attrs["split"] == "test"
        assert g["pred_z_q"].chunks[:3] == (2, 1, 7)
        assert g["pred_z_q"].shape == (2, 10, 7, 4, 4)
    assert fit()["preds"] == unlocked["preds"]


def test_seed_mean_before_error_and_grid_gate(mini_region):
    from src.eval.run_eval import evaluate_run_grid, load_preds_zarr
    from src.train.trainer import save_predictions_zarr

    region, folder = mini_region
    ds = PixelSequenceDataset(region, "s1", "g2_smap", "val")
    ds.refs = ds.refs[:32]
    cache = FastPixelTensorCache(ds)
    files = []
    for seed, value in [(42, -1), (1024, 0), (2026, 1)]:
        rid = build_run_id(region, "e1", "s1", "g2_smap", "era5", "surf", "y", "lstm", seed)
        y = np.full((32, 16, 7), value, dtype="f4")
        y[1:, 0] = np.nan
        files.append(
            save_predictions_zarr(
                folder / f"{seed}.zarr",
                cache,
                y,
                attrs=dict(region=region, group="g2_smap", depth="surf", run_id=rid),
            )
        )
    assert np.nanmax(abs(load_preds_zarr(files)["pred_z"])) == 0
    result = evaluate_run_grid(files[0], compare_path=files[1])
    overall = result["overall_by_lead"][1]
    assert overall["n_pixels"] == overall["n_paired_pixels"] == 16
    assert overall["n_valid"] == overall["n_joint"] == 32 * 15 + 1
    ensemble = evaluate_run_grid(files, include_slices=False)["overall_by_lead"][1]
    middle = evaluate_run_grid((files[1],), include_slices=False)["overall_by_lead"][1]
    assert ensemble["mae_phys"] == pytest.approx(middle["mae_phys"])
    row = result["slices"]["smm_q"]["q1_short"]["by_lead"][1]
    assert row["n_pixels"] == row["n_paired_pixels"] == 15
    assert row["inestimable_reason"] and np.isnan(row["mae_phys"])
    assert row["paired_inestimable_reason"] and np.isnan(row["paired_mae_gain"])


def test_s2_frozen_baselines_and_oof(mini_region, monkeypatch):
    from src.models.lgbm import LGBMForecaster
    from src.train.baselines import (
        fit_causal_oof_lead0_lgbm,
        run_b3_latest_only,
        run_statistical_baselines,
    )
    from src.train.batches import supplement_predictions

    region, folder = mini_region
    original = PixelSequenceDataset.__init__

    def small(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self.refs = self.refs[-12:]

    monkeypatch.setattr(PixelSequenceDataset, "__init__", small)
    params = LGBMForecaster.default_params
    monkeypatch.setattr(
        LGBMForecaster, "default_params", lambda self: dict(params(self), n_jobs=1, n_estimators=3)
    )
    bundle = fit_causal_oof_lead0_lgbm(
        region, "s2", "g0_lead0_smap", "surf", n_folds=2, base_runs_dir=folder
    )
    runs = run_statistical_baselines(
        region, "s2", "surf", lead0_bundle=bundle, base_runs_dir=folder
    )
    runs["b3"] = run_b3_latest_only(region, "cyg", "surf", stage="s2", base_runs_dir=folder)
    monkeypatch.setattr(LGBMForecaster, "fit", lambda *a, **kw: pytest.fail("baseline refit"))
    init = supplement_predictions(bundle["run_summary"], ("test",))
    for result in runs.values():
        supplement_predictions(result, ("test",), initial=init)
        store = zarr.open(result["preds"]["test"], mode="r")
        assert store["pred_phys"].shape == (12, 10, 4, 4)


def test_operational_ensemble_and_failure_denominator(mini_region, monkeypatch):
    from src.eval import exp4_operational as op
    from src.train.trainer import save_predictions_zarr

    region, folder = mini_region
    ds = PixelSequenceDataset(region, "s2", "g2_smap", "val")
    ds.refs = ds.refs[:32]
    cache = FastPixelTensorCache(ds)
    monkeypatch.setattr(op, "INSITU_DIR", folder)
    files = []
    for g in ("rt1_smap", "rt3_cyg_smap"):
        members = []
        for seed, k in enumerate((-1, 0, 1)):
            y = np.stack([cache.get_date_batch(ref)[-1] for ref in ds.refs])
            if g == "rt1_smap":
                y += k
                y[:, 0] = np.nan
            members.append(
                save_predictions_zarr(
                    folder / f"{g}{seed}.zarr",
                    cache,
                    y,
                    attrs=dict(
                        region=region, depth="surf", run_id=g + str(seed), group=g, seed=seed
                    ),
                )
            )
        files.extend([members, members])
    result = op.evaluate_scenario(files, np.zeros((32, 4, 4)), folder, 10, family_size=80)
    assert result[0]["n_eligible"] == 512 and result[0]["n_joint"] == 480
    assert result[0]["fail_rate_rt1"] == 1 / 16
    assert abs(result[0]["gain"]) < 1e-6


def test_unet_frozen_initial_cross_split(tmp_path, monkeypatch):
    from src.data.dataset import resolve_feature_schema
    from src.eval.exp4_operational import MODES, Scenario, frozen_predict
    from src.train import trainer

    region = "r1_us"
    shape = (32, 32)
    monkeypatch.setitem(
        REGIONS, region, replace(REGIONS[region], roi_shape=(16, 16), canvas_shape=shape)
    )
    mask = np.zeros(shape, bool)
    mask[8:-8, 8:-8] = True
    h = np.zeros((14, *shape, 15), "f4")
    tensors = (
        h,
        np.zeros((10, *shape, 8), "f4"),
        np.zeros((*shape, 12), "f4"),
        np.ones((1, *shape), "f4"),
    )

    def dataset(region, stage, group, split, **kw):
        assert kw["lead0"] and kw["latencies"] == {"cyg": 0, "smap": 1}
        return SimpleNamespace(
            region=region,
            split=split,
            mask=mask,
            pixels=np.argwhere(mask),
            refs=[2200],
            schema=resolve_feature_schema(stage, group),
            hist_len=14,
            horizon=10,
            lead0=True,
            depth="surf",
            cache_nwp=lambda: None,
            fields=lambda ref: tensors,
            stats={"era5_sm_surf": {"clim": np.zeros((365, *shape)), "std": np.ones(shape)}},
        )

    monkeypatch.setattr(trainer, "PixelSequenceDataset", dataset)
    torch.save(MinimalUNet2D(302, 1).state_dict(), tmp_path / "model.pt")
    run = dict(
        run_id=build_run_id(region, "e4", "s3", "rt1_smap", "era5", "surf", "y0", "unet", 42),
        run_dir=str(tmp_path),
        region=region,
        stage="s3",
        group="rt1_smap",
        depth="surf",
        model="unet",
        hist_met_mode=MODES[0],
        cfg_sha256="test",
        preds={"val": "unused"},
    )
    path = frozen_predict(run, Scenario(7, MODES[0], TRACKS[1], 4, 1), "test", device="cpu")
    g = zarr.open(str(path), mode="r")
    assert g["lead"][:].tolist() == [0] and g["pred_phys"].shape == (1, 1, 16, 16)
    assert g.attrs["split"] == "test" and g.attrs["source_latency"] == [0, 0]
    ds = dataset(region, "s3", "rt1_smap", "test", lead0=True, latencies={"cyg": 0, "smap": 1})
    cache = trainer.FastPixelTensorCache(ds, spatial=True)
    h[..., ds.schema.zeroed_hist_indices()[0]] = 1
    with pytest.raises(AssertionError, match="closed hist"):
        trainer.verify_spatial_slots(cache)


def test_last_calendar_day_initial(mini_region):
    from src.data.daily import ISO
    from src.eval.run_eval import evaluate_run_grid
    from src.train.trainer import save_predictions_zarr

    region, folder = mini_region
    ds = PixelSequenceDataset(region, "s1", "g0_lead0_smap", "val")
    ds.refs = list(range(len(ISO) - 31, len(ISO)))
    cache = FastPixelTensorCache(ds)
    path = save_predictions_zarr(
        folder / "initial.zarr",
        cache,
        np.zeros((31, 16, 1)),
        attrs=dict(region=region, depth="surf"),
    )
    result = evaluate_run_grid(path, include_events=True)
    assert 0 in result["overall_by_lead"]
    assert "rain48h_drydown_diag" not in result["slices"]["post_storm"]
    assert not result["events"]


def test_short_grid_quantiles(mini_region):
    from src.eval.run_eval import evaluate_run_grid
    from src.train.trainer import save_predictions_zarr

    region, folder = mini_region
    ds = PixelSequenceDataset(region, "s1", "g2_smap", "val")
    ds.refs = ds.refs[:20]
    y = np.zeros((20, 16, 7, len(QUANTILES)), dtype="f4")
    y[0, 0, 0, 0] = np.nan
    path = save_predictions_zarr(
        folder / "q.zarr",
        FastPixelTensorCache(ds),
        y,
        attrs=dict(region=region, depth="surf", run_id="q"),
    )
    for source in (path, [path]):
        row = evaluate_run_grid(source, include_slices=False)["overall_by_lead"][1]
        assert row["n_valid"] == 320 and row["n_prob"] == 319
        assert np.isfinite(row["mae_phys"]) and np.isfinite(row["pinball"])


def test_mixed_fdr(tmp_path):
    pairs = [
        dict(p_value=0.04, p_fdr=0.07),
        dict(p_value=0.01, inference="exploratory_bh"),
        dict(p_value=0.005, inference="fixed_sequence"),
    ]
    write_reports(tmp_path, pairs=pairs)
    table = pd.read_parquet(tmp_path / "pairwise_sig.parquet")
    np.testing.assert_allclose(table.p_fdr, [0.07, 0.02, np.nan])


def test_exp3_confirmatory_settings(monkeypatch):
    from configs.constants import SEEDS_MULTI
    from src.eval import run_eval

    groups = ("e3a_smap_nofut", "e3b_dual_nofut", "g2_smap", "g4_cyg_smap")
    dates = np.arange("2024-01-01", "2024-04-01", dtype="datetime64[D]")
    truth = np.zeros((len(dates), 1, 1, 1))
    attrs = dict(region="r1_us", depth="surf", model="encdec_lstm", ensemble_seeds=SEEDS_MULTI)
    bundles = {
        group: dict(attrs=dict(attrs, group=group), ref_date=dates, lead=[1], pred_phys=truth + i)
        for i, group in enumerate(groups)
    }
    monkeypatch.setattr(run_eval, "load_preds_zarr", bundles.__getitem__)
    monkeypatch.setattr(run_eval, "load_obs_aligned", lambda *a, **kw: (truth, truth))
    monkeypatch.setattr(run_eval, "evaluation_mask", lambda *a: np.ones((1, 1), bool))

    def contrast():
        result = run_eval.evaluate_exp3_2x2(*groups, n_resamples=20)
        return result["by_lead"][1]["spatial_median_A_minus_B"]

    main = contrast()
    assert main["inference"] == "fixed_sequence" and np.isnan(main["p_fdr"])
    for key, value in [
        ("val_mode", "isolated"),
        ("rad_mode", "ssr"),
        ("max_age_days", 14),
        ("checkpoint", "model_isolated.pt"),
    ]:
        member = bundles[groups[-1]]["attrs"]
        member[key] = value
        test = contrast()
        assert test["inference"] == "exploratory_bh" and np.isfinite(test["p_fdr"])
        del member[key]
