"""Frozen baseline forecasters (B0-B3) and causal OOF Lead-0 initial-state estimators.

Implements the exact baseline suite from 《实验设计_v2_36km.md》 §四.2 & §六:
  - b0_clim         : climatology (z_hat = 0.0 -> theta_hat = clim[doy])
  - b1_persist_anom : anomaly persistence from strictly causal lead-0 state y0_hat(t0)
  - b1_persist_phys : physical persistence theta_hat(t0+tau) = theta_hat(t0)
  - b2_lin_decay    : per-lead linear decay alpha_tau * y0_hat(t0) fit on temporal OOF y0_hat
  - b2_ar1          : strict AR(1) decay (phi ** tau) * y0_hat(t0) fit on training anomalies
  - b3_latest_cyg   : minimal single-point latest valid CYGNSS obs + static -> direct multi-lead LGBM
  - b3_latest_smap  : minimal single-point latest valid SMAP obs + static -> direct multi-lead LGBM
"""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Any

from configs.constants import (
    SEED_DEFAULT,
    build_run_id,
)
from src.data.daily import DOY, TRAIN
from src.data.dataset import PixelSequenceDataset
from src.data.stats_fit import fit_ar1_phi, fit_per_lead_linear_decay
from src.train.trainer import (
    FastPixelTensorCache,
    TrainConfig,
    prepare_run_dir,
    save_predictions_zarr,
)


def fit_causal_oof_lead0_lgbm(
    region: str,
    stage: str,
    lead0_group: str,
    depth: str,
    *,
    scope: str = "B",
    seed: int = SEED_DEFAULT,
    n_folds: int = 5,
    max_samples_per_fold: int = 200_000,
    eval_splits: tuple[str, ...] = ("val",),
    hist_len: int = 14,
    max_age_days: int = 7,
    rad_mode: str = "ssrd",
    base_runs_dir: Path | None = None,
) -> dict[str, Any]:
    """Fit a strictly causal Lead-0 estimator (zero future met) with temporal-block OOF train preds.

    Returns dict containing:
      - `oof_train_z`: `(N_train_ref, N_pix)` float32 out-of-fold train initial state z-estimates
      - `preds_by_split`: `{split: list[(N_pix, 1) float32]}`
      - `run_summary`: persisted run metadata and `preds_{split}.zarr` paths
    """
    import numpy as np

    from src.models.lgbm import LGBMForecaster

    t0_wall = time.perf_counter()
    run_id = build_run_id(
        region,
        {"s1": "e1", "s2": "e3", "s3": "e4"}[stage],
        stage,
        lead0_group,
        "era5",
        depth,
        "y0",
        "lgbm",
        seed,
    )
    cfg = TrainConfig(
        run_id=run_id,
        seed=seed,
        hist_len=hist_len,
        max_age_days=max_age_days,
        rad_mode=rad_mode,
        max_samples_per_epoch=max_samples_per_fold,
        variant=f"oof{n_folds}_lead0",
    )
    run_path, cfg_sha = prepare_run_dir(
        cfg,
        extra_meta={
            "region": region,
            "stage": stage,
            "group": lead0_group,
            "depth": depth,
            "scope": scope,
        },
        base_runs_dir=base_runs_dir,
    )

    ds_kwargs = dict(
        rad_mode=rad_mode,
        depth=depth,
        hist_len=hist_len,
        max_age_days=max_age_days,
        scope=scope,
        lead0=True,
    )
    ds_train = PixelSequenceDataset(region, stage, lead0_group, "train", **ds_kwargs)
    tr_cache = FastPixelTensorCache(ds_train)

    def _collect_refs(cache: FastPixelTensorCache, ref_indices, max_n: int, rng):
        n_refs_sub = len(ref_indices)
        per_ref = min(cache.n_pixels, max(1, int(np.ceil(max_n / max(n_refs_sub, 1)))))
        xs, ys = [], []
        for ref in ref_indices:
            xh, xf, st, yy = cache.get_date_batch(int(ref))
            if per_ref < cache.n_pixels:
                sel = rng.choice(cache.n_pixels, size=per_ref, replace=False)
                xh, xf, st, yy = xh[sel], xf[sel], st[sel], yy[sel]
            n = len(xh)
            # Strictly exclude future array (already zeros when lead0=True)
            assert not np.any(xf), "Lead-0 estimator must receive zero future meteorology!"
            xs.append(np.concatenate([xh.reshape(n, -1), st], axis=1))
            ys.append(yy[:, 0])
        return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)

    def _predict_refs(model: LGBMForecaster, cache: FastPixelTensorCache, ref_indices):
        out = []
        for ref in ref_indices:
            xh, xf, st, _ = cache.get_date_batch(int(ref))
            assert not np.any(xf), "Lead-0 estimator must receive zero future meteorology!"
            feat = np.concatenate([xh.reshape(len(xh), -1), st], axis=1)
            out.append(model.predict(feat)[0].astype(np.float32))
        return out

    # Temporal-block K-fold OOF on train split (prevents autocorrelation leakage across adjacent days)
    fold_blocks = np.array_split(np.arange(tr_cache.n_refs), n_folds)
    oof_train = np.full((tr_cache.n_refs, tr_cache.n_pixels), np.nan, dtype=np.float32)
    rng = np.random.default_rng(seed)

    for k, val_pos in enumerate(fold_blocks):
        if len(val_pos) == 0:
            continue
        tr_pos = np.concatenate([fb for j, fb in enumerate(fold_blocks) if j != k])
        x_tr, y_tr = _collect_refs(tr_cache, tr_cache.refs[tr_pos], max_samples_per_fold, rng)
        fold_model = LGBMForecaster(leads=(0,), seed=seed + k)
        fold_model.fit(x_tr, {0: y_tr})
        fold_preds = _predict_refs(fold_model, tr_cache, tr_cache.refs[val_pos])
        for idx_local, pos in enumerate(val_pos):
            oof_train[pos] = fold_preds[idx_local]

    # Fit full-train Lead-0 model for val/test inference
    x_full, y_full = _collect_refs(tr_cache, tr_cache.refs, max_samples_per_fold, rng)
    full_model = LGBMForecaster(leads=(0,), seed=seed)
    full_model.fit(x_full, {0: y_full})
    with (run_path / "model_lgbm.pkl").open("wb") as fh:
        pickle.dump(full_model, fh)

    preds_by_split: dict[str, list[Any]] = {}
    pred_paths: dict[str, str] = {}
    common_attrs = {
        "run_id": run_id,
        "cfg_sha256": cfg_sha,
        "region": region,
        "stage": stage,
        "group": lead0_group,
        "depth": depth,
        "model": "lgbm",
        "seed": seed,
        "scope": scope,
        "lead0": True,
    }

    val_phys_mae = float("nan")
    for sp in eval_splits:
        ds_sp = PixelSequenceDataset(region, stage, lead0_group, sp, **ds_kwargs)
        sp_cache = FastPixelTensorCache(ds_sp)
        sp_preds = [p[:, None] for p in _predict_refs(full_model, sp_cache, sp_cache.refs)]
        preds_by_split[sp] = sp_preds
        p_out = save_predictions_zarr(
            run_path / f"preds_{sp}.zarr", sp_cache, sp_preds, attrs={**common_attrs, "split": sp}
        )
        pred_paths[sp] = str(p_out)
        if sp == "val":
            std_pix = sp_cache.target_std_pix
            errs = []
            for i, ref in enumerate(sp_cache.refs):
                _, _, _, yy = sp_cache.get_date_batch(int(ref))
                ok = np.isfinite(yy[:, 0]) & np.isfinite(sp_preds[i][:, 0]) & np.isfinite(std_pix)
                errs.append(np.abs(sp_preds[i][ok, 0] - yy[ok, 0]) * std_pix[ok])
            val_phys_mae = float(np.mean(np.concatenate(errs))) if errs else float("nan")

    summary = {
        **common_attrs,
        "run_dir": str(run_path),
        "val_phys_mae": val_phys_mae,
        "wall_sec": round(time.perf_counter() - t0_wall, 2),
        "preds": pred_paths,
    }
    (run_path / "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {
        "oof_train_z": oof_train,
        "train_refs": tr_cache.refs,
        "preds_by_split": preds_by_split,
        "run_summary": summary,
    }


def run_statistical_baselines(
    region: str,
    stage: str,
    depth: str,
    *,
    lead0_bundle: dict[str, Any],
    scope: str = "B",
    seed: int = SEED_DEFAULT,
    eval_splits: tuple[str, ...] = ("val",),
    hist_len: int = 14,
    max_age_days: int = 7,
    base_runs_dir: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Generate B0 (climatology), B1 (persist anom & phys), B2 (lin decay & AR1) predictions."""
    import numpy as np

    horizon = 7 if stage == "s1" else 10
    exp = "e1" if stage == "s1" else "e3"
    ds_train = PixelSequenceDataset(
        region,
        stage,
        "b0_clim",
        "train",
        depth=depth,
        hist_len=hist_len,
        max_age_days=max_age_days,
        scope=scope,
    )
    tr_cache = FastPixelTensorCache(ds_train)

    # Fit per-lead linear decay on temporal OOF y0_hat(t0) -> y_true(t0 + tau)
    oof_y0 = lead0_bundle["oof_train_z"]  # (N_train_ref, N_pix)
    y_fut_by_lead = {
        lead: np.stack([tr_cache.y_daily[int(r) + lead] for r in tr_cache.refs], axis=0)
        for lead in range(1, horizon + 1)
    }
    lin_coeffs = fit_per_lead_linear_decay(oof_y0, y_fut_by_lead)

    # Fit strict 1-day lag AR(1) phi on training ERA5 anomalies across active pixels
    era_train_z = tr_cache.y_daily[:TRAIN]  # (T_train, N_pix)
    ar1_phi = fit_ar1_phi(era_train_z)

    results: dict[str, dict[str, Any]] = {}
    groups_meta = [
        ("b0_clim", {"kind": "climatology"}),
        (
            "b1_persist_anom",
            {"kind": "persist_anom", "source_lead0": lead0_bundle["run_summary"]["run_id"]},
        ),
        (
            "b1_persist_phys",
            {"kind": "persist_phys", "source_lead0": lead0_bundle["run_summary"]["run_id"]},
        ),
        (
            "b2_lin_decay",
            {
                "kind": "lin_decay",
                "alpha_by_lead": lin_coeffs,
                "source_lead0": lead0_bundle["run_summary"]["run_id"],
            },
        ),
        (
            "b2_ar1",
            {"kind": "ar1", "phi": ar1_phi, "source_lead0": lead0_bundle["run_summary"]["run_id"]},
        ),
    ]

    for grp, meta in groups_meta:
        run_id = build_run_id(region, exp, stage, grp, "era5", depth, "y", "baseline", seed)
        cfg = TrainConfig(
            run_id=run_id,
            seed=seed,
            hist_len=hist_len,
            max_age_days=max_age_days,
            variant=f"baseline_{lead0_bundle['run_summary']['group']}",
        )
        run_path, cfg_sha = prepare_run_dir(
            cfg,
            extra_meta={
                "region": region,
                "stage": stage,
                "group": grp,
                "depth": depth,
                "scope": scope,
                **meta,
            },
            base_runs_dir=base_runs_dir,
        )
        pred_paths: dict[str, str] = {}
        val_phys_mae = float("nan")
        val_by_lead: list[float] = []

        for sp in eval_splits:
            ds_sp = PixelSequenceDataset(
                region,
                stage,
                grp,
                sp,
                depth=depth,
                hist_len=hist_len,
                max_age_days=max_age_days,
                scope=scope,
            )
            sp_cache = FastPixelTensorCache(ds_sp)
            y0_sp = lead0_bundle["preds_by_split"][sp]  # list of (N_pix, 1)
            std_pix = sp_cache.target_std_pix
            clim_pix = sp_cache.target_clim_pix  # (365, N_pix)

            preds = []
            abs_sum = np.zeros(horizon, dtype=np.float64)
            cnt = np.zeros(horizon, dtype=np.int64)
            for i, ref in enumerate(sp_cache.refs):
                y0_z = y0_sp[i][:, 0]  # (N_pix,)
                if grp == "b0_clim":
                    pz = np.zeros((sp_cache.n_pixels, horizon), dtype=np.float32)
                elif grp == "b1_persist_anom":
                    pz = np.repeat(y0_z[:, None], horizon, axis=1).astype(np.float32)
                elif grp == "b1_persist_phys":
                    theta0 = y0_z * std_pix + clim_pix[DOY[int(ref)]]
                    target_days = int(ref) + np.arange(1, horizon + 1)
                    clim_fut = clim_pix[DOY[target_days]].T  # (N_pix, H)
                    pz = ((theta0[:, None] - clim_fut) / std_pix[:, None]).astype(np.float32)
                elif grp == "b2_lin_decay":
                    alphas = np.array(
                        [lin_coeffs[ld] for ld in range(1, horizon + 1)], dtype=np.float32
                    )
                    pz = (y0_z[:, None] * alphas[None, :]).astype(np.float32)
                elif grp == "b2_ar1":
                    decays = np.array(
                        [ar1_phi**ld for ld in range(1, horizon + 1)], dtype=np.float32
                    )
                    pz = (y0_z[:, None] * decays[None, :]).astype(np.float32)
                else:
                    raise ValueError(grp)
                preds.append(pz)

                if sp == "val":
                    _, _, _, yy = sp_cache.get_date_batch(int(ref))
                    ok = np.isfinite(yy) & np.isfinite(pz) & np.isfinite(std_pix[:, None])
                    abs_sum += np.where(ok, np.abs(pz - yy) * std_pix[:, None], 0.0).sum(axis=0)
                    cnt += ok.sum(axis=0)

            p_out = save_predictions_zarr(
                run_path / f"preds_{sp}.zarr",
                sp_cache,
                preds,
                attrs={
                    "run_id": run_id,
                    "cfg_sha256": cfg_sha,
                    "region": region,
                    "stage": stage,
                    "group": grp,
                    "depth": depth,
                    "model": "baseline",
                    "seed": seed,
                    "scope": scope,
                    "split": sp,
                },
            )
            pred_paths[sp] = str(p_out)
            if sp == "val":
                per_lead = np.divide(abs_sum, cnt, out=np.full(horizon, np.nan), where=cnt > 0)
                val_phys_mae = float(np.nanmean(per_lead))
                val_by_lead = per_lead.tolist()

        summary = {
            "run_id": run_id,
            "cfg_sha256": cfg_sha,
            "run_dir": str(run_path),
            "region": region,
            "stage": stage,
            "group": grp,
            "depth": depth,
            "model": "baseline",
            "seed": seed,
            "val_phys_mae": val_phys_mae,
            "val_phys_mae_by_lead": val_by_lead,
            "preds": pred_paths,
            **meta,
        }
        (run_path / "run_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        results[grp] = summary
    return results


def run_b3_latest_only(
    region: str,
    sat: str,
    depth: str,
    *,
    stage: str = "s1",
    scope: str = "B",
    seed: int = SEED_DEFAULT,
    eval_splits: tuple[str, ...] = ("val",),
    max_train_samples: int = 250_000,
    max_age_days: int = 7,
    base_runs_dir: Path | None = None,
) -> dict[str, Any]:
    """B3 baseline: latest single-point satellite observation (val, mask, age at t0) + static only."""
    import numpy as np

    from src.models.lgbm import LGBMForecaster

    assert sat in ("cyg", "smap")
    group = f"b3_latest_{sat}"
    run_id = build_run_id(
        region, "e1" if stage == "s1" else "e3", stage, group, "era5", depth, "y", "baseline", seed
    )
    cfg = TrainConfig(
        run_id=run_id,
        seed=seed,
        hist_len=14,
        max_age_days=max_age_days,
        max_samples_per_epoch=max_train_samples,
        variant="latest_point_only",
    )
    run_path, cfg_sha = prepare_run_dir(
        cfg,
        extra_meta={
            "region": region,
            "stage": stage,
            "group": group,
            "depth": depth,
            "scope": scope,
        },
        base_runs_dir=base_runs_dir,
    )

    ds_train = PixelSequenceDataset(
        region, stage, group, "train", depth=depth, max_age_days=max_age_days, scope=scope
    )
    tr_cache = FastPixelTensorCache(ds_train)
    rng = np.random.default_rng(seed)

    # Extract ONLY last timestep t0 pointwise channels (val=0, mask=1, age=2) + 9 static features (no 3x3, no multi-day history)
    offset = ds_train.schema.hist_channels.index(sat + "_val")
    xs, ys = [], []
    for xh, _, st, yy in tr_cache.sample_epoch_batches(
        max_train_samples, batch_size=32768, rng=rng
    ):
        xs.append(np.concatenate([xh[:, -1, offset : offset + 3], st], axis=1))
        ys.append(yy)
    x_tr = np.concatenate(xs, axis=0)
    y_tr_arr = np.concatenate(ys, axis=0)
    leads = tuple(range(1, ds_train.horizon + 1))
    model = LGBMForecaster(leads=leads, seed=seed)
    model.fit(x_tr, {ld: y_tr_arr[:, ld - 1] for ld in leads})
    with (run_path / "model_lgbm.pkl").open("wb") as fh:
        pickle.dump(model, fh)

    pred_paths: dict[str, str] = {}
    val_phys_mae = float("nan")
    val_by_lead: list[float] = []
    for sp in eval_splits:
        ds_sp = PixelSequenceDataset(
            region, stage, group, sp, depth=depth, max_age_days=max_age_days, scope=scope
        )
        sp_cache = FastPixelTensorCache(ds_sp)
        std_pix = sp_cache.target_std_pix
        preds = []
        abs_sum = np.zeros(len(leads), dtype=np.float64)
        cnt = np.zeros(len(leads), dtype=np.int64)
        for ref in sp_cache.refs:
            xh, _, st, yy = sp_cache.get_date_batch(int(ref))
            feat = np.concatenate([xh[:, -1, offset : offset + 3], st], axis=1)
            pd_out = model.predict(feat)
            pz = np.column_stack([pd_out[ld] for ld in leads]).astype(np.float32)
            preds.append(pz)
            if sp == "val":
                ok = np.isfinite(yy) & np.isfinite(pz) & np.isfinite(std_pix[:, None])
                abs_sum += np.where(ok, np.abs(pz - yy) * std_pix[:, None], 0.0).sum(axis=0)
                cnt += ok.sum(axis=0)
        p_out = save_predictions_zarr(
            run_path / f"preds_{sp}.zarr",
            sp_cache,
            preds,
            attrs={
                "run_id": run_id,
                "cfg_sha256": cfg_sha,
                "region": region,
                "stage": stage,
                "group": group,
                "depth": depth,
                "model": "baseline",
                "seed": seed,
                "scope": scope,
                "split": sp,
            },
        )
        pred_paths[sp] = str(p_out)
        if sp == "val":
            per_lead = np.divide(abs_sum, cnt, out=np.full(len(leads), np.nan), where=cnt > 0)
            val_phys_mae = float(np.nanmean(per_lead))
            val_by_lead = per_lead.tolist()

    summary = {
        "run_id": run_id,
        "cfg_sha256": cfg_sha,
        "run_dir": str(run_path),
        "region": region,
        "stage": stage,
        "group": group,
        "depth": depth,
        "model": "baseline",
        "seed": seed,
        "val_phys_mae": val_phys_mae,
        "val_phys_mae_by_lead": val_by_lead,
        "preds": pred_paths,
    }
    (run_path / "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
