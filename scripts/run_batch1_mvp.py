"""Batch 1 (R1 train/val MVP closed-loop) runner.

Strictly keeps the TEST split locked (`eval_splits=("val",)`).
Executes (or resumes from completed SHA-256-matched runs when `--resume` is set):
  1. Stage 1 causal Lead-0 estimators + B0-B3 baselines
  2. Stage 1 DirectLSTM (g1_cyg, g2_smap, g3_amsr2, g4_cyg_smap) & LGBM (g2_smap, g4_cyg_smap)
  3. Stage 2 EncDecLSTM primary 2x2 (e3a_smap_nofut, e3b_dual_nofut, g2_smap, g4_cyg_smap)
     with exact 417,409-param assertion, closed-slot zero/invariance verification, and
     full-val vs isolated-val model-selection comparison
  4. Exp 2 slices, Exp 3 2x2 paired Block Bootstrap, Exp 5A frozen temporal sensitivity,
     SMAP L4 cross-product consistency check, and ISMN dual-track validation (all on VAL)

Usage:
    .venv/bin/python -m scripts.run_batch1_mvp --depths surf root --resume
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from configs.constants import (
    SEED_DEFAULT,
    build_run_dir_name,
    build_run_id,
    compute_config_sha256,
)
from configs.paths import EVAL_DIR, run_dir
from src.eval.run_eval import (
    evaluate_exp3_2x2,
    evaluate_exp5a_frozen,
    evaluate_run_grid,
    evaluate_run_ismn,
)
from src.train.baselines import (
    fit_causal_oof_lead0_lgbm,
    run_b3_latest_only,
    run_statistical_baselines,
)
from src.train.trainer import TrainConfig, train_lgbm_pixel_run, train_torch_pixel_run


def _find_completed_run(cfg: TrainConfig, extra_meta: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Return existing `run_summary.json` if the exact SHA-256 run dir & `preds_val.zarr` exist."""
    payload = asdict(cfg)
    if extra_meta:
        payload.update(extra_meta)
    payload.pop("cfg_sha256", None)
    sha = compute_config_sha256(payload)
    rdir = run_dir(build_run_dir_name(cfg.run_id, sha))
    sfile = rdir / "run_summary.json"
    if sfile.is_file() and (rdir / "preds_val.zarr").is_dir():
        return json.loads(sfile.read_text(encoding="utf-8"))
    return None


def _find_completed_by_run_id(run_id: str) -> dict[str, Any] | None:
    """Lookup completed run summary by run_id prefix when resuming baseline runs."""
    parent = run_dir(run_id).parent
    matches = sorted(parent.glob(f"{run_id}__cfg*"))
    for rdir in matches:
        sfile = rdir / "run_summary.json"
        if sfile.is_file() and (rdir / "preds_val.zarr").is_dir():
            return json.loads(sfile.read_text(encoding="utf-8"))
    return None


def run_batch1_for_depth(
    depth: str,
    *,
    region: str = "r1_us",
    seed: int = SEED_DEFAULT,
    max_epochs: int = 30,
    patience: int = 8,
    max_samples_per_epoch: int = 250_000,
    bootstrap_n: int = 500,
    device: str | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"\n================ Batch 1 MVP [{region} / {depth} / seed={seed}] ================", flush=True)
    report: dict[str, Any] = {"region": region, "depth": depth, "seed": seed, "split": "val"}

    # 1. Stage 1 Lead-0 & Baselines
    print("[1/5] Running Stage 1 causal Lead-0 & B0-B3 baselines...", flush=True)
    baseline_specs = [
        ("g0_lead0_smap", "y0", "lgbm"),
        ("g0_lead0_dual", "y0", "lgbm"),
        ("b0_clim", "y", "baseline"),
        ("b1_persist_anom", "y", "baseline"),
        ("b1_persist_phys", "y", "baseline"),
        ("b2_lin_decay", "y", "baseline"),
        ("b2_ar1", "y", "baseline"),
        ("b3_latest_cyg", "y", "baseline"),
        ("b3_latest_smap", "y", "baseline"),
    ]
    cached_baselines = (
        {
            grp: _find_completed_by_run_id(build_run_id(region, "e1", "s1", grp, "era5", depth, obj, mdl, seed))
            for grp, obj, mdl in baseline_specs
        }
        if resume
        else {}
    )
    if resume and all(v is not None for v in cached_baselines.values()):
        report["baselines"] = {k: v for k, v in cached_baselines.items() if v is not None}
        print("  (resumed all 9 completed baseline runs)", flush=True)
    else:
        l0_smap = fit_causal_oof_lead0_lgbm(
            region, "s1", "g0_lead0_smap", depth, seed=seed, eval_splits=("val",)
        )
        l0_dual = fit_causal_oof_lead0_lgbm(
            region, "s1", "g0_lead0_dual", depth, seed=seed, eval_splits=("val",)
        )
        b_stat = run_statistical_baselines(
            region, "s1", depth, lead0_bundle=l0_smap, seed=seed, eval_splits=("val",)
        )
        b3_cyg = run_b3_latest_only(region, "cyg", depth, seed=seed, eval_splits=("val",))
        b3_smap = run_b3_latest_only(region, "smap", depth, seed=seed, eval_splits=("val",))
        report["baselines"] = {
            "g0_lead0_smap": l0_smap["run_summary"],
            "g0_lead0_dual": l0_dual["run_summary"],
            **b_stat,
            "b3_latest_cyg": b3_cyg,
            "b3_latest_smap": b3_smap,
        }
    for k, v in report["baselines"].items():
        print(f"  {k:18s}: val_phys_mae={v['val_phys_mae']:.5f}", flush=True)

    # 2. Stage 1 DirectLSTM (4 products) + LGBM (g2_smap, g4_cyg_smap)
    print("[2/5] Training Stage 1 DirectLSTM & LightGBM...", flush=True)
    report["stage1_lstm"] = {}
    for grp in ("g1_cyg", "g2_smap", "g3_amsr2", "g4_cyg_smap"):
        rid = build_run_id(region, "e1", "s1", grp, "era5", depth, "y", "lstm", seed)
        cfg = TrainConfig(
            run_id=rid,
            max_epochs=max_epochs,
            patience=patience,
            max_samples_per_epoch=max_samples_per_epoch,
            seed=seed,
            variant="batch1_mvp",
        )
        cached = _find_completed_run(cfg) if resume else None
        res = cached or train_torch_pixel_run(
            cfg,
            region=region,
            stage="s1",
            group=grp,
            depth=depth,
            model_name="lstm",
            eval_splits=("val",),
            device_str=device,
        )
        report["stage1_lstm"][grp] = res
        tag = " [resumed]" if cached else ""
        print(
            f"  s1/lstm/{grp:12s}: params={res['param_count']:,} ep={res['best_epoch']} "
            f"(iso_ep={res['best_isolated_epoch']}) val_mae={res['best_val_phys_mae']:.5f}{tag}",
            flush=True,
        )

    report["stage1_lgbm"] = {}
    for grp in ("g2_smap", "g4_cyg_smap"):
        rid = build_run_id(region, "e1", "s1", grp, "era5", depth, "y", "lgbm", seed)
        cfg = TrainConfig(
            run_id=rid,
            max_samples_per_epoch=max_samples_per_epoch,
            seed=seed,
            variant="batch1_mvp",
        )
        cached = _find_completed_run(cfg) if resume else None
        res = cached or train_lgbm_pixel_run(
            cfg,
            region=region,
            stage="s1",
            group=grp,
            depth=depth,
            eval_splits=("val",),
        )
        report["stage1_lgbm"][grp] = res
        tag = " [resumed]" if cached else ""
        print(f"  s1/lgbm/{grp:12s}: val_mae={res['best_val_phys_mae']:.5f}{tag}", flush=True)

    # 3. Stage 2 EncDecLSTM primary 2x2 (fixed 14/7/9 -> 417,409 params)
    print("[3/5] Training Stage 2 EncDecLSTM primary 2x2 (A/B/C/D)...", flush=True)
    report["stage2_encdec_lstm"] = {}
    for grp in ("e3a_smap_nofut", "e3b_dual_nofut", "g2_smap", "g4_cyg_smap"):
        rid = build_run_id(region, "e3", "s2", grp, "era5", depth, "y", "encdec_lstm", seed)
        cfg = TrainConfig(
            run_id=rid,
            max_epochs=max_epochs,
            patience=patience,
            max_samples_per_epoch=max_samples_per_epoch,
            seed=seed,
            variant="batch1_mvp",
        )
        cached = _find_completed_run(cfg) if resume else None
        res = cached or train_torch_pixel_run(
            cfg,
            region=region,
            stage="s2",
            group=grp,
            depth=depth,
            model_name="encdec_lstm",
            eval_splits=("val",),
            device_str=device,
        )
        report["stage2_encdec_lstm"][grp] = res
        inv = res["invariance_post"]["closed_fut_invariance_max_diff"]
        tag = " [resumed]" if cached else ""
        print(
            f"  s2/encdec/{grp:14s}: params={res['param_count']:,} ep={res['best_epoch']} "
            f"(iso_ep={res['best_isolated_epoch']}) val_mae={res['best_val_phys_mae']:.5f} "
            f"fut_inv={inv}{tag}",
            flush=True,
        )

    # 4. Exp 2 slices, Exp 3 2x2 paired diffs (+ isolated-val comparison), SMAP L4 & ISMN eval
    print("[4/5] Evaluating Exp 2 slices, Exp 3 2x2 Bootstrap, SMAP L4 & ISMN (VAL)...", flush=True)
    s2 = report["stage2_encdec_lstm"]
    exp3_full = evaluate_exp3_2x2(
        Path(s2["e3a_smap_nofut"]["preds"]["val"]),
        Path(s2["e3b_dual_nofut"]["preds"]["val"]),
        Path(s2["g2_smap"]["preds"]["val"]),
        Path(s2["g4_cyg_smap"]["preds"]["val"]),
        n_resamples=bootstrap_n,
        seed=seed,
    )
    exp3_iso = evaluate_exp3_2x2(
        Path(s2["e3a_smap_nofut"]["preds"]["val_isolated_selected"]),
        Path(s2["e3b_dual_nofut"]["preds"]["val_isolated_selected"]),
        Path(s2["g2_smap"]["preds"]["val_isolated_selected"]),
        Path(s2["g4_cyg_smap"]["preds"]["val_isolated_selected"]),
        n_resamples=bootstrap_n,
        seed=seed,
    )
    report["exp3_2x2_full_val_selected"] = exp3_full
    report["exp3_2x2_isolated_val_selected"] = exp3_iso

    l0_smap_p = Path(report["baselines"]["g0_lead0_smap"]["preds"]["val"])
    l0_dual_p = Path(report["baselines"]["g0_lead0_dual"]["preds"]["val"])
    report["exp2_and_grid_eval"] = {
        "s1_g2_smap": evaluate_run_grid(
            Path(report["stage1_lstm"]["g2_smap"]["preds"]["val"]), lead0_preds_path=l0_smap_p
        ),
        "s1_g4_cyg_smap": evaluate_run_grid(
            Path(report["stage1_lstm"]["g4_cyg_smap"]["preds"]["val"]), lead0_preds_path=l0_dual_p
        ),
        "s2_g2_smap": evaluate_run_grid(Path(s2["g2_smap"]["preds"]["val"])),
        "s2_g4_cyg_smap": evaluate_run_grid(Path(s2["g4_cyg_smap"]["preds"]["val"])),
    }

    if depth in ("surf", "root"):
        report["smapl4_consistency_val"] = {
            "s2_g2_smap": evaluate_run_grid(
                Path(s2["g2_smap"]["preds"]["val"]), eval_ref="smapl4", include_slices=False
            ),
            "s2_g4_cyg_smap": evaluate_run_grid(
                Path(s2["g4_cyg_smap"]["preds"]["val"]), eval_ref="smapl4", include_slices=False
            ),
        }

    report["ismn_val"] = {
        "s2_g2_smap": evaluate_run_ismn(Path(s2["g2_smap"]["preds"]["val"])),
        "s2_g4_cyg_smap": evaluate_run_ismn(Path(s2["g4_cyg_smap"]["preds"]["val"])),
    }

    # 5. Exp 5A frozen temporal sensitivity (g1_cyg in s1 + g4_cyg_smap in s2)
    print("[5/5] Evaluating Exp 5A frozen temporal sensitivity (VAL)...", flush=True)
    report["exp5a_frozen_val"] = {
        "s1_g1_cyg": evaluate_exp5a_frozen(
            Path(report["stage1_lstm"]["g1_cyg"]["run_dir"]),
            split="val",
            shuffle_repeats=5,
            seed=seed,
            device_str=device,
        ),
        "s2_g4_cyg_smap": evaluate_exp5a_frozen(
            Path(s2["g4_cyg_smap"]["run_dir"]),
            split="val",
            shuffle_repeats=5,
            seed=seed,
            device_str=device,
        ),
    }

    report["total_wall_sec"] = round(time.perf_counter() - t0, 2)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Run Batch-1 R1 train/val MVP closed loop.")
    p.add_argument("--region", default="r1_us")
    p.add_argument("--depths", nargs="+", default=["surf", "root"], choices=["surf", "shal", "root"])
    p.add_argument("--seed", type=int, default=SEED_DEFAULT)
    p.add_argument("--max-epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--max-samples-per-epoch", type=int, default=250_000)
    p.add_argument("--bootstrap-n", type=int, default=500)
    p.add_argument("--device", default=None)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    out: dict[str, Any] = {}
    for depth in args.depths:
        out[depth] = run_batch1_for_depth(
            depth,
            region=args.region,
            seed=args.seed,
            max_epochs=args.max_epochs,
            patience=args.patience,
            max_samples_per_epoch=args.max_samples_per_epoch,
            bootstrap_n=args.bootstrap_n,
            device=args.device,
            resume=args.resume,
        )
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EVAL_DIR / f"batch1_{args.region}_mvp_summary.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Batch-1 MVP summary to {out_path}", flush=True)


if __name__ == "__main__":
    main()
