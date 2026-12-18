"""CLI entrypoint for standardized model & baseline training runs.

Examples:
    # Single Stage-2 EncDecLSTM run on R1 (train/val only — test remains locked)
    .venv/bin/python -m src.train.run_train --region r1_us --exp e3 --stage s2 \
        --group g4_cyg_smap --depth surf --model encdec_lstm --seed 42

    # Run Stage-1 baselines (B0-B3 + causal OOF g0_lead0_smap)
    .venv/bin/python -m src.train.run_train --region r1_us --exp e1 --stage s1 \
        --group baselines --depth surf --model baseline --seed 42
"""

from __future__ import annotations

import argparse
import json

from configs.constants import (
    HIST_LEN,
    REGIONS,
    SAT_MAX_AGE_DAYS,
    SEED_DEFAULT,
    TRAIN_BATCH_SIZE,
    TRAIN_EARLY_STOP_PATIENCE,
    TRAIN_LR,
    TRAIN_MAX_SAMPLES_PER_EPOCH,
    VALID_DEPTHS,
    VALID_EXPS,
    VALID_MODELS,
    VALID_STAGES,
    build_run_id,
)
from src.train.baselines import (
    fit_causal_oof_lead0_lgbm,
    run_b3_latest_only,
    run_statistical_baselines,
)
from src.train.trainer import (
    TrainConfig,
    train_lgbm_pixel_run,
    train_torch_pixel_run,
    train_unet_run,
)


def main() -> None:
    p = argparse.ArgumentParser(description="Train a CYGNSS 36 km forecasting model or baseline.")
    p.add_argument("--region", required=True, choices=list(REGIONS))
    p.add_argument("--exp", required=True, choices=list(VALID_EXPS))
    p.add_argument("--stage", required=True, choices=list(VALID_STAGES))
    p.add_argument("--group", required=True)
    p.add_argument("--depth", default="surf", choices=list(VALID_DEPTHS))
    p.add_argument("--model", required=True, choices=list(VALID_MODELS))
    p.add_argument("--seed", type=int, default=SEED_DEFAULT)
    p.add_argument("--scope", default="B", choices=["A", "B"])
    p.add_argument("--hist-len", type=int, default=HIST_LEN)
    p.add_argument("--max-age-days", type=int, default=SAT_MAX_AGE_DAYS)
    p.add_argument("--latency-cyg", type=int, default=0)
    p.add_argument("--latency-smap", type=int, default=0)
    p.add_argument("--hist-met-mode", default="reanalysis")
    p.add_argument("--val-mode", default="full", choices=["full", "isolated"])
    p.add_argument("--rad-mode", default="ssrd", choices=["ssrd", "ssr"])
    p.add_argument("--lead0", action="store_true")
    p.add_argument("--max-epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=TRAIN_EARLY_STOP_PATIENCE)
    p.add_argument("--batch-size", type=int, default=TRAIN_BATCH_SIZE)
    p.add_argument("--max-samples-per-epoch", type=int, default=TRAIN_MAX_SAMPLES_PER_EPOCH)
    p.add_argument("--lr", type=float, default=TRAIN_LR)
    p.add_argument("--eval-splits", nargs="+", default=["val"], choices=["val", "test"])
    p.add_argument("--device", default=None)
    p.add_argument("--variant", default="default")
    p.add_argument("--sub-step-days", type=int, choices=[1, 2, 3], default=1)
    p.add_argument("--sub-phase", type=int, default=0)
    for flag in (
        "latest-matched-sparse",
        "common-windows",
        "full-box",
        "strict-center",
        "exclude-center-3x3",
    ):
        p.add_argument("--" + flag, action="store_true")
    args = p.parse_args()
    if args.stage == "s3" and args.hist_met_mode == "reanalysis":
        args.hist_met_mode = "fixed_old_12z_12_132h"
    if args.group.startswith("cf5b_") and args.sub_step_days == 1:
        args.sub_step_days = 2 if args.group.endswith("2d") else 3

    eval_splits = tuple(args.eval_splits)

    if args.model == "baseline":
        lead0_grp = "g0_lead0_smap" if args.group in ("baselines", "all") else args.group
        l0 = fit_causal_oof_lead0_lgbm(
            args.region,
            args.stage,
            lead0_grp,
            args.depth,
            scope=args.scope,
            seed=args.seed,
            eval_splits=eval_splits,
            hist_len=args.hist_len,
            max_age_days=args.max_age_days,
            rad_mode=args.rad_mode,
        )
        res = {
            lead0_grp: l0["run_summary"],
            **run_statistical_baselines(
                args.region,
                args.stage,
                args.depth,
                lead0_bundle=l0,
                scope=args.scope,
                seed=args.seed,
                eval_splits=eval_splits,
                hist_len=args.hist_len,
                max_age_days=args.max_age_days,
            ),
        }
        if args.stage in ("s1", "s2"):
            for sat in ("cyg", "smap"):
                res["b3_latest_" + sat] = run_b3_latest_only(
                    args.region,
                    sat,
                    args.depth,
                    stage=args.stage,
                    scope=args.scope,
                    seed=args.seed,
                    eval_splits=eval_splits,
                    max_age_days=args.max_age_days,
                )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    obj = "y0" if (args.lead0 or args.group.startswith("g0_lead0")) else "y"
    run_id = build_run_id(
        args.region,
        args.exp,
        args.stage,
        args.group,
        "era5",
        args.depth,
        obj,
        args.model,
        args.seed,
    )
    cfg = TrainConfig(
        run_id=run_id,
        lr=args.lr,
        patience=args.patience,
        batch_size=args.batch_size,
        max_samples_per_epoch=args.max_samples_per_epoch,
        max_epochs=args.max_epochs,
        seed=args.seed,
        hist_len=args.hist_len,
        max_age_days=args.max_age_days,
        latency_cyg=args.latency_cyg,
        latency_smap=args.latency_smap,
        hist_met_mode=args.hist_met_mode,
        val_mode=args.val_mode,
        rad_mode=args.rad_mode,
        variant=args.variant,
        sub_step_days=args.sub_step_days,
        sub_phase=args.sub_phase,
        latest_matched_sparse=args.latest_matched_sparse or args.group.endswith("latest_match"),
        common_windows=args.common_windows,
        full_box=args.full_box,
        strict_center=args.strict_center,
        exclude_center_3x3=args.exclude_center_3x3,
    )

    if args.model == "lgbm":
        summary = train_lgbm_pixel_run(
            cfg,
            region=args.region,
            stage=args.stage,
            group=args.group,
            depth=args.depth,
            scope=args.scope,
            lead0=(obj == "y0"),
            eval_splits=eval_splits,
        )
    else:
        train = train_unet_run if args.model == "unet" else train_torch_pixel_run
        summary = train(
            cfg,
            region=args.region,
            stage=args.stage,
            group=args.group,
            depth=args.depth,
            **({} if args.model == "unet" else {"model_name": args.model}),
            scope=args.scope,
            lead0=(obj == "y0"),
            eval_splits=eval_splits,
            device_str=args.device,
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
