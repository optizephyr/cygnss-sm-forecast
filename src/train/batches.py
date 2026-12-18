"""Formal runs. Validation only unless --test explicitly unlocks test inference."""

import argparse
import json
from dataclasses import asdict
from itertools import product
from pathlib import Path

import yaml
import zarr

from configs.constants import (
    BOOTSTRAP_N_FINAL,
    VALID_DEPTHS,
    VALID_MODELS,
    build_run_dir_name,
    build_run_id,
    compute_config_sha256,
)
from configs.paths import EVAL_DIR, RUNS_DIR
from src.data.dataset import PixelSequenceDataset
from src.eval.exp4_operational import (
    MODES,
    TRACKS,
    evaluate_scenario,
    frozen_predict,
    latency_boundaries,
    rain_strata,
    scenarios,
)
from src.eval.reports import grid_rows, site_pairs, write_reports
from src.eval.run_eval import (
    evaluate_exp3_factorial,
    evaluate_exp5a_frozen,
    evaluate_run_grid,
    evaluate_run_ismn,
)
from src.train.trainer import (
    TrainConfig,
    predict_checkpoint,
    train_lgbm_pixel_run,
    train_torch_pixel_run,
)

SPEC = yaml.safe_load(
    (Path(__file__).resolve().parents[2] / "configs/experiments.yaml").read_text()
)
E3 = SPEC["experiments"]["e3"]
PRIMARY = list(E3["primary_2x2_groups"].values())
GROUPS = PRIMARY + E3["supplementary_factorial_groups"] + ["g3_amsr2"]
SINGLE = ["g1_cyg", "g2_smap", "g3_amsr2", "g4_cyg_smap"]


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(obj, default=str, ensure_ascii=False, indent=2))


def complete(path, sha, splits):
    try:
        result = json.loads((path / "run_summary.json").read_text())
        if result["cfg_sha256"] != sha:
            return
        file = "model_lgbm.pkl" if result["model"] == "lgbm" else "model.pt"
        if result["model"] != "baseline" and not (path / file).is_file():
            return
        for split in splits:
            store = zarr.open_group(result["preds"][split], mode="r")
            required = {"pred_z", "pred_phys", "ref_date", "lead"}
            if result["model"].endswith("_q"):
                required.update(["pred_z_q", "pred_phys_q", "quantile"])
            if not required.issubset(store.keys()) or store.attrs.get("cfg_sha256") != sha:
                return
        return result
    except (KeyError, ValueError, OSError):
        return


def supplement_predictions(result, splits, device=None, initial=None):
    """Fill missing outputs with the locked weights, preserving existing validation artifacts."""
    path = Path(result["run_dir"])
    sha = result["cfg_sha256"]
    updated = False
    for split in splits:
        checkpoints = [(split, "model.pt")]
        if result.get("best_isolated_epoch", -1) > 0:
            checkpoints.append((split + "_isolated_selected", "model_isolated.pt"))
        for key, checkpoint in checkpoints:
            if complete(path, sha, (key,)):
                continue
            out = path / f"preds_{key}.zarr"
            predict_checkpoint(
                result,
                split,
                out,
                device,
                checkpoint=checkpoint,
                initial=initial["preds"][split] if initial else None,
            )
            result["preds"][key] = str(out)
            updated = True
    if updated:
        save(path / "run_summary.json", result)
    return result


class Batch:
    def __init__(self, args, region, depth):
        self.args = args
        self.region = region
        self.depth = depth
        self.splits = ("val", "test") if args.test else ("val",)
        self.split = self.splits[-1]
        self.root = EVAL_DIR / "formal" / region / depth / self.split
        self.runs = {}

    def fit(self, stage, group, model, seed, lead0=False, **variants):
        exp = "e5" if group.startswith("cf5b") else {"s1": "e1", "s2": "e3", "s3": "e4"}[stage]
        rid = build_run_id(
            self.region, exp, stage, group, "era5", self.depth, "y0" if lead0 else "y", model, seed
        )
        cfg = TrainConfig(rid, seed=seed, max_epochs=self.args.epochs, **variants)
        sha = compute_config_sha256(dict(asdict(cfg), scope="B", lead0=lead0))
        if sha in self.runs:
            return self.runs[sha]
        path = RUNS_DIR / build_run_dir_name(rid, sha)
        result = complete(path, sha, ())
        if (
            not result
            and (path / "run_summary.json").is_file()
            and self.args.test
            and not self.args.dry_run
        ):
            raise ValueError(f"Cannot restore locked run {path}: check summary and checkpoint")
        if result and not self.args.dry_run:
            result = supplement_predictions(result, self.splits, self.args.device)
        elif result and not complete(path, sha, self.splits):
            print("plan inference", path.name)
        if not result:
            print("plan" if self.args.dry_run else "train", path.name, variants, flush=True)
            if not self.args.dry_run:
                kw = dict(
                    region=self.region,
                    depth=self.depth,
                    group=group,
                    stage=stage,
                    eval_splits=self.splits,
                    lead0=lead0,
                )
                if model == "lgbm":
                    result = train_lgbm_pixel_run(cfg, **kw)
                else:
                    result = train_torch_pixel_run(
                        cfg, model_name=model, device_str=self.args.device, **kw
                    )
                assert result["cfg_sha256"] == sha
        self.runs[sha] = result
        return result

    def report(self, result, initial=None, cf=False, compare=None):
        if self.args.dry_run:
            return []
        path = Path(result["preds"][self.split])
        folder = self.root / path.parent.name
        init = Path(initial["preds"][self.split]) if initial else None
        if cf and not (folder / "exp5a.json").is_file():
            save(
                folder / "exp5a.json",
                evaluate_exp5a_frozen(
                    path.parent, split=self.split, seed=result["seed"], device_str=self.args.device
                ),
            )
        grid = evaluate_run_grid(
            path, lead0_preds_path=init, include_events=self.args.events, compare_path=compare
        )
        rows = list(grid_rows(grid))
        if self.depth != "shal" and result["stage"] != "s3":
            rows.extend(
                grid_rows(
                    evaluate_run_grid(
                        path,
                        eval_ref="smapl4",
                        include_slices=False,
                        lead0_preds_path=init,
                        compare_path=compare,
                    )
                )
            )
        site = evaluate_run_ismn(path, init, include_events=self.args.events)
        write_reports(folder, rows, site["sites"], site["pixel_sites"])
        if self.args.events:
            save(folder / "events.json", dict(grid=grid["events"], ismn=site["events"]))
        return site["pixel_sites"]

    def baselines(self, seed, stage):
        from src.train.baselines import (
            fit_causal_oof_lead0_lgbm,
            run_b3_latest_only,
            run_statistical_baselines,
        )

        if self.args.dry_run:
            print("plan", self.region, self.depth, stage, "baseline", seed)
            return
        index = (
            self.root.parent
            / "val"
            / (f"baseline_{seed}.json" if stage == "s1" else f"baseline_s2_{seed}.json")
        )
        items = json.loads(index.read_text()) if index.exists() else {}
        kwargs = dict(seed=seed, eval_splits=self.splits)
        if not items:
            bundle = fit_causal_oof_lead0_lgbm(
                self.region, stage, "g0_lead0_smap", self.depth, **kwargs
            )
            items = run_statistical_baselines(
                self.region, stage, self.depth, lead0_bundle=bundle, **kwargs
            )
            items["initial"] = bundle["run_summary"]
        else:
            for key in ["initial", *(k for k in items if k != "initial")]:
                old = items[key]
                locked = complete(Path(old["run_dir"]), old["cfg_sha256"], ())
                if not locked:
                    raise ValueError(f"Missing locked baseline {key}")
                if key.startswith("b3_") and not (Path(old["run_dir"]) / "model_lgbm.pkl").exists():
                    # Pre-upgrade B3 never persisted its regressor. Rebuild this baseline alone.
                    if self.args.test and "test" not in old["preds"]:
                        del items[key]
                    continue
                items[key] = supplement_predictions(locked, self.splits, initial=items["initial"])
        for sat in ("cyg", "smap"):
            key = "b3_latest_" + sat
            if key not in items:
                items[key] = run_b3_latest_only(self.region, sat, self.depth, stage=stage, **kwargs)
        save(index, items)
        for k, v in items.items():
            if k != "initial":
                self.report(v, items["initial"])

    def standard(self, upgrade):
        if not upgrade and "baseline" in self.args.models:
            for seed in self.args.seeds:
                for stage in ("s1", "s2"):
                    self.baselines(seed, stage)
        for stage, models in (
            ("s1", ["unet", "ealstm", "ealstm_q"] if upgrade else ["lstm", "lgbm"]),
            ("s2", ["encdec_ealstm", "encdec_ealstm_q"] if upgrade else ["encdec_lstm", "lgbm"]),
        ):
            for model in models:
                if model not in self.args.models:
                    continue
                paths = {}
                initials = {}
                pairs = []
                for seed in self.args.seeds:
                    for group in SINGLE if stage == "s1" else GROUPS:
                        source = dict(zip(PRIMARY, ("smap", "dual", "smap", "dual"))).get(
                            group,
                            {"g1_cyg": "cyg", "g3_amsr2": "amsr2", "e3s2_histmet_cyg": "cyg"}.get(
                                group
                            ),
                        )
                        initial = self.fit(
                            stage, "g0_lead0_" + source if source else "g_nosat", "lgbm", seed, True
                        )
                        compare = None
                        if group == "g2_smap":
                            dual = self.fit(stage, "g4_cyg_smap", model, seed)
                            if dual and not self.args.dry_run:
                                compare = Path(dual["preds"][self.split])
                        result = self.fit(stage, group, model, seed)
                        self.report(
                            result,
                            initial,
                            model in ("lstm", "encdec_lstm") and group in ("g1_cyg", "g4_cyg_smap"),
                            compare=compare,
                        )
                        if not self.args.dry_run:
                            paths.setdefault(group, []).append(Path(result["preds"][self.split]))
                            initials.setdefault(group, []).append(
                                Path(initial["preds"][self.split])
                            )
                if paths:
                    sites = {
                        g: evaluate_run_ismn(paths[g], initials[g])["pixel_sites"]
                        for g in PRIMARY
                        if g in paths
                    }
                    for a, b in [(PRIMARY[2], PRIMARY[3])] + (
                        [(PRIMARY[0], PRIMARY[1])] if stage == "s2" else []
                    ):
                        pairs.extend(site_pairs(sites[a], sites[b]))
                folder = self.root / stage / model
                if paths and stage == "s2":
                    analysis = evaluate_exp3_factorial(paths, self.args.resamples)
                    save(folder / "factorial.json", analysis)
                    pairs.extend(analysis["pairs"])
                if paths:
                    write_reports(folder, pairs=pairs)

    def sparse(self):
        for stage, model in (("s1", "lstm"), ("s1", "lgbm"), ("s2", "encdec_lstm"), ("s2", "lgbm")):
            if model in self.args.models:
                for step in (2, 3):
                    for phase, latest, seed in product(range(step), (False, True), self.args.seeds):
                        group = "cf5b_cyg_latest_match" if latest else f"cf5b_cyg_{step}d"
                        options = dict(
                            sub_step_days=step, sub_phase=phase, latest_matched_sparse=latest
                        )
                        self.report(
                            self.fit(stage, group, model, seed, **options),
                            self.fit(stage, group, "lgbm", seed, True, **options),
                        )

    def operational(self, model):
        strata = {}
        args = self.args
        family_size = 8 * (10 if args.e4_family == "all-leads" else 1)
        for scenario in scenarios(args.e4_ages, args.e4_modes, args.e4_tracks, args.e4_smap_lats):
            folder = (
                self.root
                / "e4"
                / model
                / ("seeds_" + "_".join(map(str, args.seeds)))
                / args.e4_family
                / scenario.mode
                / f"age{scenario.age}"
                / scenario.track
                / f"smap{scenario.smap}"
            )
            if scenario.cyg == 0:
                points = []

            seed_paths = []
            for seed in args.seeds:

                def train(group, lead0=False):
                    cyg, smap = scenario.latency(group, True)
                    return self.fit(
                        "s3",
                        group,
                        "lgbm" if lead0 else model,
                        seed,
                        lead0,
                        latency_cyg=cyg,
                        latency_smap=smap,
                        max_age_days=scenario.age,
                        hist_met_mode=scenario.mode,
                        variant=TRACKS[0],
                    )

                if scenario.track == TRACKS[0] and scenario.smap == 0:
                    for group in ["rt0_nosat", "rt2_cyg"] if scenario.cyg == 0 else ["rt2_cyg"]:
                        self.report(train(group), train(group, True))
                paths = []
                for group in ("rt1_smap", "rt3_cyg_smap"):
                    forecast, init = train(group), train(group, True)
                    if self.args.dry_run:
                        continue

                    def predict(run, swap=False):
                        if not swap and scenario.track == TRACKS[0]:
                            return Path(run["preds"][self.split])
                        return frozen_predict(run, scenario, self.split, swap, self.args.device)

                    original = predict(forecast)
                    paths.extend([original, predict(forecast, True)])
                    if group == "rt3_cyg_smap" or scenario.cyg == 0:
                        state = predict(init)
                        grid = evaluate_run_grid(
                            original,
                            lead0_preds_path=state,
                            include_slices=False,
                            include_events=self.args.events,
                        )
                        site = evaluate_run_ismn(original, state, include_events=self.args.events)
                        if self.args.events:
                            save(
                                folder / str(seed) / group / str(scenario.cyg) / "events.json",
                                dict(grid=grid["events"], ismn=site["events"]),
                            )
                        write_reports(
                            folder / str(seed) / group / str(scenario.cyg),
                            grid_rows(grid),
                            site["sites"],
                            site["pixel_sites"],
                        )
                seed_paths.append(paths)
            paths = list(zip(*seed_paths))
            if self.args.dry_run:
                continue
            if scenario.mode not in strata:
                ds = PixelSequenceDataset(
                    self.region, "s3", "rt1_smap", self.split, hist_met_mode=scenario.mode
                )
                ds.cache_nwp()
                strata[scenario.mode] = rain_strata(ds)
                del ds
            rows = evaluate_scenario(
                paths,
                strata[scenario.mode],
                folder / f"cyg{scenario.cyg}",
                self.args.resamples,
                family_size=family_size,
            )
            points.extend(dict(row, cyg=scenario.cyg) for row in rows)
            if scenario.cyg == 7:
                save(
                    folder / "curve.json",
                    dict(
                        points=points,
                        boundaries=list(latency_boundaries(points)),
                        seeds=args.seeds,
                        family=dict(
                            size=family_size,
                            alpha=0.05,
                            method="Bonferroni",
                            coverage=args.e4_family,
                            cyg=list(range(8)),
                            leads=list(range(1, 11)),
                            depth=self.depth,
                            smap=scenario.smap,
                            mode=scenario.mode,
                            track=scenario.track,
                            age=scenario.age,
                            model=model,
                            region=self.region,
                        ),
                    ),
                )


def main(number):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--test", action="store_true", help="Explicitly unlock test predictions and scoring"
    )
    parser.add_argument("--events", action="store_true")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--device")
    parser.add_argument("--resamples", type=int, default=BOOTSTRAP_N_FINAL)
    parser.add_argument("--depths", nargs="+", choices=VALID_DEPTHS, default=VALID_DEPTHS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SPEC["project"]["multi_seeds"])
    parser.add_argument("--models", nargs="+", choices=VALID_MODELS, default=VALID_MODELS)
    parser.add_argument(
        "--parts",
        nargs="+",
        choices=["standard", "upgrade", "sparse", "operational"],
        default=["standard", "upgrade", "sparse", "operational"],
    )
    parser.add_argument("--e4-ages", nargs="+", type=int, choices=(7, 14), default=(7, 14))
    parser.add_argument("--e4-modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--e4-smap-lats", nargs="+", type=int, choices=range(3), default=range(3))
    parser.add_argument("--e4-tracks", nargs="+", choices=TRACKS, default=TRACKS)
    parser.add_argument("--e4-family", choices=("per-lead", "all-leads"), default="per-lead")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique")
    for region, depth in product(["r1_us"] if number != 3 else ["r2_au", "r3_cn"], args.depths):
        batch = Batch(args, region, depth)
        if number != 2 and "standard" in args.parts:
            batch.standard(False)
        if number != 1:
            if "upgrade" in args.parts:
                batch.standard(True)
            if "sparse" in args.parts:
                batch.sparse()
            if "operational" in args.parts:
                for model in SPEC["experiments"]["e4"]["models"]:
                    if model in args.models:
                        batch.operational(model)
        print(region, depth, len(batch.runs), "unique model configurations")
