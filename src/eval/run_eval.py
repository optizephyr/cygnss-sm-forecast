"""End-to-end evaluation for Experiments 1-3, Exp 5A frozen sensitivity, and ISMN dual-track validation.

Strictly enforces v2.3 frozen conventions:
  - Positive error-type gains = `MAE(SMAP) - MAE(Dual)` (`A - B`, `C - D`).
  - Separates original eligible set `E` (failure denominator) from joint set `J` (conditional pairing).
  - Full-calendar Moving Block Bootstrap (`moving_block_bootstrap_calendar`) with spatial-median
    paired pixel MAE differences and fixed-sequence confirmatory lead evaluation.
  - Exp 5A channel-safe perturbation via `FeatureSchema` (asserts non-target columns bit-identical).
  - Zero-calibration ISMN evaluation strictly separated by `root_depth_class` (`full_100cm`/`proxy_50cm`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from configs.constants import (
    BOOTSTRAP_BLOCK_DAYS,
    BOOTSTRAP_BLOCK_DAYS_ROOT,
    BOOTSTRAP_N,
    CONFIRMATORY_ONE_SIDED_ALPHA,
    DRYDOWN_MAX_FUT_RAIN_MM,
    GRID_SLICE_MIN_VALID_DAYS,
    GRID_SLICE_MIN_VALID_PIXELS,
    HEAVY_RAIN_MM,
    PRACTICAL_MAE_DELTA_M3M3,
    QUANTILES,
    SAT_MAX_AGE_DAYS,
    SEED_DEFAULT,
    SEEDS_MULTI,
    UNET_PAD_PX,
)
from configs.paths import INSITU_DIR, stats_region_dir
from src.data.daily import DOY, ISO, open_store
from src.data.dataset import PixelSequenceDataset
from src.eval.bootstrap import (
    evaluate_fixed_sequence_leads,
)
from src.eval.counterfactual import (
    apply_cf1_smap_freq,
    apply_cf2_no_age,
    apply_cf3_shuffle,
)
from src.eval.metrics import (
    four_group_paired_mae_summary,
    kge,
    mae,
    pearson_r,
    rmse,
    summarize_anomaly_tendency_metrics,
    summarize_physical_tendency_metrics,
    ubrmse,
)

EXP3_PRIMARY_GROUPS = ("e3a_smap_nofut", "e3b_dual_nofut", "g2_smap", "g4_cyg_smap")
PredictionPaths = Path | list[Path] | tuple[Path, ...]


def load_preds_zarr(preds_path: PredictionPaths) -> dict[str, Any]:
    import numpy as np
    import zarr

    if isinstance(preds_path, (tuple, list)):
        if not preds_path:
            raise ValueError("Empty seed ensemble")
        first = load_preds_zarr(preds_path[0])
        ids = [first["attrs"]["run_id"]]
        seeds = [first["attrs"].get("seed")]
        for path in preds_path[1:]:
            item = load_preds_zarr(path)
            if item["attrs"].get("checkpoint", "model.pt") != first["attrs"].get(
                "checkpoint", "model.pt"
            ):
                raise ValueError("Mismatched ensemble checkpoints")
            if any(not np.array_equal(first[k], item[k]) for k in ("ref_date", "lead")) or any(
                item["attrs"].get(k) != first["attrs"].get(k)
                for k in (
                    "region",
                    "depth",
                    "stage",
                    "group",
                    "model",
                    "scope",
                    "hist_len",
                    "rad_mode",
                    "exclude_center_3x3",
                    "common_windows",
                    "val_mode",
                    "variant",
                    "sub_step_days",
                    "sub_phase",
                    "latest_matched_sparse",
                    "full_box",
                    "strict_center",
                    "latency_cyg",
                    "latency_smap",
                    "hist_met_mode",
                    "max_age_days",
                    "swap_rain",
                )
            ):
                raise ValueError("Mismatched ensemble members")
            ids.append(item["attrs"]["run_id"])
            seeds.append(item["attrs"].get("seed"))
            for key in ("pred_phys", "pred_z"):
                first[key] += item[key]
        for key in ("pred_phys", "pred_z"):
            first[key] /= len(ids)
        if None not in seeds and len(set(seeds)) != len(seeds):
            raise ValueError("Duplicate ensemble seed")
        first["attrs"]["ensemble_seeds"] = seeds
        first["attrs"]["ensemble_ids"] = ids
        return first
    g = zarr.open_group(str(preds_path), mode="r")
    return {
        "ref_date": np.asarray(g["ref_date"][:]),
        "lead": np.asarray(g["lead"][:], dtype=np.int32),
        "pred_z": np.asarray(g["pred_z"][:], dtype=np.float32),
        "pred_phys": np.asarray(g["pred_phys"][:], dtype=np.float32),
        "attrs": dict(g.attrs),
    }


def load_obs_aligned(
    region: str,
    ref_dates,
    leads,
    depth: str,
    *,
    eval_ref: str = "era5",
) -> tuple[Any, Any]:
    """Load `(N_ref, T_out, H_roi, W_roi)` raw physical & ERA5-standardized observations."""
    import numpy as np
    import zarr

    key = f"{eval_ref}_sm_{depth}"
    target = open_store(region, "target_daily")
    if key not in target:
        raise ValueError(f"Target variable {key!r} not in {region}/target_daily.zarr")

    raw_full = target[key][:, UNET_PAD_PX:-UNET_PAD_PX, UNET_PAD_PX:-UNET_PAD_PX]
    stats = zarr.open_consolidated(str(stats_region_dir(region) / "train.zarr"), mode="r")
    s_grp = stats[key]
    clim = np.asarray(
        s_grp["clim"][:, UNET_PAD_PX:-UNET_PAD_PX, UNET_PAD_PX:-UNET_PAD_PX], dtype=np.float32
    )
    std = np.asarray(
        s_grp["std"][UNET_PAD_PX:-UNET_PAD_PX, UNET_PAD_PX:-UNET_PAD_PX], dtype=np.float32
    )

    iso_to_idx = {str(d): i for i, d in enumerate(ISO)}
    ref_idx = np.array([iso_to_idx[str(d)] for d in ref_dates], dtype=np.int32)
    n_ref, t_out = len(ref_idx), len(leads)
    h_roi, w_roi = std.shape

    obs_phys = np.full((n_ref, t_out, h_roi, w_roi), np.nan, dtype=np.float32)
    obs_z = np.full((n_ref, t_out, h_roi, w_roi), np.nan, dtype=np.float32)
    for ti, ld in enumerate(leads):
        t_days = ref_idx + int(ld)
        p_slab = raw_full[t_days]
        obs_phys[:, ti] = p_slab
        obs_z[:, ti] = (p_slab - clim[DOY[t_days]]) / std[None, :, :]
    return obs_phys, obs_z


def evaluation_mask(attrs, scope=None):
    region = attrs["region"]
    scope = scope or attrs.get("scope", "B")
    static = open_store(region, "static")
    mask_key = "valid_land_mask" if scope == "B" else "regional_land_mask"
    roi_mask = static[mask_key][UNET_PAD_PX:-UNET_PAD_PX, UNET_PAD_PX:-UNET_PAD_PX].astype(bool)

    if attrs.get("full_box"):
        roi_mask = static[mask_key + "_box"][8:-8, 8:-8].astype(bool)
    if attrs.get("strict_center"):
        roi_mask &= static["strict_center_mask"][8:-8, 8:-8].astype(bool)
    return roi_mask


def evaluate_run_grid(
    preds_path: PredictionPaths,
    *,
    eval_ref: str = "era5",
    scope: str | None = None,
    lead0_preds_path: PredictionPaths | None = None,
    include_slices: bool = True,
    include_events: bool = False,
    compare_path: PredictionPaths | None = None,
) -> dict[str, Any]:
    """Evaluate a saved `preds_{split}.zarr` on ERA5 or SMAP L4 across leads and physical slices."""
    import numpy as np
    import zarr

    bundle = load_preds_zarr(preds_path)
    attrs = bundle["attrs"]
    region = attrs["region"]
    depth = attrs["depth"]
    ref_dates = bundle["ref_date"]
    leads = bundle["lead"]
    pred_phys = bundle["pred_phys"]
    pred_z = bundle["pred_z"]

    obs_phys, obs_z = load_obs_aligned(region, ref_dates, leads, depth, eval_ref=eval_ref)

    static = open_store(region, "static")
    scope = scope or attrs.get("scope", "B")
    roi_mask = evaluation_mask(attrs, scope)
    other = None
    if compare_path is not None:
        other = load_preds_zarr(compare_path)
        if any(not np.array_equal(other[key], bundle[key]) for key in ("ref_date", "lead")) or any(
            other["attrs"][k] != attrs[k] for k in ("region", "depth")
        ):
            raise ValueError("Unaligned paired forecasts")
    # Optional causal Lead-0 predictions for physical tendency dy_phys
    y0_phys = None
    obs0_phys = None
    sig_thresh = None
    if lead0_preds_path is not None:
        l0 = load_preds_zarr(lead0_preds_path)
        if (
            not np.array_equal(l0["ref_date"], ref_dates)
            or list(l0["lead"]) != [0]
            or any(l0["attrs"][k] != attrs[k] for k in ("region", "depth"))
        ):
            raise ValueError("Unaligned initial state")
        else:
            y0_phys = l0["pred_phys"][:, 0]  # (N_ref, H_roi, W_roi)
            obs0_phys = load_obs_aligned(region, ref_dates, [0], depth, eval_ref=eval_ref)[0][:, 0]
            stats = zarr.open_consolidated(str(stats_region_dir(region) / "train.zarr"), mode="r")
            sig_thresh = np.asarray(
                stats[f"{eval_ref}_sm_{depth}/sig_thresh_m3m3"][:], dtype=np.float64
            )

    def _summarize_mask(spatial_or_4d_mask, *, sliced=True) -> dict[int, dict[str, float]]:
        min_days = GRID_SLICE_MIN_VALID_DAYS if sliced else 1
        min_pixels = GRID_SLICE_MIN_VALID_PIXELS if sliced else 1
        out: dict[int, dict[str, float]] = {}
        for ti, ld in enumerate(leads):
            m = (
                np.broadcast_to(spatial_or_4d_mask[None, :, :], pred_phys[:, ti].shape)
                if spatial_or_4d_mask.ndim == 2
                else spatial_or_4d_mask[:, ti]
            )
            joint = m & np.isfinite(pred_phys[:, ti]) & np.isfinite(obs_phys[:, ti])
            eligible = m & np.isfinite(obs_phys[:, ti])
            qualified = joint.sum(0) >= min_days
            enough = qualified.sum() >= min_pixels
            m = joint & qualified & enough
            p_p = pred_phys[:, ti][m]
            o_p = obs_phys[:, ti][m]
            p_z = pred_z[:, ti][m]
            o_z = obs_z[:, ti][m]
            row: dict[str, float] = {
                "n_dates": int(joint.any((1, 2)).sum()),
                "n_pixels": int(qualified.sum()),
                "inestimable_reason": None if enough else "insufficient_valid_pixels_or_days",
                "mae_phys": mae(p_p, o_p),
                "rmse_phys": rmse(p_p, o_p),
                "ubrmse_phys": ubrmse(p_p, o_p),
                "acc": pearson_r(p_z, o_z),
                "kge": kge(p_p, o_p),
                "n_valid": int(np.sum(np.isfinite(p_p) & np.isfinite(o_p))),
            }
            if other is not None:
                pair = joint & np.isfinite(other["pred_phys"][:, ti])
                gain = np.abs(pred_phys[:, ti] - obs_phys[:, ti]) - np.abs(
                    other["pred_phys"][:, ti] - obs_phys[:, ti]
                )
                counts = pair.sum(0)
                used = counts >= min_days
                pair_ok = used.sum() >= min_pixels
                means = np.where(pair, gain, 0).sum(0)[used] / counts[used]
                row.update(
                    paired_mae_gain=float(np.median(means)) if pair_ok else np.nan,
                    n_paired_pixels=int(used.sum()),
                    paired_inestimable_reason=None
                    if pair_ok
                    else "insufficient_joint_pixels_or_days",
                    n_joint=int(pair.sum()),
                    n_eligible=int(eligible.sum()),
                )
            if (
                y0_phys is not None
                and obs0_phys is not None
                and sig_thresh is not None
                and int(ld) >= 1
            ):
                dp_pred = (pred_phys[:, ti] - y0_phys)[m]
                dp_obs = (obs_phys[:, ti] - obs0_phys)[m]
                td = summarize_physical_tendency_metrics(
                    dp_pred, dp_obs, sig_thresh_m3m3=float(sig_thresh[int(ld) - 1])
                )
                row["mae_delta_phys"] = td["mae_delta_phys"]
                row["r_delta_phys"] = td["r_delta_phys"]
                row["dir_hit_phys_sig"] = td["dir_hit_phys_sig"]
            out[int(ld)] = row
        return out

    overall = _summarize_mask(roi_mask, sliced=False)
    # Multi-seed ensembles define a point forecast only. A singleton retains its quantiles.
    paths = preds_path if isinstance(preds_path, (list, tuple)) else [preds_path]
    store = zarr.open_group(str(paths[0]), mode="r") if len(paths) == 1 else None
    if store is not None and "pred_phys_q" in store:
        from src.eval.metrics import probability_metrics

        for ti, ld in enumerate(leads):
            q = np.moveaxis(store["pred_phys_q"][:, ti], 1, -1)
            overall[int(ld)].update(
                probability_metrics(q[:, roi_mask], obs_phys[:, ti][:, roi_mask])
            )
    scores = [v["mae_phys"] for v in overall.values() if np.isfinite(v["mae_phys"])]
    mean_mae_phys = float(np.mean(scores)) if scores else np.nan

    slices_out: dict[str, dict[str, Any]] = {}
    if include_slices:
        # 4D physical gradient strata from static.zarr
        for st_name, arr_key, labels in [
            (
                "smm_q",
                f"smm_q_{depth}_bin" if f"smm_q_{depth}_bin" in static else "smm_q_bin",
                ("q1_short", "q2", "q3", "q4_long"),
            ),
            ("vod_q", "vod_q_bin", ("q1_low", "q2", "q3", "q4_high")),
            ("elev_std_bin", "elev_std_bin", ("flat", "hilly", "mountain")),
            ("irrig_crop", "irrig_crop_bin", ("crop_irrig_le20", "crop_irrig_gt20")),
        ]:
            bins = static[arr_key][UNET_PAD_PX:-UNET_PAD_PX, UNET_PAD_PX:-UNET_PAD_PX]
            slices_out[st_name] = {}
            for code, lbl in enumerate(labels):
                sub_m = roi_mask & (bins == code)
                n_px = int(sub_m.sum())
                slices_out[st_name][lbl] = {
                    "n_pixels": n_px,
                    "by_lead": _summarize_mask(sub_m),
                }

        # Exp 2 slices: SMAP revisit age (fixed age_cyg == 0) & post-storm
        iso_to_idx = {str(d): i for i, d in enumerate(ISO)}
        ref_idx = np.array([iso_to_idx[str(d)] for d in ref_dates], dtype=np.int32)
        smap_sm = open_store(region, "smap_daily")["smap_sm"][
            :, UNET_PAD_PX:-UNET_PAD_PX, UNET_PAD_PX:-UNET_PAD_PX
        ]
        cyg_sm = open_store(region, "cyg_daily")["cyg_sm"][
            :, UNET_PAD_PX:-UNET_PAD_PX, UNET_PAD_PX:-UNET_PAD_PX
        ]
        met_tp = open_store(region, "met_era5_daily")["met_tp"][
            :, UNET_PAD_PX:-UNET_PAD_PX, UNET_PAD_PX:-UNET_PAD_PX
        ]

        n_ref, t_out, h_roi, w_roi = pred_phys.shape
        cyg_valid_t0 = np.isfinite(cyg_sm[ref_idx])
        smap_valid_t0 = np.isfinite(smap_sm[ref_idx])
        smap_valid_t1 = np.isfinite(smap_sm[np.maximum(ref_idx - 1, 0)])

        smap_age0_cyg0 = cyg_valid_t0 & smap_valid_t0 & roi_mask[None, :, :]
        smap_age1_cyg0 = cyg_valid_t0 & (~smap_valid_t0) & smap_valid_t1 & roi_mask[None, :, :]
        smap_age2p_cyg0 = cyg_valid_t0 & (~smap_valid_t0) & (~smap_valid_t1) & roi_mask[None, :, :]

        slices_out["smap_age"] = {}
        for lbl, m3d in [
            ("age_0_cyg0", smap_age0_cyg0),
            ("age_1_cyg0", smap_age1_cyg0),
            ("age_ge2_cyg0", smap_age2p_cyg0),
        ]:
            m4d = np.broadcast_to(m3d[:, None, :, :], pred_phys.shape)
            slices_out["smap_age"][lbl] = {
                "n_pixel_days": int(m3d.sum()),
                "by_lead": _summarize_mask(m4d),
            }

        def ages(values):
            return np.where(
                np.isfinite(values[ref_idx]), 0, np.where(np.isfinite(values[ref_idx - 1]), 1, 2)
            )

        sa, ca = ages(smap_sm), ages(cyg_sm)
        cross = slices_out["age_smap_x_age_cyg"] = {}
        for i, a in enumerate(("0", "1", "ge2")):
            for j, b in enumerate(("0", "1", "ge2")):
                mask = (sa == i) & (ca == j) & roi_mask
                cross[f"smap_{a}_cyg_{b}"] = dict(
                    n_pixel_days=int(mask.sum()),
                    by_lead=_summarize_mask(np.broadcast_to(mask[:, None], pred_phys.shape)),
                )
        # Post-storm: max daily rain in [t0-1, t0] > 15 mm/day
        rain_48h = np.fmax(met_tp[ref_idx], met_tp[np.maximum(ref_idx - 1, 0)])
        storm_3d = (rain_48h > HEAVY_RAIN_MM) & roi_mask[None, :, :]
        non_storm_3d = np.isfinite(rain_48h) & (rain_48h <= HEAVY_RAIN_MM) & roi_mask[None, :, :]
        # Drydown diagnostic subset: post-storm + future rain <= 2 mm/day on lead 1 + observed SM drops
        initial = load_obs_aligned(region, ref_dates, [0], depth, eval_ref=eval_ref)
        obs_t0 = initial[0][:, 0]
        if min(leads) > 0:
            from src.data.daily import TRAIN

            key = f"{eval_ref}_sm_{depth}"
            stats = zarr.open_consolidated(str(stats_region_dir(region) / "train.zarr"), mode="r")[
                key
            ]
            raw = open_store(region, "target_daily")[key][:TRAIN, 8:-8, 8:-8][:, roi_mask]
            z = (raw - stats["clim"][:, 8:-8, 8:-8][:, roi_mask][DOY[:TRAIN]]) / stats["std"][
                8:-8, 8:-8
            ][roi_mask]
            delta = slices_out["delta_mag"] = {}
            for track, train, obs, base in zip(
                ("phys", "anom"), (raw, z), (obs_phys, obs_z), initial
            ):
                thresholds = np.array(
                    [np.nanquantile(abs(train[d:] - train[:-d]), 0.8) for d in leads]
                )
                mag = abs(obs - base)
                for label, select in (
                    ("top20_" + track + "_jump", np.greater),
                    ("bot80_" + track + "_calm", np.less_equal),
                ):
                    mask = roi_mask & select(mag, thresholds[None, :, None, None])
                    delta[label] = dict(
                        thresholds=thresholds.tolist(),
                        n_pixel_days=int(mask.sum()),
                        by_lead=_summarize_mask(mask),
                    )
        drydown_3d = np.zeros_like(storm_3d)
        if min(leads) > 0:
            fut_r1 = met_tp[ref_idx + 1]
            drydown_3d = (
                storm_3d
                & np.isfinite(fut_r1)
                & (fut_r1 <= DRYDOWN_MAX_FUT_RAIN_MM)
                & (obs_phys[:, 0] < obs_t0)
            )
        slices_out["post_storm"] = {}
        for lbl, m3d in [
            ("rain48h_max_gt15", storm_3d),
            ("rain48h_drydown_diag", drydown_3d),
            ("non_storm", non_storm_3d),
        ]:
            if lbl == "rain48h_drydown_diag" and min(leads) == 0:
                continue
            m4d = np.broadcast_to(m3d[:, None, :, :], pred_phys.shape)
            slices_out["post_storm"][lbl] = {
                "n_pixel_days": int(m3d.sum()),
                "by_lead": _summarize_mask(m4d),
            }

    events = {}
    if include_events and min(leads) > 0:
        from src.eval.events import grid_events

        events = {f"{r},{c}": data for r, c, data in grid_events(bundle, roi_mask, eval_ref)}
    return {
        "events": events,
        "attrs": attrs,
        "preds_path": str(preds_path),
        "run_id": attrs.get("run_id"),
        "region": region,
        "depth": depth,
        "eval_ref": eval_ref,
        "scope": scope,
        "n_ref_dates": int(len(ref_dates)),
        "n_mask_pixels": int(roi_mask.sum()),
        "mean_mae_phys": mean_mae_phys,
        "overall_by_lead": overall,
        "slices": slices_out,
    }


def evaluate_exp3_2x2(
    preds_a: Path | list[Path],
    preds_b: Path | list[Path],
    preds_c: Path | list[Path],
    preds_d: Path | list[Path],
    *,
    scope: str | None = None,
    n_resamples: int = BOOTSTRAP_N,
    alpha: float = CONFIRMATORY_ONE_SIDED_ALPHA
    * 2.0,  # 0.025 two-sided => 0.0125 one-sided lower bound
    delta: float = PRACTICAL_MAE_DELTA_M3M3,
    seed: int = SEED_DEFAULT,
) -> dict[str, Any]:
    """Confirmatory Exp 3 2x2 paired analysis (A-B, C-D, A-C, B-D, interaction) + Block Bootstrap.

    Per frozen spec:
      - Averages multi-seed predictions FIRST when lists of seed prediction paths are supplied.
      - Separates E (eligible) vs J (4-group joint) via `four_group_paired_mae_summary`.
      - Computes spatial median of pixel-wise paired MAE differences inside each calendar Block Bootstrap.
      - Runs `evaluate_fixed_sequence_leads` from Day 1 upward on A-B and C-D.
    """
    import numpy as np

    ba, bb, bc, bd = (load_preds_zarr(x) for x in (preds_a, preds_b, preds_c, preds_d))
    for b in (bb, bc, bd):
        if set(b["attrs"].get("ensemble_seeds", [])) != set(ba["attrs"].get("ensemble_seeds", [])):
            raise ValueError("Unpaired ensemble seeds")
        if any(not np.array_equal(b[k], ba[k]) for k in ("ref_date", "lead")) or any(
            b["attrs"][k] != ba["attrs"][k] for k in ("depth", "region")
        ):
            raise ValueError("Mismatched paired prediction axes")
    region = ba["attrs"]["region"]
    depth = ba["attrs"]["depth"]
    ref_dates = ba["ref_date"]
    leads = ba["lead"]

    obs_phys, _ = load_obs_aligned(region, ref_dates, leads, depth, eval_ref="era5")
    scope = scope or ba["attrs"].get("scope", "B")
    roi_mask = evaluation_mask(ba["attrs"], scope)
    for member in (bb, bc, bd):
        if not np.array_equal(roi_mask, evaluation_mask(member["attrs"], scope)):
            raise ValueError("Different sensitivity masks in paired comparison")

    block_days = BOOTSTRAP_BLOCK_DAYS_ROOT if depth == "root" else BOOTSTRAP_BLOCK_DAYS
    n_days = len(ref_dates)

    # Restrict to valid ROI mask pixels (N_days, T_out, N_pix)
    pa = ba["pred_phys"][:, :, roi_mask]
    pb = bb["pred_phys"][:, :, roi_mask]
    pc = bc["pred_phys"][:, :, roi_mask]
    pd_ = bd["pred_phys"][:, :, roi_mask]
    yy = obs_phys[:, :, roi_mask]

    by_lead: dict[int, dict[str, Any]] = {}
    boot_ab_by_lead = {}
    boot_cd_by_lead = {}

    for ti, ld in enumerate(leads):
        lead_int = int(ld)
        e_mask = np.isfinite(yy[:, ti])
        summary_4g = four_group_paired_mae_summary(
            pa[:, ti], pb[:, ti], pc[:, ti], pd_[:, ti], yy[:, ti], eligible_mask=e_mask
        )

        # Precompute per-day, per-pixel absolute errors on 4-group joint mask J
        j_mask = (
            e_mask
            & np.isfinite(pa[:, ti])
            & np.isfinite(pb[:, ti])
            & np.isfinite(pc[:, ti])
            & np.isfinite(pd_[:, ti])
        )
        ea = np.where(j_mask, np.abs(pa[:, ti] - yy[:, ti]), np.nan)
        eb = np.where(j_mask, np.abs(pb[:, ti] - yy[:, ti]), np.nan)
        ec = np.where(j_mask, np.abs(pc[:, ti] - yy[:, ti]), np.nan)
        ed = np.where(j_mask, np.abs(pd_[:, ti] - yy[:, ti]), np.nan)

        from dataclasses import asdict

        from src.eval.reports import paired_bootstrap

        by_lead[lead_int] = {"four_group_E_J": summary_4g}
        for label, diff in (
            ("A_minus_B", ea - eb),
            ("C_minus_D", ec - ed),
            ("A_minus_C", ea - ec),
            ("B_minus_D", eb - ed),
            ("interaction", (ec - ed) - (ea - eb)),
        ):
            result = paired_bootstrap(
                diff,
                ref_dates,
                block_days,
                n_resamples,
                alpha,
                seed + lead_int,
                0 if label == "interaction" else delta,
            )
            if label == "A_minus_B":
                boot_ab_by_lead[lead_int] = result
            if label == "C_minus_D":
                boot_cd_by_lead[lead_int] = result
            by_lead[lead_int]["spatial_median_" + label] = dict(
                asdict(result), diff=result.diff_a_minus_b
            )
    from src.eval.reports import bh_fdr

    confirmatory = (
        set(ba["attrs"].get("ensemble_seeds", [])) == set(SEEDS_MULTI)
        and region == "r1_us"
        and depth in ("surf", "root")
        and scope == "B"
        and all(
            attrs.get("group") == group
            and attrs.get("model") == "encdec_lstm"
            and attrs.get("hist_len", 14) == 14
            and attrs.get("val_mode", "full") == "full"
            and attrs.get("checkpoint", "model.pt") == "model.pt"
            and attrs.get("rad_mode", "ssrd") == "ssrd"
            and attrs.get("max_age_days", SAT_MAX_AGE_DAYS) == SAT_MAX_AGE_DAYS
            and not any(
                attrs.get(k)
                for k in ("strict_center", "full_box", "exclude_center_3x3", "common_windows")
            )
            for attrs, group in zip(
                (b["attrs"] for b in (ba, bb, bc, bd)),
                EXP3_PRIMARY_GROUPS,
            )
        )
    )
    for key in next(iter(by_lead.values())):
        if not key.startswith("spatial"):
            continue
        tests = [row[key] for row in by_lead.values()]
        primary = confirmatory and key in ("spatial_median_A_minus_B", "spatial_median_C_minus_D")
        for test, q in zip(tests, bh_fdr([v["p_value"] for v in tests])):
            test["p_fdr"] = np.nan if primary else float(q)
            test["inference"] = "fixed_sequence" if primary else "exploratory_bh"

    return {
        "region": region,
        "depth": depth,
        "scope": scope,
        "n_ref_dates": n_days,
        "n_pixels": int(roi_mask.sum()),
        "block_days": block_days,
        "n_resamples": n_resamples,
        "alpha_two_sided": alpha,
        "fixed_sequence_no_fut_A_minus_B": evaluate_fixed_sequence_leads(boot_ab_by_lead),
        "fixed_sequence_with_fut_C_minus_D": evaluate_fixed_sequence_leads(boot_cd_by_lead),
        "by_lead": by_lead,
    }


def evaluate_exp5a_frozen(
    run_dir: Path,
    *,
    split: str = "val",
    shuffle_repeats: int = 5,
    seed: int = SEED_DEFAULT,
    device_str: str | None = None,
) -> dict[str, Any]:
    """Run Exp 5A frozen temporal sensitivity (cf0_orig, cf1_smap_freq, cf2_no_age, cf3_shuffle)."""
    import numpy as np
    import torch

    from src.train.trainer import FastPixelTensorCache, _forward_pixel_model, build_torch_model

    summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
    region = summary["region"]
    stage = summary["stage"]
    group = summary["group"]
    model_name = summary["model"]

    from src.train.trainer import resolved_dataset_options

    ds = PixelSequenceDataset(
        region, stage, group, split, **resolved_dataset_options(summary, split)
    )
    cache = FastPixelTensorCache(ds)
    schema = ds.schema
    if "cyg" not in schema.active_satellites:
        raise ValueError(f"Exp 5A requires active 'cyg' satellite; got {schema.active_satellites}")

    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_torch_model(model_name, schema, t_out=ds.horizon).to(device)
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location=device, weights_only=True))
    model.eval()

    # Precompute cf1 (CYGNSS intersected with SMAP valid mask) on full calendar
    all_days = np.arange(len(ISO), dtype=np.int32)
    cyg_z_full = ds._z("cyg_sm", open_store(region, "cyg_daily")["cyg_sm"][:], all_days)
    smap_valid_full = np.isfinite(open_store(region, "smap_daily")["smap_sm"][:])
    cf1_enc_full = apply_cf1_smap_freq(
        cyg_z_full, smap_valid_full, ds.land, max_age_days=ds.age, exclude_center_3x3=ds.exclude
    )  # (T, 5, H, W)
    cf1_pix = np.moveaxis(cf1_enc_full[:, :, cache.rows, cache.cols], 1, -1)  # (T, N_pix, 5)
    cyg_offset = schema.hist_channels.index("cyg_val")
    age_idx = schema.hist_channels.index("cyg_age")

    # Compute mean cyg_age across split for cf2_no_age constant
    age_vals = []
    for ref in cache.refs:
        xh, _, _, _ = cache.get_date_batch(int(ref))
        age_vals.append(xh[:, :, age_idx].mean())
    age_mean_const = float(np.mean(age_vals))

    std_pix = cache.target_std_pix
    t_out = ds.horizon

    def _eval_mode(mode: str, rep_seed: int = seed) -> tuple[float, list[float]]:
        abs_sum = np.zeros(t_out, dtype=np.float64)
        cnt = np.zeros(t_out, dtype=np.int64)
        with torch.no_grad():
            for ref in cache.refs:
                xh, xf, xs, yy = cache.get_date_batch(int(ref))
                if mode == "cf1_smap_freq":
                    xh_mod = xh.copy()
                    sl = slice(int(ref) - ds.hist_len + 1, int(ref) + 1)
                    xh_mod[:, :, cyg_offset : cyg_offset + 5] = cf1_pix[sl].transpose(1, 0, 2)
                elif mode == "cf2_no_age":
                    xh_mod = apply_cf2_no_age(xh, age_mean_const, schema=schema, sat="cyg")
                elif mode == "cf3_shuffle":
                    xh_mod = apply_cf3_shuffle(
                        xh, seed=rep_seed + int(ref), schema=schema, sat="cyg"
                    )
                    # Strict channel-hygiene assertion: non-CYGNSS columns bit-for-bit identical
                    non_cyg = [
                        i for i in range(xh.shape[-1]) if not (cyg_offset <= i < cyg_offset + 5)
                    ]
                    if non_cyg:
                        assert np.array_equal(xh_mod[:, :, non_cyg], xh[:, :, non_cyg])
                else:
                    xh_mod = xh

                pred = (
                    _forward_pixel_model(
                        model,
                        model_name,
                        torch.from_numpy(xh_mod).to(device),
                        torch.from_numpy(xf).to(device),
                        torch.from_numpy(xs).to(device),
                    )
                    .cpu()
                    .numpy()
                )
                if model_name.endswith("_q"):
                    pred = pred[:, :, QUANTILES.index(0.5)]
                ok = np.isfinite(yy) & np.isfinite(pred) & np.isfinite(std_pix[:, None])
                abs_sum += np.where(ok, np.abs(pred - yy) * std_pix[:, None], 0.0).sum(axis=0)
                cnt += ok.sum(axis=0)
        per_lead = np.divide(abs_sum, cnt, out=np.full(t_out, np.nan), where=cnt > 0)
        return float(np.nanmean(per_lead)), per_lead.tolist()

    cf0_mean, cf0_leads = _eval_mode("cf0_orig")
    cf1_mean, cf1_leads = _eval_mode("cf1_smap_freq")
    cf2_mean, cf2_leads = _eval_mode("cf2_no_age")

    cf3_means, cf3_leads_all = [], []
    for rep in range(shuffle_repeats):
        m_val, l_vals = _eval_mode("cf3_shuffle", rep_seed=seed + 1000 * rep)
        cf3_means.append(m_val)
        cf3_leads_all.append(l_vals)

    return {
        "run_dir": str(run_dir),
        "run_id": summary["run_id"],
        "split": split,
        "age_mean_const": age_mean_const,
        "cf0_orig": {"mean_mae_phys": cf0_mean, "by_lead": cf0_leads},
        "cf1_smap_freq": {
            "mean_mae_phys": cf1_mean,
            "delta_vs_orig": cf1_mean - cf0_mean,
            "by_lead": cf1_leads,
        },
        "cf2_no_age": {
            "mean_mae_phys": cf2_mean,
            "delta_vs_orig": cf2_mean - cf0_mean,
            "by_lead": cf2_leads,
        },
        "cf3_shuffle": {
            "repeats": shuffle_repeats,
            "mean_mae_phys": float(np.mean(cf3_means)),
            "std_mae_phys": float(np.std(cf3_means)),
            "delta_vs_orig": float(np.mean(cf3_means) - cf0_mean),
            "by_lead_mean": np.mean(cf3_leads_all, axis=0).tolist(),
        },
    }


def evaluate_run_ismn(
    preds_path: Path,
    lead0_preds_path=None,
    compare_path=None,
    include_events=False,
    compare_lead0_preds_path=None,
):
    """Station validation with paired profile changes and independent pixel-site inference."""
    import numpy as np
    import pandas as pd
    import zarr
    from scipy.stats import rankdata

    from src.data.insitu import PIXEL, paired_change
    from src.eval.events import daily_scores, evaluate_pixel_events
    from src.eval.reports import metadata

    b = load_preds_zarr(preds_path)
    attrs = b["attrs"]
    region, depth = attrs["region"], attrs["depth"]
    directory = INSITU_DIR / region
    result = dict(
        region=region,
        depth=depth,
        run_id=attrs["run_id"],
        sites=[],
        pixel_sites=[],
        by_class={},
        events={},
        pairs=[],
    )
    if not (directory / "sites_daily.parquet").exists():
        return dict(result, status="no_insitu_files")
    refs = pd.to_datetime(b["ref_date"])
    leads = b["lead"]
    sites = pd.read_parquet(directory / "sites_daily.parquet")
    sites = sites[sites["eligible_" + depth]]
    if sites.empty:
        return dict(result, status="empty_eligible_sites")
    p, z = "raw_sm_" + depth, "z_sm_" + depth
    low, high = p + "_q20_doy", p + "_q80_doy"
    phys = pd.read_parquet(directory / "pixel_sites_phys_daily.parquet")
    anom = pd.read_parquet(directory / "pixel_sites_anom_daily.parquet")
    px = phys.merge(anom[PIXEL + ["date", z]], on=PIXEL + ["date"], how="left")
    sites = sites.merge(phys[PIXEL + ["date", low, high]], on=PIXEL + ["date"], how="left")
    era = zarr.open_consolidated(str(stats_region_dir(region) / "train.zarr"), mode="r")[
        f"era5_sm_{depth}"
    ]
    q20, q80 = (era[k][:] for k in ("q20_doy", "q80_doy"))
    init = None
    dates = [refs + pd.Timedelta(days=int(ld)) for ld in leads]
    if lead0_preds_path:
        init = load_preds_zarr(lead0_preds_path)
        if (
            not np.array_equal(init["ref_date"], b["ref_date"])
            or list(init["lead"]) != [0]
            or any(init["attrs"][k] != attrs[k] for k in ("region", "depth"))
        ):
            raise ValueError("Unaligned initial state")
        thresh = zarr.open_consolidated(str(stats_region_dir(region) / "train.zarr"), mode="r")[
            f"era5_sm_{depth}/sig_thresh_m3m3"
        ][:]
        changes = {col: [paired_change(sites, refs, d, col) for d in dates] for col in (p, z)}
    pooled = {}
    for level, frame, keys in (
        ("sites", sites, PIXEL + ["network", "station_id"]),
        ("pixel_sites", px, PIXEL),
    ):
        for key, group in frame.groupby(keys):
            r, c, cls = key[:3]
            if not np.isfinite(b["pred_phys"][:, :, r, c]).any() or not group[p].notna().any():
                continue
            data = group.set_index("date")
            ident = f"{r}_{c}_{cls}"
            meta = dict(
                metadata(attrs),
                roi_r=r,
                roi_c=c,
                root_depth_class=cls,
                network="+".join(
                    sorted(
                        {
                            net
                            for names in group.network.dropna().unique()
                            for net in names.split("+")
                        }
                    )
                ),
            )
            meta["run_id"] = ",".join(attrs.get("ensemble_ids", [meta["run_id"]]))
            irow, icol = r + UNET_PAD_PX, c + UNET_PAD_PX
            if level == "sites":
                meta.update(station_id=key[-1])
            else:
                meta.update(pixel_site_id=ident, n_stations_in_pixel=int(group["n_" + p].max()))
                if include_events and min(leads) > 0:
                    axis = pd.date_range(
                        max(pd.Timestamp(ISO[0].item()), refs.min() - pd.Timedelta(days=3)),
                        dates[-1].max(),
                    )
                    doy = DOY[ISO.searchsorted(axis.strftime("%Y-%m-%d").to_numpy())]
                    aligned = data.reindex(axis)
                    result["events"][ident] = evaluate_pixel_events(
                        b["pred_phys"][:, :, r, c],
                        (refs - axis[0]).days.to_numpy() + 1,
                        *(aligned[col].to_numpy() for col in (p, low, high)),
                        pred_q20=q20[doy, irow, icol],
                        pred_q80=q80[doy, irow, icol],
                    )
            for i, (ld, d) in enumerate(zip(leads, dates)):
                target = data.reindex(d)
                pp, op = b["pred_phys"][:, i, r, c], target[p].to_numpy()
                zp, oz = b["pred_z"][:, i, r, c], target[z].to_numpy()
                if level == "pixel_sites":
                    pooled.setdefault((cls, int(ld)), []).append((pp, op, zp, oz))
                daily = daily_scores(
                    pp,
                    op,
                    target[low].to_numpy(),
                    pred_threshold=q20[DOY[ISO.searchsorted(b["ref_date"]) + ld], irow, icol],
                )
                physical = dict(
                    kge=kge(pp, op),
                    n_pos=daily["n_pos"],
                    n_neg=daily["n_neg"],
                    inestimable_reason=daily["inestimable_reason"],
                    roc_auc_dry=daily["roc_auc"],
                    tpr_dry=daily["tpr"],
                    csi_dry=daily["csi"],
                )
                anomaly = dict(acc=pearson_r(zp, oz))
                if init and ld > 0:

                    def observed_change(col):
                        if level == "sites":
                            base = data.reindex(refs)
                            tag = "profile_composition_tag"
                            same = (target[tag].to_numpy() == base[tag].to_numpy()) & base[
                                tag
                            ].notna().to_numpy()
                            return np.where(
                                same, target[col].to_numpy() - base[col].to_numpy(), np.nan
                            )
                        idx = pd.MultiIndex.from_product(
                            [[r], [c], [cls], refs], names=PIXEL + ["date"]
                        )
                        return changes[col][i].reindex(idx).to_numpy()

                    td = summarize_physical_tendency_metrics(
                        pp - init["pred_phys"][:, 0, r, c],
                        observed_change(p),
                        float(thresh[ld - 1]),
                    )
                    ad = summarize_anomaly_tendency_metrics(
                        zp - init["pred_z"][:, 0, r, c], observed_change(z)
                    )
                    anomaly.update(
                        {k: ad[k] for k in ("mae_delta", "rmse_delta", "dir_hit_sig", "r_delta")}
                    )
                    physical.update(
                        mae_phys_delta=td["mae_delta_phys"],
                        r_delta=td["r_delta_phys"],
                        dir_hit_phys_sig=td["dir_hit_phys_sig"],
                    )
                for mode, pred, obs in (("phys", pp, op), ("anom", zp, oz)):
                    valid = np.isfinite(pred) & np.isfinite(obs)
                    result[level].append(
                        dict(
                            meta,
                            site_ref_mode=mode,
                            lead=int(ld),
                            spearman=pearson_r(rankdata(pred[valid]), rankdata(obs[valid])),
                            mae_state=mae(pred, obs),
                            ubrmse=ubrmse(pred, obs),
                            n_valid_days=int(valid.sum()),
                            **(physical if mode == "phys" else anomaly),
                        )
                    )
    table = pd.DataFrame(result["pixel_sites"])
    if table.empty:
        return dict(result, status="empty_eligible_sites")
    for cls, rows in table.groupby("root_depth_class"):
        by_lead = {}
        for lead, g in rows.groupby("lead"):
            h = g[g.site_ref_mode == "phys"]
            pp, op, zp, oz = map(np.concatenate, zip(*pooled[cls, int(lead)]))
            by_lead[int(lead)] = dict(
                mae_phys=mae(pp, op),
                rmse_phys=rmse(pp, op),
                acc=pearson_r(zp, oz),
                kge=kge(pp, op),
                ubrmse=ubrmse(pp, op),
                n_valid_phys=int(h.n_valid_days.sum()),
                n_valid_anom=int(g[g.site_ref_mode == "anom"].n_valid_days.sum()),
                **{
                    k: float(h[k].median())
                    for k in ("mae_phys_delta", "r_delta", "dir_hit_phys_sig")
                    if k in h
                },
            )
        result["by_class"][cls] = dict(n_pixels=int(rows.pixel_site_id.nunique()), by_lead=by_lead)
    if compare_path:
        from src.eval.reports import site_pairs

        if bool(lead0_preds_path) != bool(compare_lead0_preds_path):
            raise ValueError(
                "Provide both --lead0-preds and --compare-lead0-preds for paired changes"
            )
        other = evaluate_run_ismn(compare_path, compare_lead0_preds_path)
        result["pairs"] = site_pairs(result["pixel_sites"], other["pixel_sites"])
    return result


def evaluate_exp3_factorial(paths, n_resamples=BOOTSTRAP_N):
    """Primary and supplementary 2x2 on their own joint samples. AMSR2 stays standalone."""
    import numpy as np

    from src.eval.reports import metadata

    primary = EXP3_PRIMARY_GROUPS
    supplementary = ("e3s1_histmet_only", "e3s2_histmet_cyg", "g_nosat", "g1_cyg")
    ids = {}
    out = {"pairs": [], "mae_by_lead": {}}
    for group in (*primary, *supplementary, "g3_amsr2"):
        files = paths[group] if isinstance(paths[group], list) else [paths[group]]
        bundles = [load_preds_zarr(f) for f in files]
        b = bundles[0]
        if any(
            v["attrs"]["group"] != group or not np.array_equal(b["ref_date"], v["ref_date"])
            for v in bundles
        ):
            raise ValueError("Mismatched factorial inputs")
        if not ids:
            meta = metadata(b["attrs"])
            obs = load_obs_aligned(meta["region"], b["ref_date"], b["lead"], meta["depth"])[0]
            dates = b["ref_date"]
        if not np.array_equal(dates, b["ref_date"]):
            raise ValueError("Unaligned factorial dates")
        if not np.array_equal(evaluation_mask(meta), evaluation_mask(b["attrs"])):
            raise ValueError("Mismatched factorial sensitivity domains")
        pred = np.mean([v["pred_phys"] for v in bundles], axis=0)
        ids[group] = ",".join(v["attrs"]["run_id"] for v in bundles)
        out["mae_by_lead"][group] = np.nanmean(
            abs(pred - obs)[:, :, evaluation_mask(meta)], axis=(0, 2)
        ).tolist()
    for name, groups in (("primary", primary), ("supplementary", supplementary)):
        analysis = evaluate_exp3_2x2(*(paths[g] for g in groups), n_resamples=n_resamples)
        out[name] = analysis
        for lead, row in analysis["by_lead"].items():
            for label, stat in row.items():
                if label == "four_group_E_J":
                    continue
                contrast = label.removeprefix("spatial_median_")
                a, b = (
                    (0, 1)
                    if contrast == "interaction"
                    else tuple("ABCD".index(x) for x in contrast.split("_minus_"))
                )
                out["pairs"].append(
                    dict(
                        meta,
                        **stat,
                        lead=lead,
                        eval_ref="era5",
                        metric="mae_phys",
                        group_a=groups[a],
                        group_b=groups[b],
                        diff_direction=contrast,
                        diff_value=stat["diff"],
                        test_method="calendar_block_bootstrap",
                        **{"run_id_" + k: ids[g] for k, g in zip("abcd", groups)},
                    )
                )
    return out


if __name__ == "__main__":
    import argparse

    from src.eval.reports import grid_rows, write_reports

    parser = argparse.ArgumentParser()
    from configs.constants import BOOTSTRAP_N_FINAL

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preds", type=Path)
    mode.add_argument(
        "--factorial", type=Path, help="JSON mapping nine groups to lists of seed prediction paths"
    )
    parser.add_argument("--resamples", type=int, default=BOOTSTRAP_N_FINAL)
    parser.add_argument("--eval-ref", default="era5", choices=["era5", "smapl4"])
    parser.add_argument("--scope", choices=["A", "B"])
    parser.add_argument("--lead0-preds", type=Path)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--compare-lead0-preds", type=Path)
    parser.add_argument("--ismn", action="store_true")
    parser.add_argument("--events", action="store_true")
    parser.add_argument("--reports", type=Path)
    args = parser.parse_args()
    if args.factorial:
        paths = json.loads(args.factorial.read_text())
        analysis = evaluate_exp3_factorial(
            {g: [Path(p) for p in files] for g, files in paths.items()}, args.resamples
        )
        if args.reports:
            write_reports(args.reports, pairs=analysis["pairs"])
        print(json.dumps(analysis, indent=2, default=str))
        raise SystemExit
    grid = evaluate_run_grid(
        args.preds,
        compare_path=args.compare,
        eval_ref=args.eval_ref,
        scope=args.scope,
        lead0_preds_path=args.lead0_preds,
        include_events=args.events,
    )
    site = (
        evaluate_run_ismn(
            args.preds, args.lead0_preds, args.compare, args.events, args.compare_lead0_preds
        )
        if args.ismn
        else {}
    )
    if args.reports:
        write_reports(
            args.reports,
            grid_rows(grid),
            site.get("sites", []),
            site.get("pixel_sites", []),
            site.get("pairs", []),
        )
        if args.events:
            (args.reports / "events.json").write_text(
                json.dumps(dict(grid=grid["events"], ismn=site.get("events", {})), default=str)
            )
    print(json.dumps(site if args.ismn else grid, indent=2, ensure_ascii=False, default=str))
