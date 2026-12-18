"""Long-form contract tables shared by single runs and paired analyses."""

from pathlib import Path

import numpy as np
import pandas as pd

from configs.constants import (
    METRICS_GRID_COLUMNS,
    METRICS_PIXEL_SITE_COLUMNS,
    METRICS_SITE_COLUMNS,
    PAIRWISE_SIG_COLUMNS,
    parse_run_id,
)

CONTRACTS = dict(
    metrics_grid=METRICS_GRID_COLUMNS,
    metrics_site=METRICS_SITE_COLUMNS,
    metrics_pixel_site=METRICS_PIXEL_SITE_COLUMNS,
    pairwise_sig=PAIRWISE_SIG_COLUMNS,
)


def metadata(attrs):
    rid = attrs["run_id"]
    return {
        **parse_run_id(rid),
        **attrs,
        "latency_pair": f"{attrs.get('latency_cyg', 0)},{attrs.get('latency_smap', 0)}",
        "variant": attrs.get("variant", "default"),
        "hist_met_mode": attrs.get("hist_met_mode", "reanalysis"),
        "val_mode": attrs.get("val_mode", "full"),
        "slice_type": "all",
        "slice_val": "all",
    }


def grid_rows(result):
    meta = metadata(result["attrs"])
    for kind, groups in {
        "all": {"all": {"by_lead": result["overall_by_lead"]}},
        **result["slices"],
    }.items():
        for label, data in groups.items():
            for lead, metrics in data["by_lead"].items():
                for metric, value in metrics.items():
                    if metric.endswith("inestimable_reason"):
                        metric, value = (
                            metric.replace("inestimable_reason", "inestimable"),
                            int(bool(value)),
                        )
                    if metric not in ("n_dates", "n_pixels"):
                        yield dict(
                            meta,
                            eval_ref=result["eval_ref"],
                            lead=lead,
                            slice_type=kind,
                            slice_val=label,
                            exp="e2"
                            if kind in ("smap_age", "age_smap_x_age_cyg", "delta_mag", "post_storm")
                            and meta["exp"] in ("e1", "e3")
                            else meta["exp"],
                            metric=metric,
                            value=value,
                            n_dates=metrics["n_dates"],
                            n_pixels=metrics["n_pixels"],
                        )


def bh_fdr(p_values):
    p = np.asarray(p_values, float)
    out = np.full_like(p, np.nan)
    idx = np.flatnonzero(np.isfinite(p))
    idx = idx[np.argsort(p[idx])]
    out[idx] = np.minimum(
        1, np.minimum.accumulate((p[idx] * len(idx) / np.arange(1, len(idx) + 1))[::-1])[::-1]
    )
    return out


def write_reports(directory, grid=(), sites=(), pixel_sites=(), pairs=()):
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    for (name, cols), rows in zip(CONTRACTS.items(), (grid, sites, pixel_sites, pairs)):
        raw = pd.DataFrame(list(rows))
        table = raw.reindex(columns=cols)
        if name in ("metrics_site", "metrics_pixel_site") and "mae_delta" in raw:
            extra = ["mae_delta", "rmse_delta", "dir_hit_sig"]
            raw[raw.site_ref_mode == "anom"].reindex(columns=[*cols, *extra]).to_parquet(
                directory / (name + "_anom_delta.parquet"), index=False
            )
        if name == "pairwise_sig" and len(table) and table.p_fdr.isna().any():
            fixed = raw.get("inference", pd.Series(index=raw.index, dtype=str)).eq("fixed_sequence")
            for _, g in table.loc[~fixed].groupby(
                [
                    "test_method",
                    "eval_ref",
                    "metric",
                    "group_a",
                    "group_b",
                    "diff_direction",
                    "slice_val",
                ],
                dropna=False,
            ):
                # Rank the entire exploratory family, even when some rows have saved values.
                missing = g.p_fdr.isna()
                if missing.any():
                    table.loc[g.index[missing], "p_fdr"] = bh_fdr(g.p_value)[missing]
        table.to_parquet(directory / (name + ".parquet"), index=False)


def paired_bootstrap(diff, dates, block, n, alpha, seed, delta):
    """Prefix sums over calendar blocks keep outage days in the resampling frame."""
    from src.eval.bootstrap import moving_block_bootstrap_calendar

    dates = np.asarray(dates, dtype="datetime64[D]")
    offsets = (dates - dates.min()).astype(int)
    size = int(offsets.max() + 1)

    def prefix(values):
        arr = np.zeros((size + 1, diff.shape[1]), float)
        arr[offsets + 1] = values
        return np.cumsum(arr, axis=0, out=arr)

    sums = prefix(np.where(np.isfinite(diff), diff, 0))
    counts = prefix(np.isfinite(diff))

    def stat(index):
        starts = index[::block]
        ends = index[block - 1 :: block] + 1
        if len(ends) < len(starts):
            ends = np.append(ends, index[-1] + 1)
        count = (counts[ends] - counts[starts]).sum(0)
        ok = count > 0
        if not ok.any():
            return np.nan
        return float(np.median((sums[ends] - sums[starts]).sum(0)[ok] / count[ok]))

    return moving_block_bootstrap_calendar(size, stat, block, n, alpha, seed, delta)


def site_pairs(left, right):
    from src.eval.bootstrap import paired_wilcoxon_sites

    if not left or not right:
        return []
    keys = ["region", "depth", "root_depth_class", "pixel_site_id", "lead", "site_ref_mode"]
    merged = pd.DataFrame(left).merge(
        pd.DataFrame(right), on=keys, suffixes=("_a", "_b"), validate="one_to_one"
    )
    rows = []
    for (cls, lead, mode), g in merged.groupby(["root_depth_class", "lead", "site_ref_mode"]):
        metrics = (
            (
                "mae_state",
                "ubrmse",
                "mae_phys_delta",
                "r_delta",
                "dir_hit_phys_sig",
                "kge",
                "csi_dry",
            )
            if mode == "phys"
            else (
                "mae_state",
                "acc",
                "mae_delta",
                "rmse_delta",
                "r_delta",
                "dir_hit_sig",
                "spearman",
            )
        )
        for metric in metrics:
            if metric + "_a" not in g or metric + "_b" not in g:
                continue
            error = metric.startswith(("mae", "rmse", "ubrmse"))
            a, b = g[metric + "_a"], g[metric + "_b"]
            diff, p = paired_wilcoxon_sites(a, b) if error else paired_wilcoxon_sites(b, a)
            if np.isfinite(diff):
                rows.append(
                    dict(
                        left[0],
                        lead=lead,
                        eval_ref="ismn_" + mode,
                        slice_type="root_depth_class",
                        slice_val=cls,
                        group_a=left[0]["group"],
                        group_b=right[0]["group"],
                        run_id_a=left[0]["run_id"],
                        run_id_b=right[0]["run_id"],
                        diff_direction="A_minus_B" if error else "B_minus_A",
                        metric=metric,
                        diff_value=diff,
                        p_value=p,
                        significant_two_sided=p < 0.05,
                        test_method="paired_wilcoxon_sites",
                    )
                )
    # Separate exploratory families per profile, track, contrast and metric over leads.
    for _, g in pd.DataFrame(rows).groupby(["eval_ref", "slice_val", "metric"]) if rows else ():
        for i, q in zip(g.index, bh_fdr(g.p_value)):
            rows[i]["p_fdr"] = float(q)
    return rows
