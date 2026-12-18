"""ISMN separate-files/header ZIP & official OzNet XLS to paired daily station/pixel tracks."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from pyproj import Transformer

from configs.constants import (
    GRID_CELL_M,
    GRID_X0_M,
    GRID_Y0_M,
    REGIONS,
    SITE_DAILY_MIN_HOURS,
    SITE_MIN_PAIRED_DAYS,
    SITE_MIN_TRAIN_DAYS_PER_YEAR,
    SITE_MIN_TRAIN_YEARS,
    SITE_TEST_VALID_RATE_MIN,
    TEST_START,
    UNET_PAD_PX,
)
from configs.paths import RAW_SOURCE_DIRS, insitu_region_dir
from src.data.daily import DATES, DOY, ISO, TRAIN, open_store
from src.data.stats_fit import apply_standardize, fit_train_stats

CAL = pd.to_datetime(ISO)
LAYERS = ("surf", "shal", "root")
PIXEL = ["roi_r", "roi_c", "root_depth_class"]
FULL = {5: 0.075, 10: 0.075, 20: 0.2, 50: 0.4, 100: 0.25}
PROXY = {5: 0.1, 10: 0.1, 20: 0.267, 50: 0.533}
OZ = {30: 1 / 3, 60: 1 / 3, 90: 1 / 3}


def catalog(z):
    stations = defaultdict(lambda: defaultdict(list))
    for n in z.namelist():
        if not n.endswith(".stm"):
            continue
        net, station, file = n.split("/")
        if net not in ("SCAN", "USCRN", "OZNET"):
            continue
        for kind in ("sm", "ts"):
            if "_" + kind + "_" in file:
                with z.open(n) as f:
                    header = f.readline().split()
                lat, lon, top, bottom = map(float, [header[3], header[4], header[6], header[7]])
                depth = bottom * 100
                if net != "OZNET":
                    depth = min(FULL, key=lambda d: abs(d - bottom * 100))
                    if abs(depth - bottom * 100) > 2:
                        raise ValueError(n)
                elif kind == "sm" and (round(top * 100), round(depth)) not in {
                    (0, 5),
                    (0, 8),
                    (0, 30),
                    (30, 60),
                    (60, 90),
                }:
                    raise ValueError(n)
                stations[net, station, lat, lon][kind, depth].append(n)
    return stations


def hourly(z, names):
    sensors = []
    for name in names:
        with z.open(name) as f:
            a = pd.read_csv(f, sep=r"\s+", skiprows=1, header=None, usecols=[0, 1, 2, 3])
        time = pd.to_datetime(a[0] + " " + a[1], format="%Y/%m/%d %H:%M")
        values = pd.to_numeric(a[2], errors="coerce").where(a[3] == "G")
        sensors.append(values.groupby(time.dt.floor("h")).mean())
    return pd.concat(sensors, axis=1, sort=True).mean(axis=1)


def daily_probes(z, files, net):
    temp = {d: hourly(z, n) for (k, d), n in files.items() if k == "ts"}
    sm, hours, mapping = {}, {}, []
    for (kind, d), names in files.items():
        if kind != "sm":
            continue
        ts = (
            min(temp, key=lambda v: abs(v - (2.5 if d <= 8 else 15)))
            if temp and net == "OZNET"
            else d
        )
        if ts not in temp:
            continue
        a = hourly(z, names)
        a = a.where(a.between(0, 1) & (temp[ts].reindex(a.index) > 0))
        daily = a.groupby(a.index.normalize()).agg(["count", "mean"]).reindex(CAL)
        hours[d] = daily["count"].fillna(0).astype(int)
        sm[d] = daily["mean"].where(hours[d] >= SITE_DAILY_MIN_HOURS)
        mapping.append(f"{d:g}->{ts:g}")
    return pd.DataFrame(sm, index=CAL), pd.DataFrame(hours, index=CAL), ",".join(mapping)


def probe(path):
    with ZipFile(path) as z:
        stations = catalog(z)
        out = {}
        for (net, site, lat, lon), files in stations.items():
            if net in out:
                continue
            a, _, mapping = daily_probes(z, files, net)
            out[net] = dict(
                station=site,
                lat=lat,
                lon=lon,
                sm_to_ts_cm=mapping,
                valid_days={str(k): int(v) for k, v in a.count().items()},
            )
        return dict(file=str(path), stations=len(stations), examples=out)


TEST = CAL >= pd.Timestamp(TEST_START)
TRAIN_YEAR = CAL[:TRAIN].year - (CAL[:TRAIN].month < 8)
PROFILE_CLASSES = ("full_100cm", "proxy_50cm", "oznet_90cm")


def training_years(ok):
    return sum(
        int(ok[:TRAIN][TRAIN_YEAR == year].sum()) >= SITE_MIN_TRAIN_DAYS_PER_YEAR
        for year in np.unique(TRAIN_YEAR)
    )


def profile(sm, hours, net):
    oz = net == "OZNET"
    surf = 8 if oz and 5 not in sm else 5
    # Choose one composition for the entire series, never switch day by day.
    use_full = not oz and 100 in sm
    downgraded = False
    if use_full and sm.index.equals(CAL) and set(PROXY) <= set(sm):
        deep = sm[100].notna().to_numpy()
        shallow = sm[list(PROXY)].notna().all(axis=1).to_numpy()
        if (
            (
                deep[TEST].mean() < SITE_TEST_VALID_RATE_MIN
                or training_years(deep) < SITE_MIN_TRAIN_YEARS
            )
            and shallow[TEST].mean() >= SITE_TEST_VALID_RATE_MIN
            and training_years(shallow) >= SITE_MIN_TRAIN_YEARS
        ):
            use_full = False
            downgraded = True
    root = OZ if oz else FULL if use_full else PROXY
    cls = "oznet_90cm" if oz else "full_100cm" if use_full else "proxy_50cm"
    if not set(root) <= set(sm):
        cls = "incomplete"
    shal = {30: 1} if oz else {10: 0.33, 20: 0.67}
    out = pd.DataFrame(index=sm.index)
    for layer, weights in zip(LAYERS, ({surf: 1}, shal, root)):
        x = sm.reindex(columns=list(weights))
        count = hours.reindex(columns=list(weights)).min(axis=1, skipna=False)
        out["raw_sm_" + layer] = x.dot(pd.Series(weights))
        out["hours_" + layer] = count.fillna(0).astype(int)
    fallback = (
        (out.raw_sm_shal.isna() & sm[20].notna())
        if not oz and 20 in sm
        else np.zeros(len(sm), bool)
    )
    if np.any(fallback):
        out.loc[fallback, "raw_sm_shal"] = sm.loc[fallback, 20]
        out.loc[fallback, "hours_shal"] = hours.loc[fallback, 20]
    out["profile_composition_tag"] = np.where(fallback, "shal_20only", cls)
    out["root_depth_class"] = cls
    out["downgraded_100cm"] = downgraded
    out["valid_hours"] = (
        out[["hours_" + d for d in LAYERS]]
        .where(out[["raw_sm_" + d for d in LAYERS]].notna().values)
        .min(axis=1)
    )
    out["avail_depths_cm"] = [
        ",".join(f"{d:g}" for d in sm.columns[row]) for row in sm.notna().values
    ]
    out["qc_flag"] = np.where(out.valid_hours.notna(), "G", "missing")
    return out


def paired_change(sites, start, end, column):
    """Require identical station and profile on both dates for either track."""
    keys = PIXEL + ["network", "station_id", "profile_composition_tag"]

    if isinstance(start, pd.DatetimeIndex):
        # Vectorized date pairs, preserving the same station/profile keys as scalar calls.
        rows = sites.loc[
            sites["eligible_" + column.split("_")[-1]], keys + ["date", column]
        ].dropna()
        a = rows[rows.date.isin(start)]
        b = rows[rows.date.isin(end)].copy()
        b["date"] = b.date.map(dict(zip(end, start)))
        paired = a.merge(b, on=keys + ["date"], validate="one_to_one")
        paired[column] = paired[column + "_y"] - paired[column + "_x"]
        return paired.groupby(PIXEL + ["date"])[column].mean()

    def selected(d):
        a = sites[sites.date == pd.Timestamp(d)].set_index(keys)
        return a[column].where(a["eligible_" + column.split("_")[-1]])

    return (selected(end) - selected(start)).dropna().groupby(level=PIXEL).mean()


OZNET_AEST_OFFSET_HOURS = 10
OZNET_INTERVAL_MINUTES = 20


def _match_oznet_col(header: str) -> tuple[str, float] | None:
    h = re.sub(r"\s+", " ", header.strip()).lower()
    if h in ("sm 0-5cm", "sm 4cm", "sm (0-5cm)"):
        return ("sm", 5.0)
    if h in ("sm 0-30cm", "sm 15cm"):
        return ("sm", 30.0)
    if h in ("sm 30-60cm", "sm 45cm"):
        return ("sm", 60.0)
    if h in ("sm 60-90cm", "sm 75cm"):
        return ("sm", 90.0)
    if h.startswith("temp 2.5cm") or h.startswith("temp 4cm"):
        return ("ts", 2.5)
    if h.startswith("temp 15cm"):
        return ("ts", 15.0)
    if h.startswith("temp 45cm"):
        return ("ts", 45.0)
    if h.startswith("temp 75cm"):
        return ("ts", 75.0)
    return None


def oznet_xls_daily_probes(xls_paths: list[Path]):
    """Parse official OzNet 20-min XLS files (AEST UTC+10, %vol) into UTC daily probes.

    Per OzNet MetaData, each value is averaged over the 20 minutes *prior* to its
    timestamp, so timestamps are shifted to interval start (-10h AEST->UTC, -20min)
    before hourly/daily UTC aggregation.
    """
    import xlrd

    sm_chunks: dict[float, list[pd.Series]] = defaultdict(list)
    ts_chunks: dict[float, list[pd.Series]] = defaultdict(list)

    for path in sorted(xls_paths):
        try:
            wb = xlrd.open_workbook(str(path))
        except Exception:
            continue
        data_sheets = [s for s in wb.sheet_names() if "20min" in s.lower() or s.lower() == "data"]
        if not data_sheets:
            continue
        sh = wb.sheet_by_name(data_sheets[0])
        if sh.nrows <= 3:
            continue
        col_map = {}
        for c in range(1, sh.ncols):
            matched = _match_oznet_col(str(sh.cell_value(1, c)))
            if matched is not None:
                col_map[c] = matched
        if not col_map:
            continue

        times = []
        raw_cols: dict[int, list[float]] = {c: [] for c in col_map}
        for r in range(3, sh.nrows):
            c0 = sh.cell(r, 0)
            if c0.ctype != xlrd.XL_CELL_DATE:
                continue
            try:
                dt = xlrd.xldate_as_datetime(c0.value, wb.datemode)
            except Exception:
                continue
            times.append(dt)
            for c in col_map:
                v = sh.cell_value(r, c)
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    fv = np.nan
                raw_cols[c].append(fv)

        if not times:
            continue
        # Official OzNet timestamps are AEST without DST (UTC+10) at the END of each
        # 20-minute averaging window; round to nearest minute first to avoid Excel
        # float microsecond jitter, then shift to UTC interval start.
        utc_index = pd.DatetimeIndex(times).round("min") - pd.Timedelta(
            hours=OZNET_AEST_OFFSET_HOURS, minutes=OZNET_INTERVAL_MINUTES
        )
        for c, (kind, depth) in col_map.items():
            s = pd.Series(raw_cols[c], index=utc_index, dtype=float)
            s = s.where(s > -90.0)
            if kind == "sm":
                # Exclude OzNet zeroed sensor-dropout readings (strictly positive volumetric SM).
                s = (s / 100.0).where(lambda x: (x > 0.0) & (x <= 1.0))
                sm_chunks[depth].append(s)
            else:
                s = s.where(lambda x: x.between(-50.0, 80.0))
                ts_chunks[depth].append(s)

    if not sm_chunks or not ts_chunks:
        return pd.DataFrame(index=CAL), pd.DataFrame(index=CAL), ""

    temp_hr = {}
    for d, chunks in ts_chunks.items():
        s_all = pd.concat(chunks)
        temp_hr[d] = s_all.groupby(s_all.index.floor("h")).mean()
    sm_out, hours_out, mapping = {}, {}, []
    for d, chunks in sorted(sm_chunks.items()):
        target_ts = 2.5 if d <= 8 else 15.0
        ordered_ts = sorted(temp_hr, key=lambda v: abs(v - target_ts))
        preferred = ordered_ts[0]
        a = pd.concat(chunks)
        a = a.groupby(a.index.floor("h")).mean()
        ts_series = pd.Series(np.nan, index=a.index, dtype=float)
        ts_depth = pd.Series(np.nan, index=a.index, dtype=float)
        for td in ordered_ts:
            s_td = temp_hr[td].reindex(a.index)
            fill_mask = ts_series.isna() & s_td.notna()
            ts_series = ts_series.where(~fill_mask, s_td)
            ts_depth = ts_depth.where(~fill_mask, td)
        valid_mask = a.between(0.0, 1.0) & (ts_series > 0.0)
        used = ts_depth[valid_mask].dropna()
        a = a.where(valid_mask)
        daily = a.groupby(a.index.normalize()).agg(["count", "mean"]).reindex(CAL)
        hours_out[d] = daily["count"].fillna(0).astype(int)
        sm_out[d] = daily["mean"].where(hours_out[d] >= SITE_DAILY_MIN_HOURS)
        if used.empty:
            mapping.append(f"{d:g}->none")
        else:
            n_primary = int((used == preferred).sum())
            fb_counts = {
                td: int((used == td).sum()) for td in ordered_ts[1:] if (used == td).any()
            }
            if not fb_counts:
                mapping.append(f"{d:g}->{preferred:g}")
            else:
                used_depths = ([preferred] if n_primary > 0 else []) + list(fb_counts)
                joined = "+".join(f"{td:g}" for td in used_depths)
                mapping.append(f"{d:g}->{joined}(fallback={sum(fb_counts.values())}h)")
    return pd.DataFrame(sm_out, index=CAL), pd.DataFrame(hours_out, index=CAL), ",".join(mapping)


def merge_station_probes(
    primary_sm: pd.DataFrame,
    primary_hours: pd.DataFrame,
    fallback_sm: pd.DataFrame,
    fallback_hours: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, int]:
    """Merge official OzNet (priority) and ISMN (fallback) daily probes by date and depth."""
    depths = sorted(set(primary_sm.columns) | set(fallback_sm.columns))
    p_sm = primary_sm.reindex(index=CAL, columns=depths)
    p_hr = primary_hours.reindex(index=CAL, columns=depths).fillna(0).astype(int)
    f_sm = fallback_sm.reindex(index=CAL, columns=depths)
    f_hr = fallback_hours.reindex(index=CAL, columns=depths).fillna(0).astype(int)

    use_p = p_sm.notna()
    use_f = (~use_p) & f_sm.notna()
    merged_sm = p_sm.where(use_p, f_sm)
    merged_hr = p_hr.where(use_p, f_hr.where(use_f, p_hr)).astype(int)

    has_p = use_p.any(axis=1)
    has_f = use_f.any(axis=1)
    source = pd.Series(
        np.where(
            has_p & has_f,
            "oznet_official+ismn",
            np.where(has_p, "oznet_official", np.where(has_f, "ismn", "missing")),
        ),
        index=CAL,
    )
    fallback_cells = int(use_f.to_numpy().sum())
    return merged_sm, merged_hr, source, fallback_cells


def read_stations(region):
    spec = REGIONS[region]
    tr = Transformer.from_crs(4326, 6933, always_xy=True)

    # 1. Load ISMN ZIP stations first so partial/corrupt official archives never drop ISMN history.
    ismn_records: dict[tuple[str, str], dict] = {}
    for path in sorted((RAW_SOURCE_DIRS["ismn_insitu"] / region).glob("*.zip")):
        with ZipFile(path) as z:
            for (net, station, lat, lon), files in catalog(z).items():
                x, y = tr.transform(lon, lat)
                r = int((GRID_Y0_M - y) // GRID_CELL_M) - spec.roi_rows[0]
                c = int((x - GRID_X0_M) // GRID_CELL_M) - spec.roi_cols[0]
                if not (0 <= r < spec.roi_shape[0] and 0 <= c < spec.roi_shape[1]):
                    continue
                sm, hours, mapping = daily_probes(z, files, net)
                if sm.empty:
                    continue
                ismn_records[net, station] = dict(
                    r=r, c=c, sm=sm, hours=hours, mapping=mapping
                )

    # 2. Load official OzNet XLS stations and merge per (date, depth) with ISMN fallback.
    frames = []
    merged_keys: set[tuple[str, str]] = set()
    oznet_dir = RAW_SOURCE_DIRS["ismn_insitu"] / region / "oznet_official"
    meta_file = oznet_dir / "stations_meta.json"
    if meta_file.is_file():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        for code, info in sorted(meta.items()):
            xls_files = sorted((oznet_dir / code).glob("*.xls"))
            if not xls_files:
                continue
            lat, lon = float(info["lat"]), float(info["lon"])
            station_id = str(info.get("ismn_name", code))
            x, y = tr.transform(lon, lat)
            r = int((GRID_Y0_M - y) // GRID_CELL_M) - spec.roi_rows[0]
            c = int((x - GRID_X0_M) // GRID_CELL_M) - spec.roi_cols[0]
            if not (0 <= r < spec.roi_shape[0] and 0 <= c < spec.roi_shape[1]):
                continue
            sm_off, hours_off, map_off = oznet_xls_daily_probes(xls_files)
            ismn_entry = ismn_records.get(("OZNET", station_id))
            if sm_off.empty and ismn_entry is None:
                continue
            if ismn_entry is not None:
                merged_keys.add(("OZNET", station_id))
                sm, hours, source, n_fb = merge_station_probes(
                    sm_off, hours_off, ismn_entry["sm"], ismn_entry["hours"]
                )
                mapping = (
                    f"official:{map_off};ismn:{ismn_entry['mapping']}(filled={n_fb}d)"
                    if n_fb > 0
                    else f"official:{map_off}"
                )
            else:
                sm, hours = sm_off, hours_off
                source = pd.Series(
                    np.where(sm.notna().any(axis=1), "oznet_official", "missing"), index=CAL
                )
                mapping = f"official:{map_off}"
            if sm.empty:
                continue
            a = profile(sm, hours, "OZNET")
            frames.append(
                a.assign(
                    network="OZNET",
                    station_id=station_id,
                    date=CAL,
                    roi_r=r,
                    roi_c=c,
                    sm_to_ts_cm=mapping,
                    data_source=source.to_numpy(),
                )
            )

    # 3. Emit remaining ISMN-only stations (USCRN, SCAN, and non-Yanco OZNET sites).
    for (net, station), rec in ismn_records.items():
        if (net, station) in merged_keys:
            continue
        sm, hours = rec["sm"], rec["hours"]
        a = profile(sm, hours, net)
        source = pd.Series(np.where(sm.notna().any(axis=1), "ismn", "missing"), index=CAL)
        frames.append(
            a.assign(
                network=net,
                station_id=station,
                date=CAL,
                roi_r=rec["r"],
                roi_c=rec["c"],
                sm_to_ts_cm=rec["mapping"],
                data_source=source.to_numpy(),
            )
        )
    if not frames:
        raise ValueError("No ISMN stations in ROI")
    return frames


def build(region, frames=None):
    target = open_store(region, "target_daily")
    static = open_store(region, "static")
    masks = {
        key: static[key][:].astype(bool)
        for key in ("regional_land_mask", "valid_land_mask", "regional_land_mask_box")
    }
    if frames is None:
        frames = read_stations(region)
    for a in frames:
        pos = (a.roi_r.iloc[0] + UNET_PAD_PX, a.roi_c.iloc[0] + UNET_PAD_PX)
        for key, mask in masks.items():
            a[key] = mask[pos]
    for layer in LAYERS:
        values = np.column_stack([a["raw_sm_" + layer] for a in frames])[:, :, None]
        stats = fit_train_stats(values[:TRAIN], DATES[:TRAIN])
        anomaly = apply_standardize(values, DATES, stats, clip_val=None)
        truth = target["era5_sm_" + layer][:]
        for i, a in enumerate(frames):
            ok = np.isfinite(values[:, i, 0])
            years = training_years(ok)
            paired = ok & np.isfinite(
                truth[:, a.roi_r.iloc[0] + UNET_PAD_PX, a.roi_c.iloc[0] + UNET_PAD_PX]
            )
            a["train_years_" + layer] = years
            a["test_rate_" + layer] = ok[TEST].mean()
            a["paired_days_" + layer] = paired[TEST].sum()
            a["eligible_" + layer] = (
                bool(a.regional_land_mask.iloc[0])
                and a.root_depth_class.iloc[0] in PROFILE_CLASSES
                and years >= SITE_MIN_TRAIN_YEARS
                and ok[TEST].mean() >= SITE_TEST_VALID_RATE_MIN
                and paired[TEST].sum() >= SITE_MIN_PAIRED_DAYS
            )
            a["z_sm_" + layer] = anomaly[:, i, 0]
    sites = pd.concat(frames, ignore_index=True)
    if sites.duplicated(["network", "station_id", "date"]).any():
        raise ValueError("Duplicate station/date")
    dest = insitu_region_dir(region)
    dest.mkdir(parents=True, exist_ok=True)
    sites.to_parquet(dest / "sites_daily.parquet", index=False)
    write_tracks(region, sites)


def write_tracks(region, sites):
    dest = insitu_region_dir(region)
    sites = sites.loc[sites.regional_land_mask & sites.root_depth_class.isin(PROFILE_CLASSES)]
    for track, prefix in [("phys", "raw_sm_"), ("anom", "z_sm_")]:
        cols = [prefix + d for d in LAYERS]
        data = sites[PIXEL + ["date"] + cols].copy()
        for d in LAYERS:
            data.loc[~sites["eligible_" + d], prefix + d] = np.nan
        data = data.dropna(subset=cols, how="all")
        data["network"] = sites.loc[data.index, "network"]
        data["valid_land_mask"] = sites.loc[data.index, "valid_land_mask"]
        grouped = data.groupby(PIXEL + ["date"])
        groups = grouped[cols]
        result = groups.mean().join(groups.count().add_prefix("n_")).dropna(subset=cols, how="all")
        # Thresholds are fitted AFTER physical aggregation, separately by profile class.
        if track == "phys" and not result.empty:
            index = result.index.droplevel("date")
            doys = DOY[CAL.get_indexer(result.index.get_level_values("date"))]
            for col in cols:
                wide = result[col].unstack(PIXEL).reindex(CAL)
                fitted = fit_train_stats(wide.to_numpy()[:TRAIN, :, None], DATES[:TRAIN])
                pixels = wide.columns.get_indexer(index)
                for key in ("q20_doy", "q80_doy"):
                    result[col + "_" + key] = getattr(fitted, key)[doys, pixels, 0]
        elif track == "phys":
            for col in cols:
                for key in ("q20_doy", "q80_doy"):
                    result[col + "_" + key] = np.nan
        result["network"] = grouped["network"].first()
        mixed = grouped["network"].nunique() > 1
        if mixed.any():
            labels = (
                data.drop_duplicates(PIXEL + ["date", "network"])
                .sort_values("network")
                .groupby(PIXEL + ["date"])["network"]
                .agg("+".join)
            )
            result["network"] = labels
        result["valid_land_mask"] = grouped["valid_land_mask"].first()
        result.reset_index().to_parquet(dest / f"pixel_sites_{track}_daily.parquet", index=False)
        print(region, track, len(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--region", choices=("r1_us", "r2_au"))
    args = p.parse_args()
    for r in [args.region] if args.region else ["r2_au", "r1_us"]:
        build(r)
