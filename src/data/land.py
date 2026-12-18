"""Build training-only regional masks and stratification variables."""

import argparse
import warnings
import zipfile

import numpy as np
import rasterio
import shapefile
import shapely
from pyproj import Transformer
from rasterio.windows import Window
from scipy import sparse

from configs.constants import (
    CYGNSS_TRAIN_MIN_RAW_DAYS,
    GRID_CELL_M,
    GRID_SLICE_MIN_VALID_PIXELS,
    REGIONS,
    TRAIN_END,
)
from configs.paths import RAW_SOURCE_DIRS, processed_region_dir, regrid_weights_path
from src.data.daily import DOY, TRAIN, open_store
from src.data.ingest_gee import _atomic_update_zarr
from src.data.regrid import (
    apply_conservative_normed,
    build_conservative_weights,
    canvas_edges,
    load_weights,
    save_weights,
)

RAW = RAW_SOURCE_DIRS["static_raw"]


def source(pattern):
    (p,) = RAW.glob(pattern)
    return p


def archive_path(p, ext):
    with zipfile.ZipFile(p) as z:
        (member,) = [n for n in z.namelist() if n.endswith(ext)]
    return f"zip://{p}!{member}"


def fractions(region, name, path):
    """Use the two 1D factors directly, streaming the 100 m raster by row."""
    with rasterio.open(path) as f:
        t = f.transform
        if t.b or t.d or (f.crs is None and name != "gmia") or (f.crs and f.crs.to_epsg() != 4326):
            raise ValueError(path)
        wy, wx = build_conservative_weights(
            t.c + t.a * np.arange(f.width + 1),
            t.f + t.e * np.arange(f.height + 1),
            region,
            name,
            factorized=True,
        )
        left, right = wx.indices.min(), wx.indices.max() + 1
        wx = wx[:, left:right]
        num = np.zeros(REGIONS[region].canvas_shape)
        den = np.zeros_like(num)
        end = wy.indices.max() + 1
        for start in range(wy.indices.min(), end, 256):
            stop = min(start + 256, end)
            a = (
                f.read(1, window=Window(left, start, right - left, stop - start), masked=True)
                .astype("f4")
                .filled(np.nan)
            )
            ok = (a >= 0) & (a <= 100)
            block = wy[:, start:stop]
            num += block @ (wx @ np.where(ok, a, 0).T).T
            den += block @ (wx @ ok.T).T
        return np.divide(num, 100 * den, out=np.full_like(num, np.nan), where=den > 0)


def polar_weights(f, region):
    """Intersect projected four-corner UiO cells with EASE rectangles in strips."""
    from rasterio.warp import transform_bounds

    x, y = canvas_edges(region)
    h, w = REGIONS[region].canvas_shape
    bounds = transform_bounds(6933, f.crs, x[0], y[-1], x[-1], y[0], densify_pts=256)
    raw = f.window(*bounds)
    window = Window(
        int(raw.col_off) - 2, int(raw.row_off) - 2, int(raw.width) + 5, int(raw.height) + 5
    ).intersection(Window(0, 0, f.width, f.height))
    t = f.window_transform(window)
    height, width = int(window.height), int(window.width)
    path = regrid_weights_path("uio", region)
    if path.exists():
        cached = load_weights("uio", region)
        if cached.shape == (h * w, height * width):
            return window, cached
    tr = Transformer.from_crs(f.crs, 6933, always_xy=True)
    pieces = []
    for start in range(0, height, 64):
        end = min(start + 64, height)
        u, v = np.meshgrid(t.c + t.a * np.arange(width + 1), t.f + t.e * np.arange(start, end + 1))
        px, py = tr.transform(u, v)

        def corners(a):
            return np.stack([a[:-1, :-1], a[:-1, 1:], a[1:, 1:], a[1:, :-1]], axis=-1).reshape(
                -1, 4
            )

        cx, cy = corners((px - x[0]) / GRID_CELL_M), corners((y[0] - py) / GRID_CELL_M)
        c, r = np.floor(cx.min(1)).astype(int), np.floor(cy.min(1)).astype(int)
        ce, re = np.floor(cx.max(1)).astype(int), np.floor(cy.max(1)).astype(int)
        inside = (c >= 0) & (r >= 0) & (ce < w) & (re < h) & (ce == c) & (re == r)
        j = np.flatnonzero(inside)
        area = (
            abs(
                (cx[j, 2] - cx[j, 0]) * (cy[j, 3] - cy[j, 1])
                - (cy[j, 2] - cy[j, 0]) * (cx[j, 3] - cx[j, 1])
            )
            * 0.5
        )
        rows, cols, vals = [r[j] * w + c[j]], [j], [area]
        edge = np.flatnonzero(~inside & (ce >= 0) & (re >= 0) & (c < w) & (r < h))
        for dc in range(int((ce - c).max()) + 1):
            for dr in range(int((re - r).max()) + 1):
                cc, rr = c[edge] + dc, r[edge] + dr
                k = (
                    (cc >= 0)
                    & (rr >= 0)
                    & (cc < w)
                    & (rr < h)
                    & (cc <= ce[edge])
                    & (rr <= re[edge])
                )
                if not k.any():
                    continue
                j = edge[k]
                a, b = cc[k], rr[k]
                poly = shapely.polygons(np.stack((cx[j], cy[j]), axis=-1))
                vals.append(
                    shapely.area(shapely.intersection(poly, shapely.box(a, b, a + 1, b + 1)))
                )
                rows.append(b * w + a)
                cols.append(j)
        pieces.append(
            sparse.csr_matrix(
                (
                    np.concatenate(vals) * GRID_CELL_M**2,
                    (np.concatenate(rows), np.concatenate(cols)),
                ),
                shape=(h * w, len(c)),
            )
        )
    weights = sparse.hstack(pieces, format="csr")
    save_weights(weights, "uio", region)
    return window, weights


def permafrost(region):
    if region == "r2_au":
        return np.full(REGIONS[region].canvas_shape, np.nan)
    with rasterio.open(archive_path(source("UiO*.zip"), ".tif")) as f:
        window, weights = polar_weights(f, region)
        a = f.read(1, window=window, masked=True).filled(np.nan)
        return apply_conservative_normed(np.where((a >= 0) & (a <= 1), a, np.nan), weights, region)


def memory(sm):
    """AR(1) e-folding time in days on training seasonal anomalies."""
    years = DOY[: len(sm)]
    sums = np.zeros((365, *sm.shape[1:]))
    counts = np.zeros_like(sums)
    np.add.at(sums, years, np.nan_to_num(sm))
    np.add.at(counts, years, np.isfinite(sm))
    from scipy.ndimage import convolve1d

    def roll(a):
        return convolve1d(a, np.ones(31), axis=0, mode="wrap")

    clim = roll(sums) / np.maximum(roll(counts), 1)
    a = sm - clim[years]
    x, y = a[:-1], a[1:]
    ok = np.isfinite(x) & np.isfinite(y)
    with np.errstate(invalid="ignore", divide="ignore"):
        phi = np.nansum(x * y, 0) / np.sum(np.where(ok, x * x, 0), 0)
        return np.where((phi > 0) & (phi < 1) & (ok.sum(0) >= 3), -1 / np.log(phi), np.nan)


def training_observations(region, product, key):
    """Read a frozen training prefix once the satellite writer has checkpointed it."""
    import zarr

    from src.data.daily import ISO

    name = product + "_daily"
    prefix = processed_region_dir(region) / (name + ".zarr.partial")
    if prefix.is_dir():
        partial = zarr.open_group(str(prefix), mode="r")
        if partial.attrs.get("next_day", 0) < TRAIN or not np.array_equal(partial["date"][:], ISO):
            raise ValueError(f"{product} training period incomplete")
        return partial[key][:TRAIN]
    return open_store(region, name)[key][:TRAIN]


# Natural Earth geometry identifiers used for the study domains.
DOMAIN_CODES = {"r1_us": ("USA",), "r2_au": ("AUS",), "r3_cn": ("CHN", "HKG", "MAC", "TWN")}


def domain_mask(region, lon, lat):
    from shapely.geometry import shape

    codes = set(DOMAIN_CODES[region])
    inside = np.zeros(lon.shape, bool)
    with shapefile.Reader(str(source("ne_*.zip"))) as reader:
        for record in reader.iterShapeRecords():
            code = record.record.ADM0_A3
            if code in codes:
                inside |= shapely.contains_xy(shape(record.shape.__geo_interface__), lon, lat)
                codes.remove(code)
    if codes:
        raise ValueError(f"Missing Natural Earth geometries: {codes}")
    return inside


def stratify(values, reference, domain, count):
    """Freeze boundaries on B, apply unchanged to the whole land box."""
    ok = reference & np.isfinite(values)
    if not ok.any():
        raise ValueError("No valid reference values for stratification")
    edges = np.quantile(values[ok], np.arange(1, count) / count).tolist()
    return edges, np.where(domain & np.isfinite(values), np.digitize(values, edges), -1)


def build(region):
    grid = open_store(region, "grid_meta")
    static = open_store(region, "static")
    target = open_store(region, "target_daily")
    cyg = training_observations(region, "cyg", "cyg_sm")
    vod = training_observations(region, "amsr2", "amsr2_vod")
    days = np.isfinite(cyg).sum(0)
    n = np.isfinite(vod).sum(0)
    clim = np.divide(np.nansum(vod, 0, dtype=float), n, out=np.full(n.shape, np.nan), where=n > 0)
    spec = REGIONS[region]

    def within(axis, limits):
        a = grid["global_" + axis][:]
        return (a >= limits[0]) & (a < limits[1])

    country = domain_mask(region, grid["lon"][:], grid["lat"][:])
    prob = permafrost(region)
    frozen = (prob >= 0.5) | (static["st4_train_max"][:] < 273.15)
    land = (static["land_frac"][:] >= 0.5) & (static["lake_cover"][:] < 0.5) & ~frozen
    box = land & grid["roi_mask"][:].astype(bool)
    regional = box & country
    valid = regional & (days >= CYGNSS_TRAIN_MIN_RAW_DAYS)
    crop = fractions(region, "probav", source("PROBAV*.tif"))
    irrig = fractions(region, "gmia", archive_path(source("gmia*.zip"), ".asc"))
    arrays = dict(
        cropland_frac=crop,
        irrig_frac=irrig,
        vod_clim=clim,
        vod_valid_days=n,
        country_center_mask=country,
        cyg_valid_rate=days / TRAIN,
        cyg_raw_days=days,
        permafrost_prob=prob,
        canvas_land_mask=land,
        regional_land_mask=regional,
        regional_land_mask_box=land & grid["roi_mask"][:].astype(bool),
        valid_land_mask_box=land
        & grid["roi_mask"][:].astype(bool)
        & (days >= CYGNSS_TRAIN_MIN_RAW_DAYS),
        valid_land_mask=valid,
        strict_center_mask=within("row", spec.strict_center_rows)
        & within("col", spec.strict_center_cols),
        irrig_crop_bin=np.where(
            box & (crop >= 0.5) & np.isfinite(irrig), (irrig > 0.2).astype(int), -1
        ),
    )
    cuts = {}

    def bins(name, v, count):
        cuts[name], arrays[name] = stratify(v, valid, box, count)

    counts = [int((valid & (arrays["irrig_crop_bin"] == i)).sum()) for i in (0, 1)]
    if min(counts) < GRID_SLICE_MIN_VALID_PIXELS:
        warnings.warn(
            f"{region} irrigation B pixels [low, high]={counts}, minimum {GRID_SLICE_MIN_VALID_PIXELS}"
        )
    memory_counts = {}
    bins("vod_q_bin", clim, 4)
    bins("elev_std_bin", static["elev_std"][:], 3)
    for layer in ("surf", "shal", "root"):
        tau = memory(target["era5_sm_" + layer][:TRAIN])
        # Preserve raw e-folding estimates; flag unstable and undefined values for sensitivity runs.
        flag = np.where(~np.isfinite(tau), 2, (tau > 365).astype(int))
        arrays["smm_tau_flag_" + layer] = flag
        memory_counts[layer] = [int(np.sum(valid & (flag == i))) for i in (1, 2)]
        arrays["smm_tau_" + layer] = tau
        bins("smm_q_" + layer + "_bin", tau, 4)
    arrays["smm_q_bin"] = arrays["smm_q_surf_bin"]
    attrs = dict(
        fit_end_date=TRAIN_END,
        bin_edges=cuts,
        domain_codes=DOMAIN_CODES[region],
        mask_counts={
            k: int(arrays[k].sum())
            for k in (
                "regional_land_mask",
                "valid_land_mask",
                "regional_land_mask_box",
                "valid_land_mask_box",
            )
        },
        irrigation_B_low_high=counts,
        memory_B_gt365_undefined=memory_counts,
        memory_flags={"0": "valid", "1": "over 365 days", "2": "undefined"},
        land_sources=sorted(p.name for p in RAW.glob("*") if not p.name.startswith(".")),
        land_rule="ERA5 lake_cover < 0.5; exclude UiO >= 0.5 or st4_train_max < 273.15 K; UiO NH only; country center per domain_codes",
        smm_method="AR1 e-folding on 31d seasonal anomalies",
    )
    _atomic_update_zarr(
        processed_region_dir(region) / "static.zarr",
        {k: (a, "f4" if a.dtype.kind == "f" else "i4", None) for k, a in arrays.items()},
        group_attrs=attrs,
    )
    print(region, regional.sum(), valid.sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", choices=REGIONS)
    args = parser.parse_args()
    for region in [args.region] if args.region else REGIONS:
        build(region)
