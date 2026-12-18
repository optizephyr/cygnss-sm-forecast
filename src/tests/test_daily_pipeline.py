"""Small-store end-to-end checks for the daily data interfaces."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import zarr

from configs import paths
from configs.constants import GRID_CELL_M, REGIONS, STATIC_PHYSICAL_RAW_VARS, TRAIN_END
from src.data.daily import ISO, log_rain
from src.data.dataset import (
    PixelSequenceDataset,
    UNetPatchDataset,
    lightgbm_batches,
    nwp_history_indices,
)
from src.data.insitu import paired_change, profile
from src.data.regrid import apply_conservative_normed, axis_overlap, build_conservative_weights
from src.data.satellites import LAT, LON, inventory, mean_valid, project
from src.data.stats_fit import _window_quantiles


def test_weights_orientation_area_and_nan():
    np.testing.assert_allclose(axis_overlap([3, 1, 0], [0, 2, 3]).toarray(), [[1, 1], [1, 0]])
    weights = build_conservative_weights(LON, LAT, "r1_us")
    np.testing.assert_allclose(weights.sum(1).A1, GRID_CELL_M**2, rtol=1e-10)
    a = np.full((720, 1440), 7.0)
    a[:, ::2] = np.nan
    out = apply_conservative_normed(a, weights, "r1_us")
    np.testing.assert_allclose(out, 7)


def test_cyg_offset_and_amsr_inventory(tmp_path, monkeypatch):
    a = np.broadcast_to(np.arange(77, 329)[:, None], (252, 802))
    b = project("cyg_sm", a, "r1_us")
    assert np.isnan(b[:6]).all() and b[6, 0] == 77 and b[-1, -1] == 125
    monkeypatch.setitem(paths.RAW_SOURCE_DIRS, "amsr2_lprm", tmp_path)
    for orbit in "AD":
        for d in ("2018073100", "2019031900", "2019031906"):
            (tmp_path / f"L3_{orbit}_SOILM3_V001_{d}.nc4").touch()
    days, skipped = inventory("amsr2")
    assert len(skipped) == 2 and len(days) == 1
    assert [len(v) for v in days["2019-03-19"].values()] == [2, 2]
    np.testing.assert_allclose(mean_valid([[1, np.nan], [3, 1]]), [2, 1])


def test_stats_quantiles_and_neighborhood():
    a = np.random.default_rng(20).normal(size=(151, 6, 4))
    a[a < 0.2] = np.nan
    a[:, 0, 0] = np.nan
    expected = np.nanquantile(a[:, :, 1:], [0.2, 0.8], axis=0)
    actual = np.stack(list(_window_quantiles(a, np.isfinite(a).sum(0))))
    np.testing.assert_allclose(actual[:, :, 1:], expected)
    assert np.isnan(actual[:, 0, 0]).all()
    rain = np.zeros((2, 3, 3))
    rain[0, 0, 0] = 8
    rain[0, 1, 0] = np.nan
    np.testing.assert_allclose(log_rain(rain, True)[:, 1, 1], [np.log(2), 0])


def test_profiles_and_paired_changes():
    a = pd.DataFrame(
        {5: [0.1, 0.2], 10: [0.2, np.nan], 20: [0.3, 0.4], 50: [0.4, 0.5], 100: [0.5, 0.6]}
    )
    hours = a.notna() * 20
    full = profile(a, hours, "SCAN")
    assert full.raw_sm_root[0] == pytest.approx(0.3675)
    assert np.isnan(full.raw_sm_root[1]) and full.profile_composition_tag[1] == "shal_20only"
    assert profile(a.drop(columns=100), hours, "USCRN").root_depth_class[0] == "proxy_50cm"
    oz = a.rename(columns={10: 30, 20: 60, 50: 90})
    assert profile(oz, oz.notna() * 20, "OZNET").raw_sm_root[0] == pytest.approx(0.3)
    sites = full.assign(
        network="SCAN",
        station_id="x",
        roi_r=1,
        roi_c=2,
        eligible_surf=True,
        date=pd.to_datetime(ISO[:2]),
    )
    assert paired_change(sites, *ISO[:2], "raw_sm_surf").empty
    sites["profile_composition_tag"] = "full_100cm"
    assert paired_change(sites, *ISO[:2], "raw_sm_surf").iloc[0] == pytest.approx(0.1)


@pytest.fixture
def stores(tmp_path, monkeypatch):
    region = "r3_cn"
    shape = (32, 32)
    monkeypatch.setitem(
        REGIONS, region, replace(REGIONS[region], canvas_shape=shape, roi_shape=(16, 16))
    )
    monkeypatch.setattr(paths, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(paths, "STATS_DIR", tmp_path / "stats")
    stats = zarr.open_group(str(paths.stats_region_dir(region) / "train.zarr"), mode="w")
    stats.attrs.update(fit_end_date=TRAIN_END, region=region)

    def store(name):
        g = zarr.open_group(str(paths.processed_region_dir(region) / (name + ".zarr")), mode="w")
        if name.endswith("_daily"):
            g.array("init_date" if name == "nwp_daily" else "date", ISO)
        return g

    def param(key):
        p = stats.require_group(key)
        p.attrs["fit_end_date"] = TRAIN_END
        p.zeros("clim", shape=(365, *shape), dtype="f4")
        p.ones("std", shape=shape, dtype="f4")

    static = store("static")
    static.attrs["fit_end_date"] = TRAIN_END
    for name in STATIC_PHYSICAL_RAW_VARS:
        static.ones(name, shape=shape)
        stats.require_group(name).attrs.update(mean=0, std=1)
    static.ones("canvas_land_mask", shape=shape)
    static.zeros("valid_land_mask", shape=shape)[8:-8, 8:-8] = 1
    for name, keys, value in [
        ("target_daily", ["era5_sm_surf", "era5_sm_shal", "era5_sm_root"], 8),
        ("cyg_daily", ["cyg_sm"], 1),
        ("smap_daily", ["smap_sm"], 1),
        ("met_era5_daily", ["met_tp", "met_t2m", "met_d2m", "met_ssrd"], 2),
    ]:
        g = store(name)
        for key in keys:
            g.full(key, shape=(len(ISO), *shape), chunks=(1, *shape), fill_value=value, dtype="f4")
            if key != "met_tp":
                param(key)
        if name == "target_daily":
            g["era5_sm_surf"][8] = 0.75
    param("met_log_tp")
    param("met_log_tp_3x3")
    nwp = store("nwp_daily")
    nwp.attrs.update(init_utc_hour=12, rad_mode="ssrd")
    nwp.array("lead", np.arange(1, 11))
    for key in ("tp", "t2m", "d2m", "ssrd"):
        nwp.full(
            "nwp_" + key,
            shape=(len(ISO), 10, *shape),
            chunks=(1, 1, *shape),
            fill_value=3,
            dtype="f4",
        )
    for lead in range(1, 11):
        for k in ("log_tp", "log_tp_3x3", "t2m", "d2m", "ssrd"):
            param(f"nwp_{k}/lead_{lead}")
    zarr.consolidate_metadata(stats.store)
    return region


def test_datasets(stores):
    ds = PixelSequenceDataset(stores, "s1", "g1_cyg", "train")
    assert len(ds) == 1727 * 256
    h, f, s, y = ds[0]
    assert (h.shape, f.shape, s.shape, y.shape) == ((14, 5), (7, 0), (9,), (7,))
    assert (y == 8).all()
    patch = UNetPatchDataset(ds)
    assert patch[0][0].shape == (79, 32, 32)
    assert patch.mosaic(np.ones((1, 7, 32, 32))).shape == (7, 16, 16)
    x, ys = next(lightgbm_batches(ds, [0, 1]))
    assert x.shape == (2, 79) and len(ys) == 7
    ds = PixelSequenceDataset(stores, "s2", "e3a_smap_nofut", "train")
    h, f, s, y = ds[0]
    assert not h[:, 5:10].any() and not f[:, :4].any() and f[-1, 4] == 1
    assert nwp_history_indices(13, "fixed") == [(8, i) for i in range(1, 6)]
    assert nwp_history_indices(13, "rolling") == [(i, 1) for i in range(8, 13)]

    def sample(swap):
        return PixelSequenceDataset(
            stores, "s3", "rt3_cyg_smap", "train", latencies={"cyg": 2}, swap_rain=swap
        )[0]

    h, f, s, y = sample(False)
    other, forecast, bg, _ = sample(True)
    assert h.shape == (14, 15) and f.shape == (10, 8) and s.shape == (12,)
    assert s[-3] == 0.75 and not h[-2:, 6].any()
    np.testing.assert_allclose(h[:9, 10], np.log(3))
    np.testing.assert_allclose(h[-5:, 10], np.log(4))
    np.testing.assert_allclose(other[-5:, [10, 14]], np.log(3))
    np.testing.assert_array_equal(other[:, 11:14], h[:, 11:14])
    np.testing.assert_array_equal(f, forecast)
    np.testing.assert_array_equal(s, bg)


def test_fit_valid_dates_stop_at_training_boundary(monkeypatch, tmp_path):
    from src.data import fit_region
    from src.data.daily import TRAIN

    monkeypatch.setattr(paths, "STATS_DIR", tmp_path)
    static = zarr.group()
    static.attrs["fit_end_date"] = TRAIN_END
    static.ones("valid_land_mask", shape=(1, 2))
    static.ones("canvas_land_mask", shape=(1, 2))
    for name in STATIC_PHYSICAL_RAW_VARS:
        static.array(name, np.array([[1.0, 3.0]]))
    target = np.arange(len(ISO), dtype=float)[:, None, None] * np.ones((1, 1, 2)) * 0.0001
    target[TRAIN:] = 999
    rain = np.ones((TRAIN, 10, 1, 2))
    rain[TRAIN - 10 :, 9] = 1e5
    monkeypatch.setattr(fit_region, "open_store", lambda *_: static)
    monkeypatch.setattr(
        fit_region,
        "dynamic_fields",
        lambda _: [("era5_sm_surf", target, 0), ("nwp_log_tp_3x3/lead_10", rain, 10)],
    )
    fit_region.fit_region("r1_us")
    g = zarr.open_consolidated(str(tmp_path / "r1_us/train.zarr"))
    assert g.attrs["fit_end_date"] == TRAIN_END
    np.testing.assert_allclose(g["nwp_log_tp_3x3/lead_10/clim"][:], np.log(2))
    np.testing.assert_allclose(g["era5_sm_surf/sig_thresh_m3m3"][:], np.arange(1, 11) * 0.0001)
    assert g["elev_mean"].attrs["mean"] == 2
    assert g["era5_sm_surf/q80_doy"][:].max() < 0.2


def test_rain_error_edges_and_missing_days():
    from src.data.fit_region import rain_error_edges

    era = np.ones((20, 1, 1))
    nwp = np.broadcast_to(np.arange(1, 6)[None, :, None, None], (20, 5, 1, 1)).astype(float)
    nwp[9, 4] = np.nan
    edges = rain_error_edges(era, nwp, np.ones((1, 1), bool), [13, 14, 15])
    np.testing.assert_allclose(edges["fixed"], 10.0)
    np.testing.assert_allclose(edges["rolling"], 0.0)


def test_hourly_quality_and_minimum_hours(tmp_path):
    from zipfile import ZipFile

    from src.data.insitu import daily_probes

    p = tmp_path / "example.zip"
    with ZipFile(p, "w") as z:
        for kind in ("sm", "ts"):
            rows = ["header"]
            for d in [1, 2]:
                for h in range(20):
                    value = 0.1 if kind == "sm" else (0 if h < d else 1)
                    flag = "B" if h == 19 and kind == "sm" else "G"
                    rows.append(f"2018/08/0{d} {h:02}:00 {value} {flag} M")
            z.writestr(kind, "\n".join(rows))
    with ZipFile(p) as z:
        a, hours, _ = daily_probes(z, {("sm", 5): ["sm"], ("ts", 5): ["ts"]}, "SCAN")
    assert hours[5].iloc[:2].tolist() == [18, 17]
    assert a[5].iloc[0] == pytest.approx(0.1) and np.isnan(a[5].iloc[1])


def test_x_band_flags():
    from src.data.satellites import amsr_x_fields

    mask = np.array([0, 2, 4, 8, 16, 32, 64, 112, 128, 256, 512, 1024, 18, -1])
    out = amsr_x_fields(np.full(mask.shape, 0.2), np.full(mask.shape, 0.9), mask)
    np.testing.assert_array_equal(np.isfinite(out["amsr2_sm"]), np.isin(mask, [0, 4, 8, 32, 64]))
    np.testing.assert_array_equal(
        np.isfinite(out["amsr2_vod"]), np.isin(mask, [0, 4, 8, 16, 32, 64, 112])
    )


def test_coast_rain_mask():
    land = np.eye(3, dtype=bool)
    gfs = np.where(land, 5.0, 1210.0)
    era = np.where(land, 5.0, np.nan)
    np.testing.assert_allclose(log_rain(gfs, True, land=land), log_rain(era, True, land=land))
    assert log_rain(gfs, False, land=land)[0, 1] == pytest.approx(np.log1p(1210))


def test_nwp_missing_target_policy(stores):
    root = paths.processed_region_dir(stores)
    g = zarr.open_group(str(root / "nwp_daily.zarr"), mode="a")
    g["nwp_t2m"][13, 9] = np.nan
    g["nwp_d2m"][13, 0, 0, 0] = np.nan
    g["nwp_t2m"][13, 2, 8, 8] = np.nan

    def ds(**kw):
        return PixelSequenceDataset(stores, "s3", "rt0_nosat", "train", **kw)

    data = ds()
    assert np.flatnonzero(np.isnan(data[0][-1])).tolist() == [2, 9]
    assert np.flatnonzero(np.isnan(data[1][-1])).tolist() == [9]
    assert data.missing_inputs[13][1][:3] == [0, 257, 0]
    assert data.missing_nwp_by_lead[13][-1] == 256
    assert np.isfinite(ds(mask_missing_nwp=False)[0][-1]).all()
    assert np.isfinite(ds(lead0=True)[0][-1]).all()


def test_strata_frozen_on_b():
    from src.data.land import stratify

    edges, labels = stratify(
        np.array([0.0, 2.0, 100.0, np.nan]), np.array([1, 1, 0, 0], bool), np.ones(4, bool), 2
    )
    assert edges == [1.0]
    assert labels.tolist() == [0, 1, 1, -1]


def test_proxy_is_fixed_and_training_years_need_coverage():
    from src.data.insitu import CAL, TEST, TRAIN_YEAR, training_years

    a = pd.DataFrame(0.2, index=CAL, columns=[5, 10, 20, 50, 100])
    a[100] = 0.6
    a.loc[TEST, 100] = np.nan
    b = profile(a, a.notna() * 20, "SCAN")
    assert b.downgraded_100cm.all() and (b.root_depth_class == "proxy_50cm").all()
    np.testing.assert_allclose(b.raw_sm_root, 0.2)
    sparse = np.zeros(len(CAL), bool)
    sparse[np.unique(TRAIN_YEAR, return_index=True)[1]] = True
    assert training_years(sparse) == 0
    assert training_years(np.ones_like(sparse)) == 5


def test_track_domain_and_network(tmp_path, monkeypatch):
    from src.data.insitu import LAYERS, write_tracks

    monkeypatch.setattr(paths, "INSITU_DIR", tmp_path)
    (tmp_path / "r1_us").mkdir()
    sites = pd.DataFrame(
        dict(
            roi_r=[1, 1, 2, 3],
            roi_c=1,
            network=["USCRN", "SCAN", "SCAN", "SCAN"],
            date=pd.Timestamp(ISO[0]),
            root_depth_class=["full_100cm"] * 3 + ["incomplete"],
            regional_land_mask=[True, True, False, True],
            valid_land_mask=False,
        )
    )
    for layer in LAYERS:
        sites["eligible_" + layer] = True
        sites["raw_sm_" + layer] = [0.1, 0.3, 0.8, 0.9]
        sites["z_sm_" + layer] = [1.0, 3.0, 8.0, 9.0]
    write_tracks("r1_us", sites)
    for track, col, expected in [("phys", "raw_sm_surf", 0.2), ("anom", "z_sm_surf", 2.0)]:
        a = pd.read_parquet(tmp_path / "r1_us" / f"pixel_sites_{track}_daily.parquet")
        assert len(a) == 1 and a.network.iloc[0] == "SCAN+USCRN"
        assert a[col].iloc[0] == pytest.approx(expected)


def test_oznet_official_xls_utc_conversion_and_qc(tmp_path, monkeypatch):
    import datetime as dt

    import xlrd

    from src.data.insitu import oznet_xls_daily_probes

    class _Cell:
        def __init__(self, ctype, value):
            self.ctype = ctype
            self.value = value

    class _Sheet:
        def __init__(self, rows):
            self._rows = rows
            self.nrows = len(rows)
            self.ncols = len(rows[0])

        def cell(self, r, c):
            v = self._rows[r][c]
            if r >= 3 and c == 0:
                return _Cell(xlrd.XL_CELL_DATE, v)
            return _Cell(xlrd.XL_CELL_NUMBER, v)

        def cell_value(self, r, c):
            return self._rows[r][c]

    class _Book:
        datemode = 0

        def __init__(self, sheet):
            self._sheet = sheet

        def sheet_names(self):
            return ["20min Data"]

        def sheet_by_name(self, name):
            assert name == "20min Data"
            return self._sheet

    # Official OzNet timestamps are AEST (UTC+10) at the END of each 20-min interval.
    # - 2018-08-01 10:00 AEST = [2018-07-31 23:40, 24:00) UTC -> previous UTC day (ignored on 08-01)
    # - 2018-08-01 10:20, 10:40, 11:00 AEST = hour 00 of 2018-08-01 UTC
    # - 2018-08-02 10:00 AEST = [2018-08-01 23:40, 24:00) UTC -> hour 23 of 2018-08-01 (not 08-02)
    rows = [
        ["YANCO (Y3)", "", "", "", "", "", "", ""],
        ["DATE-TIME", "Temp 4cm", "Temp 15cm", "SM 4cm", "SM 15cm", "SM 45cm", "SM 75cm", "Rain"],
        ["", "(C)", "(C)", "mSec", "mSec", "mSec", "mSec", "(mm)"],
    ]
    excel_epoch = dt.datetime(1899, 12, 30)

    def add_row(ts_aest, t4, t15, sm5, sm30=25.0, sm60=30.0, sm90=35.0):
        serial = (ts_aest - excel_epoch).total_seconds() / 86400.0
        rows.append([serial, t4, t15, sm5, sm30, sm60, sm90, 0.0])

    # Cross-day boundary record belonging to 2018-07-31 23:00 UTC (must not pollute 2018-08-01)
    add_row(dt.datetime(2018, 8, 1, 10, 0), -99.0, 12.0, 99.0)
    # Hour 00 of 2018-08-01 UTC: 10:20 (10%), 10:40 (20%), 11:00 (30%) -> hour mean = 20%
    add_row(dt.datetime(2018, 8, 1, 10, 20), -99.0, 12.0, 10.0)
    add_row(dt.datetime(2018, 8, 1, 10, 40), -99.0, 12.0, 20.0)
    add_row(dt.datetime(2018, 8, 1, 11, 0), -99.0, 12.0, 30.0)
    # Hours 01..16 of 2018-08-01 UTC (16 more hours -> 17 total so far)
    for h in range(1, 17):
        add_row(dt.datetime(2018, 8, 1, 10, 20) + dt.timedelta(hours=h), -99.0, 12.0, 20.0)
    # 2018-08-02 10:00 AEST = hour 23 of 2018-08-01 UTC -> brings 2018-08-01 to 18 hours!
    add_row(dt.datetime(2018, 8, 2, 10, 0), -99.0, 12.0, 20.0)
    # Day 2 (2018-08-02 UTC): only 17 hours (10:20..02:20+1) -> below 18h threshold -> NaN
    for h in range(17):
        add_row(dt.datetime(2018, 8, 2, 10, 20) + dt.timedelta(hours=h), -99.0, 12.0, 22.0)

    fake_path = tmp_path / "y3_18_wi.xls"
    fake_path.write_bytes(b"fake")
    monkeypatch.setattr(xlrd, "open_workbook", lambda _: _Book(_Sheet(rows)))

    sm, hours, mapping = oznet_xls_daily_probes([fake_path])
    assert hours[5.0].iloc[:2].tolist() == [18, 17]
    assert sm[5.0].iloc[0] == pytest.approx(0.20)
    assert sm[30.0].iloc[0] == pytest.approx(0.25)
    assert sm[60.0].iloc[0] == pytest.approx(0.30)
    assert sm[90.0].iloc[0] == pytest.approx(0.35)
    assert np.isnan(sm[5.0].iloc[1])
    # All 36 valid UTC hours (1 on 07-31, 18 on 08-01, 17 on 08-02) fell back from 2.5cm to 15cm
    assert "5->15(fallback=36h)" in mapping
    assert "30->15" in mapping and "30->15(fallback" not in mapping


def test_oznet_merge_preserves_ismn_and_tracks_source():
    from src.data.insitu import CAL, merge_station_probes

    off_sm = pd.DataFrame(np.nan, index=CAL, columns=[5.0, 30.0])
    off_hr = pd.DataFrame(0, index=CAL, columns=[5.0, 30.0])
    ismn_sm = pd.DataFrame(np.nan, index=CAL, columns=[5.0, 30.0])
    ismn_hr = pd.DataFrame(0, index=CAL, columns=[5.0, 30.0])

    # Day 0: official valid on both depths (overrides ISMN)
    off_sm.iloc[0] = [0.21, 0.31]
    off_hr.iloc[0] = [24, 24]
    ismn_sm.iloc[0] = [0.19, 0.29]
    ismn_hr.iloc[0] = [20, 20]
    # Day 1: official valid only on 30cm, NaN on 5cm -> ISMN fills 5cm
    off_sm.iloc[1, 1] = 0.32
    off_hr.iloc[1, 1] = 24
    ismn_sm.iloc[1] = [0.15, 0.28]
    ismn_hr.iloc[1] = [22, 22]
    # Day 2: official missing completely -> ISMN fills both
    ismn_sm.iloc[2] = [0.16, 0.27]
    ismn_hr.iloc[2] = [21, 21]

    sm, hr, src, n_fb = merge_station_probes(off_sm, off_hr, ismn_sm, ismn_hr)
    assert sm.iloc[0].tolist() == pytest.approx([0.21, 0.31])
    assert sm.iloc[1].tolist() == pytest.approx([0.15, 0.32])
    assert sm.iloc[2].tolist() == pytest.approx([0.16, 0.27])
    assert hr.iloc[1].tolist() == [22, 24]
    assert src.iloc[:4].tolist() == ["oznet_official", "oznet_official+ismn", "ismn", "missing"]
    assert n_fb == 3


def test_download_oznet_nonzero_exit_on_failure(monkeypatch):
    from src.data import download_oznet

    monkeypatch.setattr(
        download_oznet,
        "download_oznet_yanco",
        lambda *a, **kw: {"total": 10, "downloaded": 9, "skipped": 0, "failed": 1},
    )
    monkeypatch.setattr("sys.argv", ["download_oznet"])
    with pytest.raises(SystemExit) as exc:
        download_oznet.main()
    assert exc.value.code == 1

    monkeypatch.setattr("sys.argv", ["download_oznet", "--allow-partial"])
    download_oznet.main()
