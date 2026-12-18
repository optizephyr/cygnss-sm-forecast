"""Feature channel assembly and fixed-slot dataset contracts for pixel-level and 2D U-Net models.

Enforces Contract Tests #1 (time causality), #3 (equal-channel & fixed dual-slot fairness), and #4 (hygiene).
"""

from __future__ import annotations

from dataclasses import dataclass

from configs.constants import (
    BG_S3_FEATURE_NAMES,
    DECODER_TIME_FEATURE_NAMES,
    DUAL_SLOT_ORDER,
    FORBIDDEN_FEATURE_NAMES,
    MET_S2_FEATURE_NAMES,
    MET_S2_FEATURE_NAMES_SSR,
    MET_S3_FEATURE_NAMES,
    MET_S3_FEATURE_NAMES_SSR,
    STATIC_FEATURE_NAMES,
    VALID_RAD_MODES,
    sat_channel_names,
)

GROUP_SATELLITES: dict[str, tuple[str, ...]] = {
    # Baselines & Lead-0 initial-state estimators
    "b0_clim": (),
    "b1_persist_anom": (),
    "b1_persist_phys": (),
    "b2_lin_decay": (),
    "b2_ar1": (),
    "b3_latest_cyg": ("cyg",),
    "b3_latest_smap": ("smap",),
    "g0_lead0_cyg": ("cyg",),
    "g0_lead0_smap": ("smap",),
    "g0_lead0_amsr2": ("amsr2",),
    "g0_lead0_dual": ("smap", "cyg"),
    # Stage 1 & Stage 2 groups (including Exp 3 primary 2x2 + supplementary 4 groups + standalone AMSR2)
    "g1_cyg": ("cyg",),
    "g2_smap": ("smap",),
    "g3_amsr2": ("amsr2",),
    "g4_cyg_smap": ("smap", "cyg"),
    "g_nosat": (),
    "e3a_smap_nofut": ("smap",),
    "e3b_dual_nofut": ("smap", "cyg"),
    "e3s1_histmet_only": (),
    "e3s2_histmet_cyg": ("cyg",),
    # Stage 3 operational groups
    "rt0_nosat": (),
    "rt1_smap": ("smap",),
    "rt2_cyg": ("cyg",),
    "rt3_cyg_smap": ("smap", "cyg"),
    # Experiment 5B controlled retrain groups
    "cf5b_cyg_2d": ("cyg",),
    "cf5b_cyg_3d": ("cyg",),
    "cf5b_cyg_latest_match": ("cyg",),
}

NO_FUT_MET_GROUPS: frozenset[str] = frozenset(
    {
        "e3a_smap_nofut",
        "e3b_dual_nofut",
        "e3s1_histmet_only",
        "e3s2_histmet_cyg",
    }
)


@dataclass(frozen=True)
class FeatureSchema:
    """Exact channel names and zero-masking rules for hist, future, and static inputs."""

    stage: str
    group: str
    hist_channels: tuple[str, ...]
    fut_channels: tuple[str, ...]
    static_channels: tuple[str, ...]
    active_satellites: tuple[str, ...]
    zeroed_sat_slots: tuple[str, ...]
    fut_met_enabled: bool = False
    rad_mode: str = "ssrd"

    def all_names(self) -> tuple[str, ...]:
        return self.hist_channels + self.fut_channels + self.static_channels

    def zeroed_hist_indices(self) -> tuple[int, ...]:
        """Return hist channel indices belonging to disabled satellite slots (must be zeroed)."""
        zero_names: set[str] = set()
        for sat in self.zeroed_sat_slots:
            zero_names.update(sat_channel_names(sat))
        return tuple(i for i, ch in enumerate(self.hist_channels) if ch in zero_names)

    def zeroed_fut_indices(self) -> tuple[int, ...]:
        """Return fut channel indices belonging to disabled future meteorology slots."""
        if self.fut_met_enabled or not self.fut_channels:
            return ()
        n_time = len(DECODER_TIME_FEATURE_NAMES)
        return tuple(range(len(self.fut_channels) - n_time))


def resolve_feature_schema(
    stage: str,
    group: str,
    rad_mode: str = "ssrd",
    fixed_dual_slots: bool | None = None,
) -> FeatureSchema:
    """Resolve strict, equal-channel feature lists for (stage, group).

    Per v2.2 review revisions:
      - In Stage 2 (`s2`) Exp 3 factorial groups (satellites ⊆ {smap, cyg}) and all Stage 3 (`s3`)
        operational groups, `fixed_dual_slots` defaults to True: both SMAP (5ch) and CYGNSS (5ch)
        slots are always present in fixed order (`smap_*`, `cyg_*`), with disabled slots zeroed out
        after standardization. This gives strictly identical encoder widths & parameter counts
        (Exp 3: 14/7/9 -> 417,409 params; Exp 4: 15/8/12 -> 421,505 params).
      - In Stage 1 (`s1`) and standalone AMSR2 (`g3_amsr2`), `fixed_dual_slots` defaults to False.
      - `rad_mode` enforces a single consistent radiation physical variable (`ssrd` or `ssr`).
    """
    if group not in GROUP_SATELLITES:
        raise ValueError(f"Unknown group: {group!r}")
    if rad_mode not in VALID_RAD_MODES:
        raise ValueError(f"Unknown rad_mode={rad_mode!r}; expected one of {VALID_RAD_MODES}")

    active_sats = GROUP_SATELLITES[group]
    if fixed_dual_slots is None:
        can_use_dual = set(active_sats).issubset(set(DUAL_SLOT_ORDER))
        fixed_dual_slots = (stage in ("s2", "s3")) and can_use_dual

    if fixed_dual_slots:
        if not set(active_sats).issubset(set(DUAL_SLOT_ORDER)):
            raise ValueError(
                f"fixed_dual_slots=True only supports subsets of {DUAL_SLOT_ORDER}, got {active_sats}"
            )
        slot_sats = DUAL_SLOT_ORDER
        zeroed_sats = tuple(s for s in DUAL_SLOT_ORDER if s not in active_sats)
    else:
        slot_sats = active_sats
        zeroed_sats = ()

    sat_chs: list[str] = []
    for sat in slot_sats:
        sat_chs.extend(sat_channel_names(sat))

    met_s2 = MET_S2_FEATURE_NAMES if rad_mode == "ssrd" else MET_S2_FEATURE_NAMES_SSR
    met_s3 = MET_S3_FEATURE_NAMES if rad_mode == "ssrd" else MET_S3_FEATURE_NAMES_SSR

    if stage == "s1":
        hist_chs = tuple(sat_chs)
        fut_chs: tuple[str, ...] = ()
        static_chs = STATIC_FEATURE_NAMES
        fut_met_enabled = False
    elif stage == "s2":
        hist_chs = tuple(sat_chs) + met_s2
        fut_chs = met_s2 + DECODER_TIME_FEATURE_NAMES
        static_chs = STATIC_FEATURE_NAMES
        fut_met_enabled = group not in NO_FUT_MET_GROUPS
    elif stage == "s3":
        hist_chs = tuple(sat_chs) + met_s3
        fut_chs = met_s3 + DECODER_TIME_FEATURE_NAMES
        static_chs = STATIC_FEATURE_NAMES + BG_S3_FEATURE_NAMES
        fut_met_enabled = True
    else:
        raise ValueError(f"Unknown stage: {stage!r}")

    schema = FeatureSchema(
        stage=stage,
        group=group,
        hist_channels=hist_chs,
        fut_channels=fut_chs,
        static_channels=static_chs,
        active_satellites=active_sats,
        zeroed_sat_slots=zeroed_sats,
        fut_met_enabled=fut_met_enabled,
        rad_mode=rad_mode,
    )
    validate_feature_hygiene(schema.all_names())
    return schema


def apply_schema_masks(x_hist, x_fut, schema: FeatureSchema):
    """Explicitly zero disabled satellite hist slots and disabled future meteorology slots.

    Applied identically during train, val, and test AFTER standardization so models receive exact
    0.0 placeholders on all closed slots while retaining identical tensor width and decoder time codes.
    """
    import numpy as np

    h_out = np.array(x_hist, dtype=np.float32, copy=True)
    z_hist = schema.zeroed_hist_indices()
    if z_hist:
        h_out[..., list(z_hist)] = 0.0

    f_out = None
    if x_fut is not None:
        f_out = np.array(x_fut, dtype=np.float32, copy=True)
        z_fut = schema.zeroed_fut_indices()
        if z_fut:
            f_out[..., list(z_fut)] = 0.0
    return h_out, f_out


def validate_feature_hygiene(feature_names: tuple[str, ...] | list[str]) -> None:
    """Contract Test #4: forbid explicit coordinate leakage (lat/lon/row/col)."""
    bad = [f for f in feature_names if f.lower() in FORBIDDEN_FEATURE_NAMES]
    if bad:
        raise AssertionError(f"Forbidden coordinate features detected: {bad}")


def nwp_history_indices(ref, mode):
    """Pairs of (init index, one-based lead), ordered by valid date."""
    if mode in ("fixed", "fixed_old_12z_12_132h"):
        return [(ref - 5, i) for i in range(1, 6)]
    if mode in ("rolling", "rolling_daily_12z_12_36h"):
        return [(i, 1) for i in range(ref - 5, ref)]
    raise ValueError(mode)


class PixelSequenceDataset:
    """One item is (history, future, static, target). Missing labels remain NaN.

    Samples are date-major. Shuffle dates or blocks to reuse the full-field
    encoding cached for the current date. Missing meteorology is replaced by
    climatology after recording missing counts in missing_inputs.
    """

    def __init__(
        self,
        region,
        stage,
        group,
        split,
        rad_mode="ssrd",
        fixed_dual_slots=None,
        *,
        depth="surf",
        hist_len=14,
        max_age_days=7,
        latencies=None,
        scope="B",
        hist_met_mode="fixed",
        swap_rain=False,
        exclude_center_3x3=False,
        common_windows=False,
        isolated=False,
        lead0=False,
        strict_center=False,
        full_box=False,
        mask_missing_nwp=True,
        sub_step_days=1,
        sub_phase=0,
        latest_matched_sparse=False,
    ):
        import numpy as np
        import zarr

        from configs.constants import (
            SMAP_OUTAGE_RANGES,
            STATIC_PHYSICAL_RAW_VARS,
            TRAIN_END,
            ZSCORE_CLIP,
        )
        from configs.paths import stats_region_dir
        from src.data.daily import DATES, open_store
        from src.utils.time_utils import (
            build_common_window_ref_dates,
            build_valid_ref_dates,
            val_isolated_start_date,
        )

        self.region, self.stage, self.group, self.split = region, stage, group, split
        self.schema = resolve_feature_schema(stage, group, rad_mode, fixed_dual_slots)
        if group.startswith("cf5b_"):
            expected = 2 if group.endswith("2d") else 3
            if sub_step_days == 1:
                sub_step_days = expected
            if group.endswith(("2d", "3d")) and sub_step_days != expected:
                raise ValueError("Subsampling interval conflicts with group")
            latest_matched_sparse |= group.endswith("latest_match")
        if not 0 <= sub_phase < sub_step_days or (latest_matched_sparse and sub_step_days == 1):
            raise ValueError("Invalid subsampling phase or interval")
        if sub_step_days > 1 and "cyg" not in self.schema.active_satellites:
            raise ValueError("Subsampling requires CYGNSS")
        self.sub_step_days, self.sub_phase = sub_step_days, sub_phase
        self.latest_matched_sparse = latest_matched_sparse
        self.hist_len, self.age = hist_len, max_age_days
        self.lead0 = lead0 or group.startswith("g0_lead0")
        self.horizon = 7 if stage == "s1" else 10
        self.depth = depth
        self.latencies = dict(latencies or {})
        self.mode, self.swap, self.exclude = hist_met_mode, swap_rain, exclude_center_3x3
        if stage == "s3" and hist_len != 14 or swap_rain and stage != "s3":
            raise ValueError("Stage 3 requires 14 days; rain swap is Stage 3 only")
        if (
            hist_len not in (7, 14, 30)
            or max_age_days not in (7, 14)
            or depth not in ("surf", "shal", "root")
        ):
            raise ValueError("Invalid history, age or depth")
        if any(
            k not in ("smap", "cyg", "amsr2") or not isinstance(v, int) or v < 0
            for k, v in self.latencies.items()
        ):
            raise ValueError("Invalid latency")
        kwargs = dict(
            split=split,
            max_lead=self.horizon,
            exclude_outage_ranges=SMAP_OUTAGE_RANGES,
            min_ref_date=val_isolated_start_date(30 if common_windows else hist_len, max_age_days)
            if isolated and split == "val"
            else None,
        )
        self.ref_dates = (
            build_common_window_ref_dates(**kwargs)
            if common_windows
            else build_valid_ref_dates(hist_len=hist_len, **kwargs)
        )
        self.refs = [(d - DATES[0]).days for d in self.ref_dates]
        self.stats = zarr.open_consolidated(str(stats_region_dir(region) / "train.zarr"), mode="r")
        self.static = open_store(region, "static")
        if (
            self.stats.attrs["fit_end_date"] != TRAIN_END
            or self.static.attrs["fit_end_date"] != TRAIN_END
            or self.stats.attrs["region"] != region
        ):
            raise ValueError("Training statistics mismatch")
        self.land = self.static["canvas_land_mask"][:].astype(bool)
        mask_name = {"A": "regional_land_mask", "B": "valid_land_mask"}[scope]
        self.mask = self.static[mask_name + ("_box" if full_box else "")][:].astype(bool)
        if strict_center:
            self.mask &= self.static["strict_center_mask"][:].astype(bool)
        self.pixels = np.argwhere(self.mask)
        self.static_z = []
        for name in STATIC_PHYSICAL_RAW_VARS:
            params = self.stats[name].attrs
            self.static_z.append(
                np.clip(
                    (self.static[name][:] - params["mean"]) / params["std"],
                    -ZSCORE_CLIP,
                    ZSCORE_CLIP,
                )
            )
        self.targets = open_store(region, "target_daily")
        self.sat = {
            k: open_store(region, k + "_daily")[k + "_sm"] for k in self.schema.active_satellites
        }
        if stage != "s1":
            self.met = open_store(region, "met_era5_daily")
        if stage == "s3":
            self.nwp = open_store(region, "nwp_daily")
            if self.nwp.attrs["rad_mode"] != rad_mode:
                raise ValueError("NWP radiation mismatch")
        self._last = None
        self._stats_cache = {}
        self._nwp_cache = {}
        self.missing_inputs = {}
        self.missing_nwp_by_lead = {}
        self.mask_missing_nwp = mask_missing_nwp

    def __len__(self):
        return len(self.refs) * len(self.pixels)

    def _z(self, name, values, days, clip=True):
        import numpy as np

        from configs.constants import ZSCORE_CLIP
        from src.data.daily import DOY

        if name not in self._stats_cache:
            g = self.stats[name]
            self._stats_cache[name] = g["clim"][:], g["std"][:]
        clim, std = self._stats_cache[name]
        z = (values - clim[DOY[days]]) / std
        return np.clip(z, -ZSCORE_CLIP, ZSCORE_CLIP) if clip else z

    def cache_nwp(self):
        """Read each required initialization slab once, bounded to the current split."""
        if self.stage == "s3" and not self._nwp_cache:
            self._first_init = min(self.refs) - 5
            for key in ("tp", "t2m", "d2m", self.schema.rad_mode):
                self._nwp_cache[key] = self.nwp["nwp_" + key][
                    self._first_init : max(self.refs) + 1, : 5 if self.lead0 else 10
                ]

    def _forecast(self, key, init, lead):
        if key in self._nwp_cache:
            return self._nwp_cache[key][init - self._first_init, lead - 1]
        return self.nwp["nwp_" + key][init, lead - 1]

    def _weather(self, days, pairs=None, swap=False):
        import numpy as np

        from src.data.daily import log_rain

        channels = []
        prefix = "met_" if pairs is None else "nwp_"
        for var in ("log_tp", "t2m", "d2m", self.schema.rad_mode, "log_tp_3x3"):
            if var.endswith("3x3") and self.stage != "s3":
                continue
            rain = var.startswith("log_tp")
            key = "tp" if rain else var
            if pairs is None or swap and rain:
                data = self.met["met_" + key][days[0] : days[-1] + 1]
            else:
                data = np.stack([self._forecast(key, init, lead) for init, lead in pairs])
            if rain:
                data = log_rain(data, var.endswith("3x3"), land=self.land)
            name = prefix + var
            if pairs is None:
                channels.append(self._z(name, data, days))
            else:
                channels.append(
                    np.concatenate(
                        [
                            self._z(f"{name}/lead_{lead}", data[i : i + 1], days[i : i + 1])
                            for i, (_, lead) in enumerate(pairs)
                        ]
                    )
                )
        return np.stack(channels, -1)

    def rain_diagnostics(self, ref):
        """Unmodified forecast errors for the five history days, in mm."""
        import numpy as np

        if self.stage != "s3" or ref < 5:
            raise ValueError("A Stage 3 reference with five preceding days is required")
        pairs = nwp_history_indices(ref, self.mode)
        nwp = np.stack([self._forecast("tp", i, d) for i, d in pairs])
        era = self.met["met_tp"][ref - 4 : ref + 1]
        error = nwp - era
        total = np.abs(error).sum(0)
        mode = "rolling" if self.mode.startswith("rolling") else "fixed"
        edges = self.stats["rain_error_edges_" + mode][:]
        return dict(
            nwp_mm=nwp,
            era5_mm=era,
            abs_error_sum_mm=total,
            signed_error_sum_mm=error.sum(0),
            nwp_rain_err_q=np.where(np.isfinite(total), np.digitize(total, edges), -1),
        )

    def fields(self, ref):
        import numpy as np

        from src.data.daily import DATES
        from src.data.sat_encoding import encode_window_with_latency
        from src.utils.time_utils import doy_sin_cos

        if self._last is not None and self._last[0] == ref:
            return self._last[1]
        shape = self.land.shape
        h = np.arange(ref - self.hist_len + 1, ref + 1)
        f = np.arange(ref + 1, ref + 1 + self.horizon)
        hist = np.zeros((len(h), *shape, len(self.schema.hist_channels)), "f4")
        fut = np.zeros((len(f), *shape, len(self.schema.fut_channels)), "f4")
        for sat, arr in self.sat.items():
            latency = self.latencies.get(sat, 0)
            start = max(0, h[0] - self.age - latency)
            z = self._z(sat + "_sm", arr[start : ref + 1], np.arange(start, ref + 1))
            if sat == "cyg" and self.latest_matched_sparse:
                from src.eval.counterfactual import apply_latest_matched_sparse_hist

                if latency:
                    z[-latency:] = np.nan
                enc = apply_latest_matched_sparse_hist(
                    z,
                    self.land,
                    len(z) - 1,
                    len(h),
                    self.sub_step_days,
                    self.sub_phase - start,
                    self.age,
                    self.exclude,
                )
            else:
                if sat == "cyg" and self.sub_step_days > 1:
                    z[(np.arange(start, ref + 1) - self.sub_phase) % self.sub_step_days != 0] = (
                        np.nan
                    )
                enc = encode_window_with_latency(
                    z, self.land, len(z) - 1, latency, len(h), self.age, self.exclude
                )
            offset = self.schema.hist_channels.index(sat + "_val")
            hist[..., offset : offset + 5] = np.moveaxis(enc, 1, -1)
        static = self.static_z + [np.full(shape, v, "f4") for v in doy_sin_cos(DATES[ref])]
        if self.stage == "s2":
            hist[..., -4:] = self._weather(h)
            if self.schema.fut_met_enabled and not self.lead0:
                fut[..., :4] = self._weather(f)
        elif self.stage == "s3":
            hist[:-5, ..., -5:] = self._weather(h[:-5])
            hist[-5:, ..., -5:] = self._weather(
                h[-5:], nwp_history_indices(ref, self.mode), self.swap
            )
            if not self.lead0:
                fut[..., :5] = self._weather(f, [(ref, i + 1) for i in range(len(f))])
            for layer in ("surf", "shal", "root"):
                key = "era5_sm_" + layer
                static.append(
                    self._z(key, self.targets[key][ref - 5 : ref - 4], np.array([ref - 5]))[0]
                )
        if self.stage != "s1" and not self.lead0:
            for i, d in enumerate(f):
                fut[i, ..., -3:] = ((i + 1) / len(f), *doy_sin_cos(DATES[d]))
        hist, fut = apply_schema_masks(hist, fut, self.schema)
        key = "era5_sm_" + self.depth
        days = np.array([ref]) if self.lead0 else f
        y = self._z(key, self.targets[key][days[0] : days[-1] + 1], days, clip=False)
        inputs = (hist, fut, np.stack(static, -1).astype("f4"))
        self.missing_inputs[ref] = tuple(
            (~np.isfinite(a[..., self.mask, :])).sum(axis=tuple(range(a.ndim - 2))).tolist()
            for a in inputs
        )
        if self.stage == "s3" and not self.lead0:
            missing = ~np.isfinite(fut[..., :5]).all(-1)
            self.missing_nwp_by_lead[ref] = missing[:, self.mask].sum(1).tolist()
            if self.split == "train" and self.mask_missing_nwp:
                y[missing] = np.nan
        for a in inputs:
            np.nan_to_num(a, copy=False, nan=0, posinf=0, neginf=0)
        self._last = (ref, (*inputs, y))
        return self._last[1]

    def __getitem__(self, idx):
        day, pixel = divmod(idx, len(self.pixels))
        r, c = self.pixels[pixel]
        h, f, s, y = self.fields(self.refs[day])
        return h[:, r, c].copy(), f[:, r, c].copy(), s[r, c].copy(), y[:, r, c].copy()


class UNetPatchDataset:
    """32x32 inputs, 16x16 target and finite-label mask. Shuffle for training."""

    def __init__(self, pixels):
        import numpy as np

        from configs.constants import REGIONS, UNET_PATCH_MIN_VALID
        from src.models.unet import sliding_window_tile_coords

        self.pixels = pixels
        shape = REGIONS[pixels.region].roi_shape
        self.tiles = sliding_window_tile_coords(*shape)
        if pixels.split == "train":
            centers = np.lib.stride_tricks.sliding_window_view(pixels.mask[8:-8, 8:-8], (16, 16))
            self.tiles = np.argwhere(centers.mean((-2, -1)) >= UNET_PATCH_MIN_VALID).tolist()

    def __len__(self):
        return len(self.pixels.refs) * len(self.tiles)

    def __getitem__(self, idx):
        import numpy as np

        day, tile = divmod(idx, len(self.tiles))
        r, c = self.tiles[tile]
        h, f, s, y = self.pixels.fields(self.pixels.refs[day])
        blocks = [
            a[:, r : r + 32, c : c + 32].transpose(0, 3, 1, 2).reshape(-1, 32, 32)
            for a in (h, f, s[None])
        ]
        center = np.s_[r + 8 : r + 24, c + 8 : c + 24]
        label = y[(slice(None), *center)].copy()
        return np.concatenate(blocks), label, np.isfinite(label) & self.pixels.mask[center]

    def mosaic(self, predictions):
        import numpy as np

        from configs.constants import REGIONS

        if len(predictions) != len(self.tiles):
            raise ValueError("Expected one prediction per tile")
        shape = REGIONS[self.pixels.region].roi_shape
        total = np.zeros((predictions.shape[1], *shape))
        count = np.zeros(shape)
        for (r, c), p in zip(self.tiles, predictions):
            total[:, r : r + 16, c : c + 16] += p[:, 8:24, 8:24]
            count[r : r + 16, c : c + 16] += 1
        if not count.all():
            raise ValueError("Incomplete tile coverage")
        return (total / count).astype("f4")


def lightgbm_batches(pixels, indices=None, batch_size=4096):
    """Yield bounded (N,F) batches and per-lead target dictionaries."""
    from itertools import islice

    import numpy as np

    iterator = iter(range(len(pixels)) if indices is None else indices)
    while batch := list(islice(iterator, batch_size)):
        rows = [pixels[i] for i in batch]
        features = np.stack([np.concatenate((h.ravel(), f.ravel(), s)) for h, f, s, _ in rows])
        y = np.stack([row[3] for row in rows])
        yield features, {i + int(not pixels.lead0): v for i, v in enumerate(y.T)}
