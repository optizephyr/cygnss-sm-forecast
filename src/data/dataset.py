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

NO_FUT_MET_GROUPS: frozenset[str] = frozenset({
    "e3a_smap_nofut",
    "e3b_dual_nofut",
    "e3s1_histmet_only",
    "e3s2_histmet_cyg",
})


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


class PixelSequenceDataset:
    """Skeleton PyTorch Dataset for pixel-level LSTM / EA-LSTM / Enc-Dec models.

    Yields:
        x_hist  : (T_in, C_hist) float32 (disabled sat slots strictly 0.0)
        x_fut   : (T_out, C_fut) float32 (empty for s1; disabled met slots strictly 0.0)
        x_static: (9,) or (12,) float32
        y_target: (T_out,) float32
    """

    def __init__(
        self,
        region: str,
        stage: str,
        group: str,
        split: str,
        rad_mode: str = "ssrd",
        fixed_dual_slots: bool | None = None,
    ) -> None:
        self.region = region
        self.stage = stage
        self.group = group
        self.split = split
        self.schema = resolve_feature_schema(
            stage, group, rad_mode=rad_mode, fixed_dual_slots=fixed_dual_slots
        )

    def __len__(self) -> int:
        raise NotImplementedError("Bind processed Zarr stores after completing data ingestion.")

    def __getitem__(self, idx: int):
        raise NotImplementedError("Bind processed Zarr stores after completing data ingestion.")
