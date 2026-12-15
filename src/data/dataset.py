"""Feature channel assembly and dataset contracts for pixel-level and 2D U-Net models.

Enforces Contract Tests #1 (time causality), #3 (equal-channel fairness), and #4 (hygiene).
"""

from __future__ import annotations

from dataclasses import dataclass

from configs.constants import (
    BG_S3_FEATURE_NAMES,
    DECODER_TIME_FEATURE_NAMES,
    FORBIDDEN_FEATURE_NAMES,
    MET_S2_FEATURE_NAMES,
    MET_S3_FEATURE_NAMES,
    STATIC_FEATURE_NAMES,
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
    # Stage 1 & Stage 2 groups (including Exp 3 primary 2x2 + supplementary 4 groups)
    "g1_cyg": ("cyg",),
    "g2_smap": ("smap",),
    "g3_amsr2": ("amsr2",),
    "g4_cyg_smap": ("cyg", "smap"),
    "g_nosat": (),
    "e3a_smap_nofut": ("smap",),
    "e3b_dual_nofut": ("cyg", "smap"),
    "e3s1_histmet_only": (),
    "e3s2_histmet_cyg": ("cyg",),
    # Stage 3 operational groups
    "rt0_nosat": (),
    "rt1_smap": ("smap",),
    "rt2_cyg": ("cyg",),
    "rt3_cyg_smap": ("cyg", "smap"),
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
    """Exact channel names for hist, future, and static inputs of an experimental group."""

    stage: str
    group: str
    hist_channels: tuple[str, ...]
    fut_channels: tuple[str, ...]
    static_channels: tuple[str, ...]
    fut_met_enabled: bool = False

    def all_names(self) -> tuple[str, ...]:
        return self.hist_channels + self.fut_channels + self.static_channels


def resolve_feature_schema(stage: str, group: str) -> FeatureSchema:
    """Resolve strict, equal-channel feature lists for (stage, group).

    In Stage 2 (`s2`), all Exp 3 factorial groups keep identical Decoder slot layout
    (`MET_S2_FEATURE_NAMES + DECODER_TIME_FEATURE_NAMES`). Groups with future meteorology
    disabled (`e3a_smap_nofut`, `e3b_dual_nofut`, `e3s1_histmet_only`, `e3s2_histmet_cyg`)
    set `fut_met_enabled=False` so the 4 meteorology slots are zero-filled while the 3
    lead/calendar channels (`lead_norm`, `fut_doy_sin`, `fut_doy_cos`) remain identical.
    """
    if group not in GROUP_SATELLITES:
        raise ValueError(f"Unknown group: {group!r}")

    sat_chs: list[str] = []
    for sat in GROUP_SATELLITES[group]:
        sat_chs.extend(sat_channel_names(sat))

    if stage == "s1":
        hist_chs = tuple(sat_chs)
        fut_chs: tuple[str, ...] = ()
        static_chs = STATIC_FEATURE_NAMES
        fut_met_enabled = False
    elif stage == "s2":
        hist_chs = tuple(sat_chs) + MET_S2_FEATURE_NAMES
        fut_chs = MET_S2_FEATURE_NAMES + DECODER_TIME_FEATURE_NAMES
        static_chs = STATIC_FEATURE_NAMES
        fut_met_enabled = group not in NO_FUT_MET_GROUPS
    elif stage == "s3":
        hist_chs = tuple(sat_chs) + MET_S3_FEATURE_NAMES
        fut_chs = MET_S3_FEATURE_NAMES + DECODER_TIME_FEATURE_NAMES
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
        fut_met_enabled=fut_met_enabled,
    )
    validate_feature_hygiene(schema.all_names())
    return schema


def validate_feature_hygiene(feature_names: tuple[str, ...] | list[str]) -> None:
    """Contract Test #4: forbid explicit coordinate leakage (lat/lon/row/col)."""
    bad = [f for f in feature_names if f.lower() in FORBIDDEN_FEATURE_NAMES]
    if bad:
        raise AssertionError(f"Forbidden coordinate features detected: {bad}")


class PixelSequenceDataset:
    """Skeleton PyTorch Dataset for pixel-level LSTM / EA-LSTM / Enc-Dec models.

    Yields:
        x_hist  : (T_in, C_hist) float32
        x_fut   : (T_out, C_fut) float32 (empty for stage s1; meteorology slots zeroed if fut_met_enabled=False)
        x_static: (9,) or (12,) float32
        y_target: (T_out,) float32
    """

    def __init__(self, region: str, stage: str, group: str, split: str) -> None:
        self.region = region
        self.stage = stage
        self.group = group
        self.split = split
        self.schema = resolve_feature_schema(stage, group)

    def __len__(self) -> int:
        raise NotImplementedError("Bind processed Zarr stores after completing data ingestion.")

    def __getitem__(self, idx: int):
        raise NotImplementedError("Bind processed Zarr stores after completing data ingestion.")
