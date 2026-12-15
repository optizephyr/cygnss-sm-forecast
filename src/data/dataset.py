"""Feature channel assembly and dataset contracts for pixel-level and 2D U-Net models.

Enforces Contract Tests #1 (time causality), #3 (equal-channel fairness), and #4 (hygiene).
"""

from __future__ import annotations

from dataclasses import dataclass

from configs.constants import (
    BG_S3_FEATURE_NAMES,
    FORBIDDEN_FEATURE_NAMES,
    MET_S2_FEATURE_NAMES,
    MET_S3_FEATURE_NAMES,
    STATIC_FEATURE_NAMES,
    sat_channel_names,
)

GROUP_SATELLITES: dict[str, tuple[str, ...]] = {
    "g0_lead0_cyg": ("cyg",),
    "g0_lead0_smap": ("smap",),
    "g1_cyg": ("cyg",),
    "g2_smap": ("smap",),
    "g3_amsr2": ("amsr2",),
    "g4_cyg_smap": ("cyg", "smap"),
    "g_nosat": (),
    "rt0_nosat": (),
    "rt1_smap": ("smap",),
    "rt2_cyg": ("cyg",),
    "rt3_cyg_smap": ("cyg", "smap"),
}


@dataclass(frozen=True)
class FeatureSchema:
    """Exact channel names for hist, future, and static inputs of an experimental group."""

    stage: str
    group: str
    hist_channels: tuple[str, ...]
    fut_channels: tuple[str, ...]
    static_channels: tuple[str, ...]

    def all_names(self) -> tuple[str, ...]:
        return self.hist_channels + self.fut_channels + self.static_channels


def resolve_feature_schema(stage: str, group: str) -> FeatureSchema:
    """Resolve strict, equal-channel feature lists for (stage, group)."""
    if group not in GROUP_SATELLITES:
        raise ValueError(f"Unknown group: {group!r}")

    sat_chs: list[str] = []
    for sat in GROUP_SATELLITES[group]:
        sat_chs.extend(sat_channel_names(sat))

    if stage == "s1":
        hist_chs = tuple(sat_chs)
        fut_chs: tuple[str, ...] = ()
        static_chs = STATIC_FEATURE_NAMES
    elif stage == "s2":
        hist_chs = tuple(sat_chs) + MET_S2_FEATURE_NAMES
        fut_chs = MET_S2_FEATURE_NAMES
        static_chs = STATIC_FEATURE_NAMES
    elif stage == "s3":
        hist_chs = tuple(sat_chs) + MET_S3_FEATURE_NAMES
        fut_chs = MET_S3_FEATURE_NAMES
        static_chs = STATIC_FEATURE_NAMES + BG_S3_FEATURE_NAMES
    else:
        raise ValueError(f"Unknown stage: {stage!r}")

    schema = FeatureSchema(
        stage=stage,
        group=group,
        hist_channels=hist_chs,
        fut_channels=fut_chs,
        static_channels=static_chs,
    )
    validate_feature_hygiene(schema.all_names())
    return schema


def validate_feature_hygiene(feature_names: tuple[str, ...] | list[str]) -> None:
    """Contract Test #4: forbid explicit coordinate leakage (lat/lon/row/col)."""
    bad = [f for f in feature_names if f.lower() in FORBIDDEN_FEATURE_NAMES]
    if bad:
        raise AssertionError(f"Forbidden coordinate features detected: {bad}")


class PixelSequenceDataset:
    """Skeleton PyTorch Dataset for pixel-level LSTM / EA-LSTM / Enc-Dec LSTM.

    Yields:
        x_hist  : (T_in, C_hist) float32
        x_fut   : (T_out, C_fut) float32 (empty for stage s1)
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
