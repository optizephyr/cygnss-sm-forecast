"""Single source of truth for global constants, naming contracts, and schemas.

Strictly follows 《实验规范与变量约定_v2.md》.
"""

from __future__ import annotations

from dataclasses import dataclass

# =========================================================================
# 1. 空间网格与 U-Net 裁切常量
# =========================================================================
CRS_GRID: str = "EPSG:6933"
CRS_WGS84: str = "EPSG:4326"
GRID_NROWS: int = 406
GRID_NCOLS: int = 964
GRID_CELL_M: float = 36032.220840584
GRID_X0_M: float = -17367530.445161499
GRID_Y0_M: float = 7314540.8306385995

UNET_PAD_PX: int = 8
UNET_PATCH_SIZE: int = 32
UNET_CENTER_SIZE: int = 16
UNET_STRIDE: int = 16
UNET_PATCH_MIN_VALID: float = 0.20


@dataclass(frozen=True)
class RegionSpec:
    region_id: str
    roi_lat: tuple[float, float]
    roi_lon: tuple[float, float]
    roi_rows: tuple[int, int]
    roi_cols: tuple[int, int]
    roi_shape: tuple[int, int]
    canvas_rows: tuple[int, int]
    canvas_cols: tuple[int, int]
    canvas_shape: tuple[int, int]


REGIONS: dict[str, RegionSpec] = {
    "r1_us": RegionSpec(
        region_id="r1_us",
        roi_lat=(25.0, 37.5),
        roi_lon=(-123.0, -75.0),
        roi_rows=(79, 118),
        roi_cols=(152, 282),
        roi_shape=(39, 130),
        canvas_rows=(71, 126),
        canvas_cols=(144, 290),
        canvas_shape=(55, 146),
    ),
    "r2_au": RegionSpec(
        region_id="r2_au",
        roi_lat=(-37.5, -11.0),
        roi_lon=(112.0, 155.0),
        roi_rows=(241, 327),
        roi_cols=(781, 898),
        roi_shape=(86, 117),
        canvas_rows=(233, 335),
        canvas_cols=(773, 906),
        canvas_shape=(102, 133),
    ),
    "r3_cn": RegionSpec(
        region_id="r3_cn",
        roi_lat=(18.0, 37.5),
        roi_lon=(102.0, 123.0),
        roi_rows=(79, 141),
        roi_cols=(755, 812),
        roi_shape=(62, 57),
        canvas_rows=(71, 149),
        canvas_cols=(747, 820),
        canvas_shape=(78, 73),
    ),
}

# =========================================================================
# 2. 时间范围、划分与窗口常量
# =========================================================================
DATE_START: str = "2018-08-01"
DATE_END: str = "2026-08-01"
TRAIN_START: str = "2018-08-01"
TRAIN_END: str = "2023-07-31"
VAL_START: str = "2023-08-01"
VAL_END: str = "2024-07-31"
TEST_START: str = "2024-08-01"
TEST_END: str = "2026-08-01"

HIST_LEN: int = 14
HIST_LEN_SWEEP: tuple[int, ...] = (7, 14, 30)
LEADS_S1: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7)
LEADS_S1_REPORT: tuple[int, ...] = (1, 2, 3, 5, 7)
LEADS_S23: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
ERA5_LATENCY_DAYS: int = 5
SMAP_OUTAGE_RANGES: tuple[tuple[str, str], ...] = (
    ("2019-06-19", "2019-07-23"),
    ("2022-08-06", "2022-09-20"),
)

# =========================================================================
# 3. 质控、标准化、分层与统计常量
# =========================================================================
SM_MIN_VALID: float = 0.0
SM_MAX_VALID: float = 0.70
ERA5_ROOT_WEIGHTS: tuple[float, float, float] = (0.07, 0.21, 0.72)

CLIM_WINDOW_DAYS: int = 31
ZSCORE_CLIP: float = 5.0
STD_EPS: float = 1e-6
SAT_MAX_AGE_DAYS: int = 7

LAND_FRAC_MIN: float = 0.50
CYGNSS_VALID_RATE_MIN: float = 0.15
SITE_TEST_VALID_RATE_MIN: float = 0.70
SOIL_TEMP_MIN_C: float = 0.0

DRY_QUANTILE: float = 0.20
WET_QUANTILE: float = 0.80
HEAVY_RAIN_MM: float = 15.0
IRRIG_FRAC_THRESH: float = 0.20
SIG_DELTA_THRESH: float = 0.50

QUANTILES: tuple[float, ...] = (0.05, 0.10, 0.20, 0.50, 0.80, 0.90, 0.95)
BOOTSTRAP_BLOCK_DAYS: int = 14
BOOTSTRAP_N: int = 1000
CI_ALPHA: float = 0.05

SEED_DEFAULT: int = 42
SEEDS_MULTI: tuple[int, ...] = (42, 1024, 2026)

# 物理量级强断言边界（第 5 条单元测试）
PHYSICAL_BOUNDS: dict[str, tuple[float, float]] = {
    "sm": (SM_MIN_VALID, SM_MAX_VALID),
    "tp": (0.0, 500.0),
    "t2m": (220.0, 335.0),
    "d2m": (200.0, 325.0),
    "ssrd": (0.0, 500.0),
}

# =========================================================================
# 4. 特征通道精确名称与严格顺序
# =========================================================================
SAT_PREFIXES: tuple[str, ...] = ("cyg", "smap", "amsr2")
SAT_CHANNEL_SUFFIXES: tuple[str, ...] = (
    "val",
    "mask",
    "age",
    "val_3x3",
    "valid_frac_3x3",
)


def sat_channel_names(sat: str) -> list[str]:
    if sat not in SAT_PREFIXES:
        raise ValueError(f"Unknown satellite prefix: {sat!r}. Expected one of {SAT_PREFIXES}.")
    return [f"{sat}_{suffix}" for suffix in SAT_CHANNEL_SUFFIXES]


STATIC_PHYSICAL_RAW_VARS: tuple[str, ...] = (
    "elev_mean",
    "elev_std",
    "sand",
    "clay",
    "bdod",
    "lai_clim",
    "vod_clim",
)

STATIC_FEATURE_NAMES: tuple[str, ...] = (
    "elev_mean_z",
    "elev_std_z",
    "sand_z",
    "clay_z",
    "bdod_z",
    "lai_clim_z",
    "vod_clim_z",
    "doy_sin",
    "doy_cos",
)

MET_S2_FEATURE_NAMES: tuple[str, ...] = (
    "met_log_tp_z",
    "met_t2m_z",
    "met_d2m_z",
    "met_ssrd_z",
)

MET_S3_FEATURE_NAMES: tuple[str, ...] = (
    "nwp_log_tp_z",
    "nwp_t2m_z",
    "nwp_d2m_z",
    "nwp_ssrd_z",
    "nwp_log_tp_3x3_z",
)

BG_S3_FEATURE_NAMES: tuple[str, ...] = (
    "bg_era5_z_surf",
    "bg_era5_z_shal",
    "bg_era5_z_root",
)

STATIC_META_MASK_VARS: tuple[str, ...] = (
    "valid_land_mask",
    "roi_mask",
    "land_frac",
    "cyg_valid_rate",
    "smm_tau_surf",
    "smm_tau_shal",
    "irrig_frac",
    "elev_std_bin",
    "vod_q_bin",
    "smm_q_bin",
)

FORBIDDEN_FEATURE_NAMES: frozenset[str] = frozenset({"lat", "lon", "row", "col"})

# =========================================================================
# 5. 存储压缩、训练默认超参、实验枚举与切片键值
# =========================================================================
ZARR_CODEC_CNAME: str = "zstd"
ZARR_CODEC_CLEVEL: int = 3
ZARR_TIME_CHUNK: int = 32

TRAIN_LR: float = 1e-3
TRAIN_WEIGHT_DECAY: float = 1e-4
TRAIN_GRAD_CLIP_NORM: float = 1.0
TRAIN_EARLY_STOP_PATIENCE: int = 10
TRAIN_BATCH_SIZE: int = 2048
TRAIN_MAX_SAMPLES_PER_EPOCH: int = 500_000

VALID_EXPS: tuple[str, ...] = ("e1", "e2", "e3", "e4", "e5")
VALID_STAGES: tuple[str, ...] = ("s1", "s2", "s3")
VALID_GROUPS_S12: tuple[str, ...] = (
    "g0_lead0_cyg",
    "g0_lead0_smap",
    "g1_cyg",
    "g2_smap",
    "g3_amsr2",
    "g4_cyg_smap",
    "g_nosat",
)
VALID_GROUPS_S3: tuple[str, ...] = (
    "rt0_nosat",
    "rt1_smap",
    "rt2_cyg",
    "rt3_cyg_smap",
)
VALID_GROUPS: tuple[str, ...] = VALID_GROUPS_S12 + VALID_GROUPS_S3
VALID_TARGETS: tuple[str, ...] = ("era5", "smapl4")
VALID_DEPTHS: tuple[str, ...] = ("surf", "shal", "root")
VALID_OBJS: tuple[str, ...] = ("dy", "y", "y0")
VALID_MODELS: tuple[str, ...] = (
    "lgbm",
    "lstm",
    "encdec_lstm",
    "unet",
    "ealstm",
    "ealstm_q",
    "grud",
)

SLICE_KEYS: dict[str, tuple[str, ...]] = {
    "all": ("all",),
    "smap_age": ("age_0", "age_1", "age_ge2_cyg0"),
    "post_storm": ("rain48h_gt15", "non_storm"),
    "delta_mag": ("top20_jump", "bot80_calm"),
    "smm_q": ("q1_short", "q2", "q3", "q4_long"),
    "vod_q": ("q1_low", "q2", "q3", "q4_high"),
    "elev_std_bin": ("flat", "hilly", "mountain"),
    "irrig": ("irrig_gt20", "rainfed"),
    "nwp_rain_err_q": ("q1_small", "q2", "q3", "q4_large"),
    "cf_mode": ("cf0_orig", "cf1_smap_freq", "cf2_no_age", "cf3_shuffle"),
}

METRICS_GRID_COLUMNS: tuple[str, ...] = (
    "run_id", "region", "exp", "stage", "group", "target", "depth", "obj",
    "model", "seed", "lead", "slice_type", "slice_val", "metric", "value",
    "n_dates", "n_pixels",
)

METRICS_SITE_COLUMNS: tuple[str, ...] = (
    "run_id", "region", "exp", "stage", "group", "depth", "obj", "model",
    "seed", "network", "station_id", "roi_r", "roi_c", "lead", "slice_type",
    "slice_val", "acc", "spearman", "r_delta", "dir_hit_all", "dir_hit_sig",
    "ubrmse", "roc_auc_dry", "csi_dry", "n_valid_days",
)

PAIRWISE_SIG_COLUMNS: tuple[str, ...] = (
    "region", "exp", "stage", "depth", "obj", "model", "lead", "slice_type",
    "slice_val", "group_a", "group_b", "metric", "diff_a_minus_b", "ci_lo",
    "ci_hi", "p_value", "significant_05", "test_method",
)


def build_run_id(
    region: str,
    exp: str,
    stage: str,
    group: str,
    target: str,
    depth: str,
    obj: str,
    model: str,
    seed: int = SEED_DEFAULT,
) -> str:
    """Build canonical run_id: {region}__{exp}__{stage}__{group}__{target}_{depth}__{obj}__{model}__s{seed}."""
    if region not in REGIONS:
        raise ValueError(f"Invalid region: {region!r}")
    if exp not in VALID_EXPS:
        raise ValueError(f"Invalid exp: {exp!r}")
    if stage not in VALID_STAGES:
        raise ValueError(f"Invalid stage: {stage!r}")
    if group not in VALID_GROUPS:
        raise ValueError(f"Invalid group: {group!r}")
    if target not in VALID_TARGETS:
        raise ValueError(f"Invalid target: {target!r}")
    if depth not in VALID_DEPTHS:
        raise ValueError(f"Invalid depth: {depth!r}")
    if obj not in VALID_OBJS:
        raise ValueError(f"Invalid obj: {obj!r}")
    if model not in VALID_MODELS:
        raise ValueError(f"Invalid model: {model!r}")
    return f"{region}__{exp}__{stage}__{group}__{target}_{depth}__{obj}__{model}__s{seed}"


def parse_run_id(run_id: str) -> dict[str, str | int]:
    """Parse canonical run_id back into structured fields."""
    parts = run_id.split("__")
    if len(parts) != 8 or not parts[7].startswith("s"):
        raise ValueError(f"Malformed run_id: {run_id!r}")
    target, depth = parts[4].split("_", maxsplit=1)
    return {
        "region": parts[0],
        "exp": parts[1],
        "stage": parts[2],
        "group": parts[3],
        "target": target,
        "depth": depth,
        "obj": parts[5],
        "model": parts[6],
        "seed": int(parts[7][1:]),
    }
