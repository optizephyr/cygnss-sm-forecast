"""Single source of truth for global constants, naming contracts, and schemas.

Strictly follows 《实验规范与变量约定_v2.md》（v2.3 最终冻结版）.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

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
UNET_BASE_CH: int = 16  # Strictly < 400k params across all S1/S3 groups (243.7k - 271.6k)
UNET_PATCH_MIN_VALID: float = 0.20


@dataclass(frozen=True)
class RegionSpec:
    region_id: str
    roi_lat: tuple[float, float]
    roi_lon: tuple[float, float]
    roi_rows: tuple[int, int]
    roi_cols: tuple[int, int]
    roi_shape: tuple[int, int]
    strict_center_rows: tuple[int, int]
    strict_center_cols: tuple[int, int]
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
        strict_center_rows=(79, 117),
        strict_center_cols=(153, 281),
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
        strict_center_rows=(242, 327),
        strict_center_cols=(782, 897),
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
        strict_center_rows=(79, 140),
        strict_center_cols=(755, 811),
        canvas_rows=(71, 149),
        canvas_cols=(747, 820),
        canvas_shape=(78, 73),
    ),
}

# =========================================================================
# 2. 时间范围、划分、延迟与窗口常量
# =========================================================================
DATE_START: str = "2018-08-01"
DATE_END: str = "2026-08-01"
TRAIN_START: str = "2018-08-01"
TRAIN_END: str = "2023-07-31"
VAL_START: str = "2023-08-01"
VAL_END: str = "2024-07-31"
TEST_START: str = "2024-08-01"
TEST_END: str = "2026-08-01"

# CYGNSS L3 v3.2 SMAP calibration period ends 2023-11-15 (107d overlap with VAL, 0d with TEST)
CYGNSS_CALIB_END: str = "2023-11-15"
VAL_ISOLATED_START_BY_HIST: dict[int, str] = {
    7: "2023-11-29",
    14: "2023-12-06",
    30: "2023-12-22",
}
VAL_ISOLATED_START_TABLE: dict[tuple[int, int], str] = {
    (7, 7): "2023-11-29",
    (14, 7): "2023-12-06",
    (30, 7): "2023-12-22",
    (7, 14): "2023-12-06",
    (14, 14): "2023-12-13",
    (30, 14): "2023-12-29",
}
VAL_ISOLATED_UNIFIED_START: str = "2023-12-22"
VAL_ISOLATED_START_HIST30_AGE14: str = "2023-12-29"

HIST_LEN: int = 14
HIST_LEN_SWEEP: tuple[int, ...] = (7, 14, 30)
LEADS_S1: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7)
LEADS_S1_REPORT: tuple[int, ...] = (1, 2, 3, 5, 7)
LEADS_S23: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)

ERA5_LATENCY_DAYS: int = 5
NWP_INIT_UTC_HOUR: int = 12  # Prior-day 12:00 UTC cycle available before (t_0 + 1) 00:00 UTC release
NWP_FUT_MAX_STEP_H: int = 252  # Covers full 10 UTC days [t_0+1 .. t_0+10] from t_0 12:00 UTC
NWP_HIST_MAX_STEP_H: int = 132  # Covers [t_0-4 .. t_0] from (t_0-5) 12:00 UTC
LATENCY_GRID_CYGNSS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7)
LATENCY_GRID_SMAP: tuple[int, ...] = (0, 1, 2)

SMAP_OUTAGE_RANGES: tuple[tuple[str, str], ...] = (
    ("2019-06-19", "2019-07-23"),
    ("2022-08-06", "2022-09-20"),
)

# =========================================================================
# 3. 质控、标准化、事件规则与统计推断常量
# =========================================================================
SM_MIN_VALID: float = 0.0
SM_MAX_VALID: float = 0.70
SM_MAX_VALID_SAT: float = 0.70
SM_MAX_VALID_ERA5: float = 0.80  # Engineering bound slightly above H-TESSEL organic-soil porosity (0.766)
SM_MAX_VALID_SMAPL4: float = 1.0  # Engineering bound preserving native SPL4SMGP v8 outputs >0.90 (up to ~0.932 observed; >0.90 flagged for sensitivity check)
ERA5_ROOT_WEIGHTS: tuple[float, float, float] = (0.07, 0.21, 0.72)

PREPROCESS_SCHEMA_VERSION: str = "v2.2_gee_audited"
GEE_NODATA_VALUE: float = -9999.0
GEE_EXPECTED_YEAR_CHUNKS: int = 8
STATIC_GEE_LEGACY_REQUIRED_BANDS: tuple[str, ...] = (
    "elev_mean",
    "elev_std",
    "sand",
    "clay",
    "bdod",
    "lai_clim",
    "land_frac",
)
STATIC_GEE_REQUIRED_BANDS: tuple[str, ...] = STATIC_GEE_LEGACY_REQUIRED_BANDS + (
    "lake_cover",
    "glacier_mask",
    "era5_valid_frac",
    "st4_train_max",
)
STATIC_GEE_OPTIONAL_BANDS: tuple[str, ...] = (
    "vod_clim",
    "irrig_frac",
    "cropland_frac",
)

CLIM_WINDOW_DAYS: int = 31
CLIM_MIN_VALID_SAMPLES: int = 3
ZSCORE_CLIP: float = 5.0
STD_EPS: float = 1e-6
SAT_MAX_AGE_DAYS: int = 7

LAND_FRAC_MIN: float = 0.50
CYGNSS_VALID_RATE_MIN: float = 0.15
CYGNSS_TRAIN_MIN_RAW_DAYS: int = 274  # ceil(0.15 * 1,826 training calendar days, raw QC-valid obs only)
SITE_DAILY_MIN_HOURS: int = 18
SITE_MIN_TRAIN_DAYS_PER_YEAR: int = 180  # Independent annual coverage criterion
SITE_MIN_TRAIN_YEARS: int = 3
SITE_TEST_VALID_RATE_MIN: float = 0.70
SITE_MIN_PAIRED_DAYS: int = 180
SOIL_TEMP_MIN_C: float = 0.0

DRY_QUANTILE: float = 0.20
WET_QUANTILE: float = 0.80
HEAVY_RAIN_MM: float = 15.0
DRYDOWN_MAX_FUT_RAIN_MM: float = 2.0
IRRIG_FRAC_THRESH: float = 0.20
CROPLAND_FRAC_MIN: float = 0.50
SIG_DELTA_THRESH: float = 0.50  # Standardized anomaly tendency threshold (sigma)

EVENT_MIN_CONSEC_DAYS: int = 2
EVENT_MAX_MERGE_GAP_DAYS: int = 1
EVENT_ONSET_TOL_DAYS: int = 1
EVENT_FULL_TOL_MAX_LEAD_10D: int = 7  # Day 2..8 true onsets -> max 7d ahead of release (t0+1)
EVENT_FULL_TOL_MAX_LEAD_7D: int = 4   # Day 2..5 true onsets -> max 4d ahead of release (t0+1)
GRID_SLICE_MIN_VALID_DAYS: int = 30
GRID_SLICE_MIN_VALID_PIXELS: int = 50
EVENT_MIN_POS_NEG_SAMPLES: int = 10

QUANTILES: tuple[float, ...] = (0.05, 0.10, 0.20, 0.50, 0.80, 0.90, 0.95)
BOOTSTRAP_BLOCK_DAYS: int = 14
BOOTSTRAP_BLOCK_DAYS_ROOT: int = 28
BOOTSTRAP_N: int = 1000
BOOTSTRAP_N_FINAL: int = 10_000  # Final confirmatory analysis (~125 tail draws at 1.25% tail)
BOOTSTRAP_MIN_VALID_FRAC: float = 0.95  # Quality warning line (paired with worst-case tail-risk check)
CI_ALPHA: float = 0.05
CONFIRMATORY_ALPHA_FWER: float = 0.05
CONFIRMATORY_N_SEQUENCES: int = 4
CONFIRMATORY_ONE_SIDED_ALPHA: float = 0.0125  # 98.75% one-sided lower bound = 97.5% two-sided CI lower end
PRACTICAL_MAE_DELTA_M3M3: float = 0.002

SEED_DEFAULT: int = 42
SEEDS_MULTI: tuple[int, ...] = (42, 1024, 2026)

# 物理量级强断言边界（第 5 条单元测试）
PHYSICAL_BOUNDS: dict[str, tuple[float, float]] = {
    "sm": (SM_MIN_VALID, SM_MAX_VALID),
    "sm_sat": (SM_MIN_VALID, SM_MAX_VALID_SAT),
    "sm_era5": (SM_MIN_VALID, SM_MAX_VALID_ERA5),
    "sm_smapl4": (SM_MIN_VALID, SM_MAX_VALID_SMAPL4),
    "tp": (0.0, 1000.0),  # Engineering ceiling accommodating extreme tropical cyclone rainfall (native 8yr max 618 mm/d; 36km upper bound 587 mm/d)
    "tp_nwp": (0.0, 1500.0),  # Engineering ceiling for NOAA/GFS0P25 canvas including offshore tropical cyclone ocean cells (r2_au ocean max 1209.94 mm/d; land <1000)
    "t2m": (220.0, 335.0),
    "d2m": (200.0, 325.0),
    "ssrd": (0.0, 500.0),
    "ssr": (0.0, 500.0),
    "elev_mean": (-500.0, 9000.0),
    "elev_std": (0.0, 3000.0),
    "sand": (0.0, 100.0),
    "clay": (0.0, 100.0),
    "bdod": (0.0, 3.0),
    "lai_clim": (0.0, 12.0),
    "land_frac": (0.0, 1.0),
    "lake_cover": (0.0, 1.0),
    "glacier_mask": (0.0, 1.0),
    "era5_valid_frac": (0.0, 1.0),
    "st4_train_max": (200.0, 340.0),
}

# =========================================================================
# 4. 特征通道精确名称与严格顺序
# =========================================================================
SAT_PREFIXES: tuple[str, ...] = ("cyg", "smap", "amsr2")
DUAL_SLOT_ORDER: tuple[str, ...] = ("smap", "cyg")  # Fixed slot order for Exp 3/4 equal-width models
SAT_CHANNEL_SUFFIXES: tuple[str, ...] = (
    "val",
    "mask",
    "age",
    "val_3x3",
    "valid_frac_3x3",
)
VALID_RAD_MODES: tuple[str, ...] = ("ssrd", "ssr")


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

MET_S2_FEATURE_NAMES_SSR: tuple[str, ...] = (
    "met_log_tp_z",
    "met_t2m_z",
    "met_d2m_z",
    "met_ssr_z",
)

MET_S3_FEATURE_NAMES: tuple[str, ...] = (
    "nwp_log_tp_z",
    "nwp_t2m_z",
    "nwp_d2m_z",
    "nwp_ssrd_z",
    "nwp_log_tp_3x3_z",
)

MET_S3_FEATURE_NAMES_SSR: tuple[str, ...] = (
    "nwp_log_tp_z",
    "nwp_t2m_z",
    "nwp_d2m_z",
    "nwp_ssr_z",
    "nwp_log_tp_3x3_z",
)

DECODER_TIME_FEATURE_NAMES: tuple[str, ...] = (
    "lead_norm",
    "fut_doy_sin",
    "fut_doy_cos",
)

BG_S3_FEATURE_NAMES: tuple[str, ...] = (
    "bg_era5_z_surf",
    "bg_era5_z_shal",
    "bg_era5_z_root",
)

STATIC_META_MASK_VARS: tuple[str, ...] = (
    "regional_land_mask",
    "valid_land_mask",
    "strict_center_mask",
    "roi_mask",
    "land_frac",
    "cyg_valid_rate",
    "smm_tau_surf",
    "smm_tau_shal",
    "irrig_frac",
    "cropland_frac",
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
VALID_GROUPS_BASELINES: tuple[str, ...] = (
    "b0_clim",
    "b1_persist_anom",
    "b1_persist_phys",
    "b2_lin_decay",
    "b2_ar1",
    "b3_latest_cyg",
    "b3_latest_smap",
    "g0_lead0_cyg",
    "g0_lead0_smap",
    "g0_lead0_amsr2",
    "g0_lead0_dual",
)
VALID_GROUPS_S12: tuple[str, ...] = (
    "g1_cyg",
    "g2_smap",
    "g3_amsr2",
    "g4_cyg_smap",
    "g_nosat",
    "e3a_smap_nofut",
    "e3b_dual_nofut",
    "e3s1_histmet_only",
    "e3s2_histmet_cyg",
)
VALID_GROUPS_S3: tuple[str, ...] = (
    "rt0_nosat",
    "rt1_smap",
    "rt2_cyg",
    "rt3_cyg_smap",
)
VALID_GROUPS_CF5B: tuple[str, ...] = (
    "cf5b_cyg_2d",
    "cf5b_cyg_3d",
    "cf5b_cyg_latest_match",
)
VALID_GROUPS: tuple[str, ...] = (
    VALID_GROUPS_BASELINES + VALID_GROUPS_S12 + VALID_GROUPS_S3 + VALID_GROUPS_CF5B
)

VALID_TARGETS: tuple[str, ...] = ("era5", "smapl4")
VALID_DEPTHS: tuple[str, ...] = ("surf", "shal", "root")
VALID_TARGET_DEPTHS: dict[str, tuple[str, ...]] = {
    "era5": ("surf", "shal", "root"),
    "smapl4": ("surf", "root"),  # SPL4SMGP v8 has sm_surface, sm_rootzone, sm_profile; no 7-28 cm shallow layer
}
VALID_OBJS: tuple[str, ...] = ("y", "dy", "dy_phys", "y0")
VALID_MODELS: tuple[str, ...] = (
    "baseline",
    "lgbm",
    "lstm",
    "encdec_lstm",
    "unet",
    "ealstm",
    "ealstm_q",
    "encdec_ealstm",
    "encdec_ealstm_q",
    "grud",
)

SLICE_KEYS: dict[str, tuple[str, ...]] = {
    "all": ("all",),
    "eval_scope": ("regional_all", "cyg_valid_common", "both_valid_today", "strict_center"),
    "smap_age": ("age_0_cyg0", "age_1_cyg0", "age_ge2_cyg0"),
    "post_storm": ("rain48h_max_gt15", "rain48h_drydown_diag", "non_storm"),
    "delta_mag": ("top20_phys_jump", "bot80_phys_calm", "top20_anom_jump", "bot80_anom_calm"),
    "smm_q": ("q1_short", "q2", "q3", "q4_long"),
    "vod_q": ("q1_low", "q2", "q3", "q4_high"),
    "elev_std_bin": ("flat", "hilly", "mountain"),
    "irrig_crop": ("crop_irrig_gt20", "crop_irrig_le20"),
    "nwp_rain_err_q": ("q1_small", "q2", "q3", "q4_large"),
    "nwp_precip_diag": ("hist_nwp_precip", "hist_era5_precip_swap"),
    "cf_mode": ("cf0_orig", "cf1_smap_freq", "cf2_no_age", "cf3_shuffle"),
    "cf_retrain_mode": ("orig", "sub_2d", "sub_3d", "latest_matched_sparse"),
}

METRICS_GRID_COLUMNS: tuple[str, ...] = (
    "run_id", "cfg_sha256", "region", "exp", "stage", "group", "eval_ref",
    "depth", "obj", "model", "seed", "variant", "latency_pair",
    "hist_met_mode", "val_mode", "lead", "slice_type", "slice_val",
    "metric", "value", "n_dates", "n_pixels",
)

METRICS_SITE_COLUMNS: tuple[str, ...] = (
    "run_id", "cfg_sha256", "region", "exp", "stage", "group", "site_ref_mode",
    "depth", "obj", "model", "seed", "network", "station_id",
    "root_depth_class", "roi_r", "roi_c", "lead", "slice_type", "slice_val",
    "acc", "spearman", "mae_state", "mae_phys_delta", "r_delta",
    "dir_hit_phys_sig", "kge", "ubrmse", "roc_auc_dry", "csi_dry", "tpr_dry",
    "n_valid_days",
)

METRICS_PIXEL_SITE_COLUMNS: tuple[str, ...] = (
    "run_id", "cfg_sha256", "region", "exp", "stage", "group", "site_ref_mode",
    "depth", "obj", "model", "seed", "variant", "latency_pair",
    "hist_met_mode", "val_mode", "network", "pixel_site_id",
    "root_depth_class", "roi_r", "roi_c", "n_stations_in_pixel", "lead",
    "slice_type", "slice_val", "acc", "spearman", "mae_state",
    "mae_phys_delta", "r_delta", "dir_hit_phys_sig", "kge", "ubrmse",
    "roc_auc_dry", "csi_dry", "tpr_dry", "n_valid_days",
)

PAIRWISE_SIG_COLUMNS: tuple[str, ...] = (
    "region", "exp", "stage", "eval_ref", "depth", "obj", "model",
    "latency_pair", "hist_met_mode", "variant", "lead", "slice_type",
    "slice_val", "group_a", "group_b", "run_id_a", "run_id_b",
    "run_id_c", "run_id_d", "diff_direction", "metric", "diff_value",
    "ci_lo", "ci_hi", "p_value", "p_fdr", "significant_two_sided",
    "improved_above_zero", "improved_above_delta", "degraded_below_zero",
    "below_delta_upper", "equivalent_within_delta", "test_method",
)


def compute_config_sha256(config_payload: dict[str, Any]) -> str:
    """Compute canonical 64-char SHA-256 hex digest of a resolved run configuration."""
    canonical = json.dumps(config_payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_run_dir_name(run_id: str, cfg_sha256: str | None = None) -> str:
    """Return directory name `{run_id}__cfg{sha[:8]}` when cfg_sha256 is provided."""
    if not cfg_sha256:
        return run_id
    return f"{run_id}__cfg{cfg_sha256[:8]}"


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
    if depth not in VALID_TARGET_DEPTHS[target]:
        raise ValueError(
            f"Unsupported (target={target!r}, depth={depth!r}); "
            f"allowed depths for {target!r}: {VALID_TARGET_DEPTHS[target]}"
        )
    if obj not in VALID_OBJS:
        raise ValueError(f"Invalid obj: {obj!r}")
    if model not in VALID_MODELS:
        raise ValueError(f"Invalid model: {model!r}")
    return f"{region}__{exp}__{stage}__{group}__{target}_{depth}__{obj}__{model}__s{seed}"


def parse_run_id(run_id: str) -> dict[str, str | int | None]:
    """Parse canonical run_id (optionally suffixed with `__cfg{8hex}`) back into structured fields."""
    parts = run_id.split("__")
    cfg_prefix: str | None = None
    if len(parts) == 9 and parts[8].startswith("cfg"):
        cfg_prefix = parts[8][3:]
        parts = parts[:8]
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
        "cfg_prefix": cfg_prefix,
    }
