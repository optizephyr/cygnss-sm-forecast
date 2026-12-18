"""Standardized training, validation, invariance checks, and prediction persistence.

Writes artifacts under `outputs/runs/{run_id}__cfg{sha[:8]}/`:
  - config_resolved.yaml (contains full 64-char `cfg_sha256` digest)
  - model.pt / model_isolated.pt / model_lgbm.pkl
  - train_log.csv
  - preds_val.zarr (and preds_test.zarr only when test split is explicitly unlocked)
  - run_summary.json
"""

from __future__ import annotations

import csv
import json
import pickle
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from configs.constants import (
    HIST_LEN,
    QUANTILES,
    REGIONS,
    SAT_MAX_AGE_DAYS,
    SEED_DEFAULT,
    TRAIN_BATCH_SIZE,
    TRAIN_EARLY_STOP_PATIENCE,
    TRAIN_GRAD_CLIP_NORM,
    TRAIN_LR,
    TRAIN_MAX_SAMPLES_PER_EPOCH,
    TRAIN_WEIGHT_DECAY,
    UNET_PAD_PX,
    build_run_dir_name,
    compute_config_sha256,
)
from configs.paths import run_dir
from src.data.dataset import FeatureSchema, PixelSequenceDataset, apply_schema_masks
from src.utils.io_zarr import open_zarr_group, write_zarr_array
from src.utils.seed import set_seed


@dataclass
class TrainConfig:
    run_id: str
    lr: float = TRAIN_LR
    weight_decay: float = TRAIN_WEIGHT_DECAY
    grad_clip_norm: float = TRAIN_GRAD_CLIP_NORM
    patience: int = TRAIN_EARLY_STOP_PATIENCE
    batch_size: int = TRAIN_BATCH_SIZE
    max_samples_per_epoch: int = TRAIN_MAX_SAMPLES_PER_EPOCH
    max_epochs: int = 80
    seed: int = SEED_DEFAULT
    # Experiment variant disambiguators (folded into full SHA-256 config digest)
    hist_len: int = HIST_LEN
    max_age_days: int = SAT_MAX_AGE_DAYS
    latency_cyg: int = 0
    latency_smap: int = 0
    hist_met_mode: str = "reanalysis"
    val_mode: str = "full"
    rad_mode: str = "ssrd"
    sub_step_days: int = 1
    sub_phase: int = 0
    latest_matched_sparse: bool = False
    common_windows: bool = False
    full_box: bool = False
    strict_center: bool = False
    exclude_center_3x3: bool = False
    variant: str = "default"


def dataset_options(cfg, stage, depth, scope, lead0=False):
    latencies = {}
    if cfg.latency_cyg > 0:
        latencies["cyg"] = cfg.latency_cyg
    if cfg.latency_smap > 0:
        latencies["smap"] = cfg.latency_smap

    return dict(
        common_windows=cfg.common_windows,
        full_box=cfg.full_box,
        strict_center=cfg.strict_center,
        exclude_center_3x3=cfg.exclude_center_3x3,
        sub_step_days=cfg.sub_step_days,
        sub_phase=cfg.sub_phase,
        latest_matched_sparse=cfg.latest_matched_sparse,
        rad_mode=cfg.rad_mode,
        depth=depth,
        hist_len=cfg.hist_len,
        max_age_days=cfg.max_age_days,
        latencies=latencies or None,
        scope=scope,
        hist_met_mode=cfg.hist_met_mode
        if stage == "s3" and cfg.hist_met_mode != "reanalysis"
        else "fixed",
        lead0=lead0,
    )


def _dump_config_text(payload: dict[str, Any]) -> str:
    try:
        import yaml

        return yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    except ImportError:
        return json.dumps(payload, indent=2, ensure_ascii=False)


def _load_config_text(text: str) -> dict[str, Any]:
    try:
        import yaml

        loaded = yaml.safe_load(text)
        return loaded if isinstance(loaded, dict) else {}
    except ImportError:
        loaded = json.loads(text)
        return loaded if isinstance(loaded, dict) else {}


def prepare_run_dir(
    cfg: TrainConfig,
    extra_meta: dict[str, Any] | None = None,
    base_runs_dir: Path | None = None,
) -> tuple[Path, str]:
    """Create collision-safe run directory, fix random seed, and persist resolved config + full SHA-256.

    Refuses to overwrite an existing directory whose recorded full 64-char `cfg_sha256` differs.
    Returns `(run_directory_path, full_cfg_sha256)`.
    """
    set_seed(cfg.seed)
    payload = asdict(cfg)
    if extra_meta:
        payload.update(extra_meta)
    payload.pop("cfg_sha256", None)

    cfg_sha256 = compute_config_sha256(payload)
    dir_name = build_run_dir_name(cfg.run_id, cfg_sha256)
    out = (base_runs_dir / dir_name) if base_runs_dir is not None else run_dir(dir_name)
    cfg_path = out / "config_resolved.yaml"

    if cfg_path.is_file():
        existing = _load_config_text(cfg_path.read_text(encoding="utf-8"))
        existing_sha = existing.get("cfg_sha256")
        if existing_sha is not None and existing_sha != cfg_sha256:
            raise FileExistsError(
                f"Config SHA-256 collision / mismatch in {out}: "
                f"existing={existing_sha} vs new={cfg_sha256}. Refusing to overwrite."
            )

    out.mkdir(parents=True, exist_ok=True)
    to_write = dict(payload)
    to_write["cfg_sha256"] = cfg_sha256
    cfg_path.write_text(_dump_config_text(to_write), encoding="utf-8")
    return out, cfg_sha256


def _equal_lead_mean(loss, valid):
    """Average over observed labels within each lead, then over represented leads."""
    count = valid.sum(dim=0)
    if not count.any():
        raise ValueError("Batch has no valid targets")
    return (loss.masked_fill(~valid, 0).sum(dim=0) / count.clamp_min(1))[count > 0].mean()


def masked_l1_loss(pred, target):
    """Pixel batches (B,T); mask before computing errors to avoid NaN gradients."""
    import torch

    valid = torch.isfinite(target)
    return _equal_lead_mean((pred - target.masked_fill(~valid, 0)).abs(), valid)


def pinball_loss(pred_q, target, quantiles: tuple[float, ...] = QUANTILES):
    """Multi-quantile Pinball loss for probabilistic head (`pred_q: (B, T, Q)`)."""
    import torch

    q = torch.tensor(quantiles, dtype=pred_q.dtype, device=pred_q.device).view(1, 1, -1)
    valid = torch.isfinite(target)
    err = target.masked_fill(~valid, 0).unsqueeze(-1) - pred_q
    return _equal_lead_mean(torch.maximum(q * err, (q - 1.0) * err).mean(-1), valid)


def count_trainable_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_torch_model(
    model_name: str,
    schema: FeatureSchema,
    t_out: int,
    *,
    hidden_size: int = 128,
    dropout: float = 0.2,
    lead0: bool = False,
):
    """Instantiate a frozen-contract PyTorch model matching (model_name, schema, t_out)."""
    c_hist = len(schema.hist_channels)
    c_fut = len(schema.fut_channels)
    c_static = len(schema.static_channels)

    if model_name == "lstm":
        from src.models.lstm import DirectLSTM

        return DirectLSTM(
            c_hist=c_hist,
            c_static=c_static,
            t_out=1 if lead0 else t_out,
            hidden_size=hidden_size,
            dropout=dropout,
        )
    if model_name == "encdec_lstm":
        from src.models.lstm import EncDecLSTM

        return EncDecLSTM(
            lead0=lead0,
            c_hist=c_hist,
            c_fut=c_fut,
            c_static=c_static,
            hidden_size=hidden_size,
            dropout=dropout,
        )
    if model_name in ("ealstm", "ealstm_q"):
        from src.models.ealstm import EALSTMForecaster

        return EALSTMForecaster(
            c_hist=c_hist,
            c_static=c_static,
            t_out=1 if lead0 else t_out,
            hidden_size=hidden_size,
            dropout=dropout,
            probabilistic=model_name.endswith("_q"),
        )
    if model_name in ("encdec_ealstm", "encdec_ealstm_q"):
        from src.models.ealstm import EncDecEALSTMForecaster

        return EncDecEALSTMForecaster(
            lead0=lead0,
            c_hist=c_hist,
            c_fut=c_fut,
            c_static=c_static,
            hidden_size=hidden_size,
            dropout=dropout,
            probabilistic=model_name.endswith("_q"),
        )
    raise ValueError(f"Unsupported torch pixel model: {model_name!r}")


def assert_model_param_contract(
    model_name: str,
    schema: FeatureSchema,
    n_params: int,
    *,
    lead0: bool = False,
) -> None:
    """Enforce exact frozen parameter counts from 《实验规范与变量约定_v2.md》."""
    if lead0:
        return
    if model_name == "lstm" and schema.stage == "s1":
        if len(schema.hist_channels) == 5 and len(schema.static_channels) == 9:
            assert n_params == 206_727, f"Expected 206,727 params, got {n_params}"
        elif len(schema.hist_channels) == 10 and len(schema.static_channels) == 9:
            assert n_params == 209_287, f"Expected 209,287 params, got {n_params}"
    elif model_name == "encdec_lstm" and schema.stage == "s2":
        if (
            len(schema.hist_channels) == 14
            and len(schema.fut_channels) == 7
            and len(schema.static_channels) == 9
        ):
            assert n_params == 417_409, f"Expected 417,409 params, got {n_params}"
    elif model_name == "encdec_lstm" and schema.stage == "s3":
        if (
            len(schema.hist_channels) == 15
            and len(schema.fut_channels) == 8
            and len(schema.static_channels) == 12
        ):
            assert n_params == 421_505, f"Expected 421,505 params, got {n_params}"


class FastPixelTensorCache:
    """Bit-for-bit equivalent vectorized pixel-sequence extractor for S1, S2, and S3 datasets.

    Pre-encodes the full UTC calendar (and split-bounded Stage-3 NWP slabs) once and slices to
    active `ds.pixels` (~2.4k pixels in R1), supporting arbitrary fixed-calendar satellite
    latencies, Stage-3 `fixed`/`rolling` history meteorology, and `swap_rain` while staying
    mathematically identical to `PixelSequenceDataset[i]`. Only `latest_matched_sparse=True`
    falls back to per-date `ds.fields(ref)`.
    """

    def __init__(self, ds: PixelSequenceDataset, *, spatial=False) -> None:
        import numpy as np

        from configs.constants import ZSCORE_CLIP
        from src.data.daily import DATES, DOY, log_rain
        from src.data.sat_encoding import encode_satellite_5ch
        from src.utils.time_utils import doy_sin_cos

        self.ds = ds
        self.rows = ds.pixels[:, 0]
        self.cols = ds.pixels[:, 1]
        self.n_pixels = len(ds.pixels)
        self.refs = np.asarray(ds.refs, dtype=np.int32)
        self.n_refs = len(self.refs)
        self.hist_len = ds.hist_len
        self.horizon = ds.horizon
        self.lead0 = ds.lead0

        # Precompute target std & climatology on active pixels for fast physical MAE & reconstruction
        t_key = "era5_sm_" + ds.depth
        t_grp = ds.stats[t_key]
        self.target_std_pix = np.asarray(t_grp["std"][:], dtype=np.float32)[self.rows, self.cols]
        self.target_clim_pix = np.asarray(t_grp["clim"][:], dtype=np.float32)[
            :, self.rows, self.cols
        ]  # (365, N_pix)

        self.spatial = spatial
        if spatial:
            from src.data.dataset import UNetPatchDataset

            ds.cache_nwp()
            self.patches = UNetPatchDataset(ds)
            return
        self.max_age = ds.age
        self._dates = {}
        self.fast_mode = not ds.latest_matched_sparse
        if not self.fast_mode:
            ds.cache_nwp()
            return

        t_total = len(DATES)
        all_days = np.arange(t_total, dtype=np.int32)
        # 1. Pre-encode each active satellite once on the full calendar.
        # Zero-latency satellites go directly into `hist_daily`; nonzero-latency satellites also
        # retain causal `(days_since, days_since3)` state for exact O(latency) reconstruction.
        self.hist_daily = np.zeros(
            (t_total, self.n_pixels, len(ds.schema.hist_channels)), dtype=np.float32
        )
        self.latency_sats: list[tuple[int, int, Any, Any, Any]] = []
        for sat, arr in ds.sat.items():
            z = ds._z(sat + "_sm", arr[:], all_days)
            if sat == "cyg" and ds.sub_step_days > 1:
                z[(all_days - ds.sub_phase) % ds.sub_step_days != 0] = np.nan
            latency = ds.latencies.get(sat, 0)
            offset = ds.schema.hist_channels.index(sat + "_val")
            if latency == 0:
                enc = encode_satellite_5ch(
                    z,
                    ds.land,
                    max_age_days=ds.age,
                    exclude_center_3x3=ds.exclude,
                )  # (T, 5, H, W)
                self.hist_daily[:, :, offset : offset + 5] = np.moveaxis(
                    enc[:, :, self.rows, self.cols], 1, -1
                )
            else:
                enc, d_all, d3_all = encode_satellite_5ch(
                    z,
                    ds.land,
                    max_age_days=ds.age,
                    exclude_center_3x3=ds.exclude,
                    return_state=True,
                )
                enc_pix = np.ascontiguousarray(
                    np.moveaxis(enc[:, :, self.rows, self.cols], 1, -1), dtype=np.float32
                )
                np.nan_to_num(enc_pix, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
                d_pix = np.ascontiguousarray(d_all[:, self.rows, self.cols], dtype=np.int16)
                d3_pix = np.ascontiguousarray(d3_all[:, self.rows, self.cols], dtype=np.int16)
                self.latency_sats.append((offset, latency, enc_pix, d_pix, d3_pix))

        # 2. Precompute ERA5 meteorology (Stage 2: 4 ch; Stage 3: 5 ch incl. log_tp_3x3)
        self.met_daily = None
        self.nwp_pix = None
        self.nwp_fut_missing = None
        self.nwp_first_init = 0
        self.s3_rolling = False
        self.swap_rain = None
        self.swap_start = 0
        self.lag5_sm_daily = None
        self._s3_h5_leads = np.arange(5, dtype=np.int32)
        self._s3_f_leads = np.arange(self.horizon, dtype=np.int32)
        self._s3_roll_offsets = np.arange(-5, 0, dtype=np.int32)
        self._s3_swap_offsets = np.arange(-4, 1, dtype=np.int32)

        if ds.stage in ("s2", "s3"):
            met_vars = (
                ("log_tp", "t2m", "d2m", ds.schema.rad_mode)
                if ds.stage == "s2"
                else ("log_tp", "t2m", "d2m", ds.schema.rad_mode, "log_tp_3x3")
            )
            raw_tp_era5 = ds.met["met_tp"][:]
            met_ch = []
            for var in met_vars:
                if var == "log_tp":
                    raw = log_rain(raw_tp_era5, False, land=ds.land)
                elif var == "log_tp_3x3":
                    raw = np.empty((t_total, *ds.land.shape), dtype=np.float32)
                    for c0 in range(0, t_total, 512):
                        c1 = min(c0 + 512, t_total)
                        raw[c0:c1] = log_rain(raw_tp_era5[c0:c1], True, land=ds.land)
                else:
                    raw = ds.met["met_" + var][:]
                z_met = ds._z("met_" + var, raw, all_days)
                met_ch.append(z_met[:, self.rows, self.cols])
            met_arr = np.stack(met_ch, axis=-1).astype(np.float32)
            np.nan_to_num(met_arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            self.hist_daily[:, :, -len(met_vars) :] = met_arr
            self.met_daily = met_arr

            if ds.stage == "s3" and self.n_refs > 0:
                self.s3_rolling = ds.mode in ("rolling", "rolling_daily_12z_12_36h")
                self.nwp_first_init = int(self.refs.min()) - 5
                last_init = (
                    int(self.refs.max()) - (1 if self.s3_rolling else 5)
                    if self.lead0
                    else int(self.refs.max())
                )
                n_init = last_init - self.nwp_first_init + 1
                n_leads = (1 if self.s3_rolling else 5) if self.lead0 else self.horizon
                nwp_pix = np.full((n_init, n_leads, self.n_pixels, 5), np.nan, dtype=np.float32)
                init_days = np.arange(self.nwp_first_init, last_init + 1, dtype=np.int32)
                nwp_vars = ("log_tp", "t2m", "d2m", ds.schema.rad_mode, "log_tp_3x3")
                for lead_idx in range(n_leads):
                    lead = lead_idx + 1
                    valid_days = init_days + lead
                    in_bounds = valid_days < t_total
                    if not in_bounds.any():
                        continue
                    v_days = valid_days[in_bounds]
                    tp_slab = None
                    for ch_i, var in enumerate(nwp_vars):
                        if var in ("log_tp", "log_tp_3x3"):
                            if tp_slab is None:
                                if "tp" in ds._nwp_cache:
                                    off = self.nwp_first_init - ds._first_init
                                    tp_slab = ds._nwp_cache["tp"][off : off + n_init, lead_idx]
                                else:
                                    tp_slab = ds.nwp["nwp_tp"][
                                        self.nwp_first_init : last_init + 1, lead_idx
                                    ]
                            raw_nwp = log_rain(tp_slab[in_bounds], var.endswith("3x3"), land=ds.land)
                        else:
                            if var in ds._nwp_cache:
                                off = self.nwp_first_init - ds._first_init
                                raw_nwp = ds._nwp_cache[var][off : off + n_init, lead_idx][in_bounds]
                            else:
                                raw_nwp = ds.nwp["nwp_" + var][
                                    self.nwp_first_init : last_init + 1, lead_idx
                                ][in_bounds]
                        z_nwp = ds._z(f"nwp_{var}/lead_{lead}", raw_nwp, v_days)
                        nwp_pix[in_bounds, lead_idx, :, ch_i] = z_nwp[:, self.rows, self.cols]
                if not self.lead0 and ds.split == "train" and ds.mask_missing_nwp:
                    if ds.schema.fut_met_enabled:
                        self.nwp_fut_missing = ~np.isfinite(nwp_pix).all(axis=-1)
                np.nan_to_num(nwp_pix, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
                self.nwp_pix = nwp_pix

                if ds.swap:
                    self.swap_start = int(self.refs.min()) - 4
                    swap_end = int(self.refs.max())
                    swap_days = np.arange(self.swap_start, swap_end + 1, dtype=np.int32)
                    tp_sub = raw_tp_era5[self.swap_start : swap_end + 1]
                    tp1 = log_rain(tp_sub, False, land=ds.land)
                    tp3 = log_rain(tp_sub, True, land=ds.land)
                    if self.s3_rolling:
                        s1 = ds._z("nwp_log_tp/lead_1", tp1, swap_days)[:, self.rows, self.cols]
                        s3 = ds._z("nwp_log_tp_3x3/lead_1", tp3, swap_days)[:, self.rows, self.cols]
                        sr = np.stack([s1, s3], axis=-1).astype(np.float32)
                    else:
                        sr = np.empty((5, len(swap_days), self.n_pixels, 2), dtype=np.float32)
                        for lead_idx in range(5):
                            lead = lead_idx + 1
                            sr[lead_idx, :, :, 0] = ds._z(f"nwp_log_tp/lead_{lead}", tp1, swap_days)[
                                :, self.rows, self.cols
                            ]
                            sr[lead_idx, :, :, 1] = ds._z(
                                f"nwp_log_tp_3x3/lead_{lead}", tp3, swap_days
                            )[:, self.rows, self.cols]
                    np.nan_to_num(sr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
                    self.swap_rain = sr

                lag5_ch = []
                for layer in ("surf", "shal", "root"):
                    key = "era5_sm_" + layer
                    z_l = ds._z(key, ds.targets[key][:], all_days, clip=True)
                    lag5_ch.append(z_l[:, self.rows, self.cols])
                lag5 = np.stack(lag5_ch, axis=-1).astype(np.float32)
                np.nan_to_num(lag5, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
                self.lag5_sm_daily = lag5

        # Zero closed satellite slots in hist_daily once
        z_hist = ds.schema.zeroed_hist_indices()
        if z_hist:
            self.hist_daily[:, :, list(z_hist)] = 0.0
        np.nan_to_num(self.hist_daily, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        self._zero_fut = list(ds.schema.zeroed_fut_indices())

        # 3. Static features on active pixels + precomputed daily sin/cos DOY
        static_phys = np.stack([a[self.rows, self.cols] for a in ds.static_z], axis=-1).astype(
            np.float32
        )
        np.nan_to_num(static_phys, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        self.static_phys = static_phys  # (N_pix, 7)
        self.doy_sc = np.array([doy_sin_cos(d) for d in DATES], dtype=np.float32)  # (T, 2)
        self.lead_norm = np.arange(1, self.horizon + 1, dtype=np.float32) / float(
            self.horizon
        )  # (H,)

        # 4. Target unclipped standardized anomaly on active pixels
        raw_y = ds.targets[t_key][:]
        z_y = (raw_y[:, self.rows, self.cols] - self.target_clim_pix[DOY]) / self.target_std_pix[
            None, :
        ]
        self.y_daily = z_y.astype(np.float32)
        _ = ZSCORE_CLIP

    def _fill_latency_sats_date(self, x_hist, ref: int) -> None:
        import numpy as np

        max_age = self.max_age
        inv_age = 1.0 / float(max_age)
        for offset, latency, enc_pix, d_pix, d3_pix in self.latency_sats:
            n_masked = min(latency, self.hist_len)
            n_unmasked = self.hist_len - n_masked
            if n_unmasked > 0:
                u0 = ref - self.hist_len + 1
                x_hist[:, :n_unmasked, offset : offset + 5] = enc_pix[
                    u0 : u0 + n_unmasked
                ].transpose(1, 0, 2)
            t_cut = ref - latency
            x_hist[:, n_unmasked:, offset : offset + 5] = 0.0
            ks = np.arange(latency - n_masked + 1, latency + 1, dtype=np.int16)
            if t_cut >= 0:
                base = enc_pix[t_cut]  # (N_pix, 5)
                d_k = d_pix[t_cut][:, None] + ks[None, :]
                d3_k = d3_pix[t_cut][:, None] + ks[None, :]
                x_hist[:, n_unmasked:, offset] = np.where(d_k <= max_age, base[:, None, 0], 0.0)
                x_hist[:, n_unmasked:, offset + 2] = np.minimum(d_k, max_age).astype(np.float32) * inv_age
                x_hist[:, n_unmasked:, offset + 3] = np.where(
                    d3_k <= max_age, base[:, None, 3], 0.0
                )
            else:
                x_hist[:, n_unmasked:, offset + 2] = 1.0

    def _fill_latency_sats_batch(self, x_hist, r_b, p_b) -> None:
        import numpy as np

        max_age = self.max_age
        inv_age = 1.0 / float(max_age)
        for offset, latency, enc_pix, d_pix, d3_pix in self.latency_sats:
            n_masked = min(latency, self.hist_len)
            n_unmasked = self.hist_len - n_masked
            if n_unmasked > 0:
                u_off = np.arange(-self.hist_len + 1, -self.hist_len + 1 + n_unmasked, dtype=np.int32)
                x_hist[:, :n_unmasked, offset : offset + 5] = enc_pix[
                    r_b[:, None] + u_off[None, :], p_b[:, None], :
                ]
            t_cut = r_b - latency
            valid_cut = t_cut >= 0
            safe_cut = np.maximum(t_cut, 0)
            base = enc_pix[safe_cut, p_b]  # (B, 5)
            d0 = np.where(valid_cut, d_pix[safe_cut, p_b], max_age + 1)
            d30 = np.where(valid_cut, d3_pix[safe_cut, p_b], max_age + 1)
            ks = np.arange(latency - n_masked + 1, latency + 1, dtype=np.int16)
            d_k = d0[:, None] + ks[None, :]
            d3_k = d30[:, None] + ks[None, :]
            x_hist[:, n_unmasked:, offset : offset + 5] = 0.0
            x_hist[:, n_unmasked:, offset] = np.where(d_k <= max_age, base[:, None, 0], 0.0)
            x_hist[:, n_unmasked:, offset + 2] = np.minimum(d_k, max_age).astype(np.float32) * inv_age
            x_hist[:, n_unmasked:, offset + 3] = np.where(d3_k <= max_age, base[:, None, 3], 0.0)

    def get_date_batch(self, ref: int):
        """Return `(x_hist, x_fut, x_static, y)` for ALL active pixels on one `ref` date."""
        import numpy as np

        if not self.fast_mode:
            if ref in self._dates:
                return self._dates[ref]
            h, f, s, y = self.ds.fields(int(ref))
            batch = (
                np.ascontiguousarray(h[:, self.rows, self.cols, :].transpose(1, 0, 2)),
                np.ascontiguousarray(f[:, self.rows, self.cols, :].transpose(1, 0, 2)),
                np.ascontiguousarray(s[self.rows, self.cols, :]),
                np.ascontiguousarray(y[:, self.rows, self.cols].T),
            )

            # Keep encoded dates when the whole split fits the memory budget.
            if self.n_refs * sum(a.nbytes for a in batch) < 5_500_000_000:
                self._dates[ref] = batch
            return batch

        h_sl = slice(ref - self.hist_len + 1, ref + 1)
        x_hist = np.ascontiguousarray(
            self.hist_daily[h_sl].transpose(1, 0, 2)
        )  # (N_pix, T_in, C_h)
        if self.latency_sats:
            self._fill_latency_sats_date(x_hist, ref)

        doy_rep = np.broadcast_to(self.doy_sc[ref][None, :], (self.n_pixels, 2))
        if self.ds.stage == "s3":
            x_static = np.concatenate(
                [self.static_phys, doy_rep, self.lag5_sm_daily[ref - 5]], axis=-1
            ).astype(np.float32)
            if self.s3_rolling:
                i0 = ref - 5 - self.nwp_first_init
                x_hist[:, -5:, -5:] = self.nwp_pix[i0 : i0 + 5, 0].transpose(1, 0, 2)
                if self.swap_rain is not None:
                    d0 = ref - 4 - self.swap_start
                    x_hist[:, -5:, -5] = self.swap_rain[d0 : d0 + 5, :, 0].T
                    x_hist[:, -5:, -1] = self.swap_rain[d0 : d0 + 5, :, 1].T
            else:
                x_hist[:, -5:, -5:] = self.nwp_pix[ref - 5 - self.nwp_first_init, :5].transpose(
                    1, 0, 2
                )
                if self.swap_rain is not None:
                    d_arr = (ref - 4 - self.swap_start) + self._s3_h5_leads
                    x_hist[:, -5:, -5] = self.swap_rain[self._s3_h5_leads, d_arr, :, 0].T
                    x_hist[:, -5:, -1] = self.swap_rain[self._s3_h5_leads, d_arr, :, 1].T
        else:
            x_static = np.concatenate([self.static_phys, doy_rep], axis=-1).astype(np.float32)

        n_fut_ch = len(self.ds.schema.fut_channels)
        x_fut = np.zeros((self.n_pixels, self.horizon, n_fut_ch), dtype=np.float32)
        if self.ds.stage == "s2" and not self.lead0:
            f_sl = slice(ref + 1, ref + 1 + self.horizon)
            if self.ds.schema.fut_met_enabled:
                x_fut[:, :, :4] = self.met_daily[f_sl].transpose(1, 0, 2)
            x_fut[:, :, 4] = self.lead_norm[None, :]
            x_fut[:, :, 5:7] = self.doy_sc[f_sl][None, :, :]
        elif self.ds.stage == "s3" and not self.lead0:
            f_sl = slice(ref + 1, ref + 1 + self.horizon)
            if self.ds.schema.fut_met_enabled:
                x_fut[:, :, :5] = self.nwp_pix[
                    ref - self.nwp_first_init, : self.horizon
                ].transpose(1, 0, 2)
            x_fut[:, :, 5] = self.lead_norm[None, :]
            x_fut[:, :, 6:8] = self.doy_sc[f_sl][None, :, :]
        if self._zero_fut:
            x_fut[:, :, self._zero_fut] = 0.0

        if self.lead0:
            y = self.y_daily[ref : ref + 1].T.copy()  # (N_pix, 1)
        else:
            y = self.y_daily[ref + 1 : ref + 1 + self.horizon].T.copy()  # (N_pix, H)
            if self.nwp_fut_missing is not None:
                miss = self.nwp_fut_missing[ref - self.nwp_first_init, : self.horizon].T
                y[miss] = np.nan
        return x_hist, x_fut, x_static, y

    def sample_epoch_batches(self, max_samples: int, batch_size: int, rng):
        """Yield shuffled `(x_hist, x_fut, x_static, y)` batches covering up to `max_samples` pairs."""
        import numpy as np

        total = self.n_refs * self.n_pixels
        n_use = min(total, max_samples)
        if self.fast_mode:
            # Sample uniformly across all (ref, pixel) pairs
            flat_idx = rng.choice(total, size=n_use, replace=False)
            ref_pos = flat_idx // self.n_pixels
            pix_pos = flat_idx % self.n_pixels
            refs_sel = self.refs[ref_pos]

            h_offsets = np.arange(-self.hist_len + 1, 1, dtype=np.int32)
            f_offsets = np.arange(1, self.horizon + 1, dtype=np.int32)
            n_fut_ch = len(self.ds.schema.fut_channels)

            for start in range(0, n_use, batch_size):
                end = min(start + batch_size, n_use)
                r_b = refs_sel[start:end]
                p_b = pix_pos[start:end]
                bsz = end - start

                h_t = r_b[:, None] + h_offsets[None, :]
                x_hist = self.hist_daily[h_t, p_b[:, None], :]
                if self.latency_sats:
                    self._fill_latency_sats_batch(x_hist, r_b, p_b)

                if self.ds.stage == "s3":
                    x_static = np.concatenate(
                        [self.static_phys[p_b], self.doy_sc[r_b], self.lag5_sm_daily[r_b - 5, p_b]],
                        axis=-1,
                    )
                    if self.s3_rolling:
                        init_t = (r_b - self.nwp_first_init)[:, None] + self._s3_roll_offsets[None, :]
                        x_hist[:, -5:, -5:] = self.nwp_pix[init_t, 0, p_b[:, None], :]
                        if self.swap_rain is not None:
                            d_t = (r_b - self.swap_start)[:, None] + self._s3_swap_offsets[None, :]
                            x_hist[:, -5:, -5] = self.swap_rain[d_t, p_b[:, None], 0]
                            x_hist[:, -5:, -1] = self.swap_rain[d_t, p_b[:, None], 1]
                    else:
                        init_i = (r_b - 5 - self.nwp_first_init)[:, None]
                        x_hist[:, -5:, -5:] = self.nwp_pix[
                            init_i, self._s3_h5_leads[None, :], p_b[:, None], :
                        ]
                        if self.swap_rain is not None:
                            d_t = (r_b - self.swap_start)[:, None] + self._s3_swap_offsets[None, :]
                            x_hist[:, -5:, -5] = self.swap_rain[
                                self._s3_h5_leads[None, :], d_t, p_b[:, None], 0
                            ]
                            x_hist[:, -5:, -1] = self.swap_rain[
                                self._s3_h5_leads[None, :], d_t, p_b[:, None], 1
                            ]
                else:
                    x_static = np.concatenate([self.static_phys[p_b], self.doy_sc[r_b]], axis=-1)

                x_fut = np.zeros((bsz, self.horizon, n_fut_ch), dtype=np.float32)
                if self.ds.stage == "s2" and not self.lead0:
                    f_t = r_b[:, None] + f_offsets[None, :]
                    if self.ds.schema.fut_met_enabled:
                        x_fut[:, :, :4] = self.met_daily[f_t, p_b[:, None], :]
                    x_fut[:, :, 4] = self.lead_norm[None, :]
                    x_fut[:, :, 5:7] = self.doy_sc[f_t]
                elif self.ds.stage == "s3" and not self.lead0:
                    f_t = r_b[:, None] + f_offsets[None, :]
                    if self.ds.schema.fut_met_enabled:
                        x_fut[:, :, :5] = self.nwp_pix[
                            (r_b - self.nwp_first_init)[:, None],
                            self._s3_f_leads[None, :],
                            p_b[:, None],
                            :,
                        ]
                    x_fut[:, :, 5] = self.lead_norm[None, :]
                    x_fut[:, :, 6:8] = self.doy_sc[f_t]
                if self._zero_fut:
                    x_fut[:, :, self._zero_fut] = 0.0

                if self.lead0:
                    y = self.y_daily[r_b, p_b][:, None]
                else:
                    f_t = r_b[:, None] + f_offsets[None, :]
                    y = self.y_daily[f_t, p_b[:, None]]
                    if self.nwp_fut_missing is not None:
                        miss = self.nwp_fut_missing[
                            (r_b - self.nwp_first_init)[:, None],
                            self._s3_f_leads[None, :],
                            p_b[:, None],
                        ]
                        y = np.where(miss, np.nan, y)
                yield x_hist, x_fut, x_static, y
        else:
            # Date-grouped streaming for Stage 3 / non-zero latency: compute each ref once per epoch
            per_date = min(self.n_pixels, max(1, int(np.ceil(n_use / max(self.n_refs, 1)))))
            ref_order = rng.permutation(self.refs)
            buf_h, buf_f, buf_s, buf_y = [], [], [], []
            buffered = 0
            remaining = n_use
            for ref in ref_order:
                if not remaining:
                    break
                per_date = min(per_date, remaining)
                remaining -= per_date
                xh, xf, xs, yy = self.get_date_batch(int(ref))
                if per_date < self.n_pixels:
                    sel = rng.choice(self.n_pixels, size=per_date, replace=False)
                    xh, xf, xs, yy = xh[sel], xf[sel], xs[sel], yy[sel]
                buf_h.append(xh)
                buf_f.append(xf)
                buf_s.append(xs)
                buf_y.append(yy)
                buffered += len(yy)
                if buffered >= batch_size:
                    ch = np.concatenate(buf_h, axis=0)
                    cf = np.concatenate(buf_f, axis=0)
                    cs = np.concatenate(buf_s, axis=0)
                    cy = np.concatenate(buf_y, axis=0)
                    perm = rng.permutation(len(cy))
                    ch, cf, cs, cy = ch[perm], cf[perm], cs[perm], cy[perm]
                    for s_i in range(0, len(cy) - batch_size + 1, batch_size):
                        yield (
                            ch[s_i : s_i + batch_size],
                            cf[s_i : s_i + batch_size],
                            cs[s_i : s_i + batch_size],
                            cy[s_i : s_i + batch_size],
                        )
                    rem = len(cy) % batch_size
                    if rem:
                        buf_h, buf_f, buf_s, buf_y = (
                            [ch[-rem:]],
                            [cf[-rem:]],
                            [cs[-rem:]],
                            [cy[-rem:]],
                        )
                        buffered = rem
                    else:
                        buf_h, buf_f, buf_s, buf_y = [], [], [], []
                        buffered = 0
            if buffered > 0:
                yield (
                    np.concatenate(buf_h, axis=0),
                    np.concatenate(buf_f, axis=0),
                    np.concatenate(buf_s, axis=0),
                    np.concatenate(buf_y, axis=0),
                )


def _forward_pixel_model(model, model_name: str, xh, xf, xs):
    if model_name in ("lstm", "ealstm", "ealstm_q"):
        return model(xh, xs)
    return model(xh, xf, xs)


def verify_closed_slot_contracts(
    model,
    model_name: str,
    cache: FastPixelTensorCache,
    device,
    *,
    seed: int = SEED_DEFAULT,
) -> dict[str, Any]:
    """Verify (1) closed satellite slots are strictly 0.0, and (2) closed fut-met invariance."""
    import numpy as np
    import torch

    schema = cache.ds.schema
    xh, xf, xs, _ = cache.get_date_batch(int(cache.refs[0]))
    n_check = min(256, len(xh))
    xh, xf, xs = xh[:n_check], xf[:n_check], xs[:n_check]

    z_hist = schema.zeroed_hist_indices()
    hist_zero_max = float(np.max(np.abs(xh[..., list(z_hist)]))) if z_hist else 0.0
    assert hist_zero_max == 0.0, f"Closed hist satellite slot non-zero: max={hist_zero_max}"

    z_fut = schema.zeroed_fut_indices()
    fut_zero_max = float(np.max(np.abs(xf[..., list(z_fut)]))) if (z_fut and xf.size) else 0.0
    assert fut_zero_max == 0.0, f"Closed fut met slot non-zero: max={fut_zero_max}"

    fut_invariance_max_diff: float | None = None
    if z_fut and xf.size:
        rng = np.random.default_rng(seed)
        xf_pert = xf.copy()
        xf_pert[..., list(z_fut)] = rng.normal(
            0.0, 3.0, size=xf_pert[..., list(z_fut)].shape
        ).astype(np.float32)
        _, xf_masked = apply_schema_masks(xh, xf_pert, schema)
        model.eval()
        with torch.no_grad():
            t_h = torch.from_numpy(xh).to(device)
            t_s = torch.from_numpy(xs).to(device)
            out1 = _forward_pixel_model(
                model, model_name, t_h, torch.from_numpy(xf).to(device), t_s
            )
            out2 = _forward_pixel_model(
                model, model_name, t_h, torch.from_numpy(xf_masked).to(device), t_s
            )
            fut_invariance_max_diff = float((out1 - out2).abs().max().item())
        assert fut_invariance_max_diff == 0.0, (
            f"Closed future meteorology invariance violated: max_diff={fut_invariance_max_diff}"
        )

    return {
        "closed_hist_max_abs": hist_zero_max,
        "closed_fut_max_abs": fut_zero_max,
        "closed_fut_invariance_max_diff": fut_invariance_max_diff,
    }


def predict_date(model, name, cache, device, ref):
    import numpy as np
    import torch

    if name != "unet":
        h, f, s, y = cache.get_date_batch(ref)
        return _forward_pixel_model(
            model, name, *(torch.from_numpy(x).to(device) for x in (h, f, s))
        ).cpu().numpy(), y
    patches = cache.patches
    n = len(patches.tiles)
    start = cache.ds.refs.index(ref) * n
    parts = []
    for i in range(0, n, 32):
        x = np.stack([patches[start + j][0] for j in range(i, min(n, i + 32))])
        parts.append(model(torch.from_numpy(x).to(device)).cpu().numpy())
    field = patches.mosaic(np.concatenate(parts))
    y = cache.ds.fields(ref)[-1]
    return field[:, cache.rows - UNET_PAD_PX, cache.cols - UNET_PAD_PX].T, y[
        :, cache.rows, cache.cols
    ].T


def unet_center_loss(pred, target, valid):
    center = pred[:, :, 8:24, 8:24].movedim(1, -1).flatten(0, 2)
    labels = target.masked_fill(~valid, float("nan")).movedim(1, -1).flatten(0, 2)
    return masked_l1_loss(center, labels)


def patch_batches(cache, cfg, rng):
    import numpy as np

    patches = cache.patches
    if not patches.tiles:
        raise ValueError("No training patches meet the land threshold")
    # Budget is expressed in center pixels. Group by date to reuse encoded fields.
    count = min(len(patches), max(1, cfg.max_samples_per_epoch // 256))
    # Random dates and uniformly sampled tiles within dates, without replacement.
    tiles = len(patches.tiles)
    per_day = min(tiles, 16)
    dates = []
    for _ in range((tiles + per_day - 1) // per_day):
        dates.extend(rng.permutation(cache.n_refs))
        if len(dates) * per_day >= count:
            break
    indices = []
    orders = {}
    for day in dates:
        if day not in orders:
            orders[day] = rng.permutation(tiles)
        indices.extend(day * tiles + orders[day][:per_day])
        orders[day] = orders[day][per_day:]
        if len(indices) >= count:
            break
    indices = indices[:count]
    batch = min(32, cfg.batch_size)
    for i in range(0, count, batch):
        x, y, mask = map(np.stack, zip(*(patches[j] for j in indices[i : i + batch])))
        yield x, mask, None, y


def verify_spatial_slots(cache):
    import numpy as np

    ds = cache.ds
    if not hasattr(ds, "schema"):
        raise ValueError("Spatial verification requires a feature schema")
    h, f, _, _ = ds.fields(ds.refs[0])
    results = {}
    for name, arr, indices in (
        ("hist", h, ds.schema.zeroed_hist_indices()),
        ("fut", f, ds.schema.zeroed_fut_indices()),
    ):
        maximum = float(np.max(np.abs(arr[..., list(indices)]))) if indices else 0.0
        assert maximum == 0.0, f"Nonzero closed {name} slot"
        results[f"closed_{name}_max_abs"] = maximum
    return results


def train_unet_run(cfg, **kwargs):
    return train_torch_pixel_run(cfg, model_name="unet", **kwargs)


def evaluate_torch_physical_mae(
    model,
    model_name: str,
    cache: FastPixelTensorCache,
    device,
    *,
    isolated_min_ref: int | None = None,
) -> dict[str, Any]:
    """Compute mean physical state MAE (m^3/m^3) across all leads on full (and optionally isolated) val."""
    import numpy as np
    import torch

    model.eval()
    std_pix = cache.target_std_pix  # (N_pix,)
    t_out = 1 if cache.lead0 else cache.horizon

    full_abs_sum = np.zeros(t_out, dtype=np.float64)
    full_cnt = np.zeros(t_out, dtype=np.int64)
    iso_abs_sum = np.zeros(t_out, dtype=np.float64)
    iso_cnt = np.zeros(t_out, dtype=np.int64)
    z_loss_sum = 0.0
    z_loss_n = 0

    probabilistic = model_name.endswith("_q")
    median_idx = QUANTILES.index(0.50) if probabilistic else None

    with torch.no_grad():
        for ref in cache.refs:
            pred, yy = predict_date(model, model_name, cache, device, int(ref))
            if probabilistic:
                pred_point = pred[:, :, median_idx]
            else:
                pred_point = pred

            ok = np.isfinite(yy) & np.isfinite(pred_point) & np.isfinite(std_pix[:, None])
            abs_z = np.where(ok, np.abs(pred_point - yy), 0.0)
            abs_phys = np.where(ok, abs_z * std_pix[:, None], 0.0)

            full_abs_sum += abs_phys.sum(axis=0)
            full_cnt += ok.sum(axis=0)
            z_loss_sum += float(abs_z.sum())
            z_loss_n += int(ok.sum())

            if isolated_min_ref is not None and int(ref) >= isolated_min_ref:
                iso_abs_sum += abs_phys.sum(axis=0)
                iso_cnt += ok.sum(axis=0)

    per_lead_full = np.divide(
        full_abs_sum, full_cnt, out=np.full(t_out, np.nan), where=full_cnt > 0
    )
    mean_full = float(np.nanmean(per_lead_full))
    res: dict[str, Any] = {
        "val_phys_mae": mean_full,
        "val_phys_mae_by_lead": per_lead_full.tolist(),
        "val_z_mae": float(z_loss_sum / max(z_loss_n, 1)),
    }
    if isolated_min_ref is not None:
        per_lead_iso = np.divide(
            iso_abs_sum, iso_cnt, out=np.full(t_out, np.nan), where=iso_cnt > 0
        )
        res["val_isolated_phys_mae"] = float(np.nanmean(per_lead_iso))
        res["val_isolated_phys_mae_by_lead"] = per_lead_iso.tolist()
    return res


def save_predictions_zarr(
    out_path: Path,
    cache: FastPixelTensorCache,
    pred_z_by_ref,
    *,
    attrs: dict[str, Any],
) -> Path:
    """Persist `(N_ref, T_out, H_roi, W_roi)` standardized & ERA5-reconstructed physical predictions."""
    import numpy as np

    from src.data.daily import DOY, ISO

    spec = REGIONS[cache.ds.region]
    h_roi, w_roi = spec.roi_shape
    n_ref = cache.n_refs
    t_out = 1 if cache.lead0 else cache.horizon

    roi_r = cache.rows - UNET_PAD_PX
    roi_c = cache.cols - UNET_PAD_PX

    pred_z_grid = np.full((n_ref, t_out, h_roi, w_roi), np.nan, dtype=np.float32)
    pred_phys_grid = np.full((n_ref, t_out, h_roi, w_roi), np.nan, dtype=np.float32)

    std_pix = cache.target_std_pix  # (N_pix,)
    clim_pix = cache.target_clim_pix  # (365, N_pix)

    g = open_zarr_group(out_path, mode="w")
    probabilistic = np.ndim(pred_z_by_ref[0]) == 3
    if probabilistic:
        from src.utils.io_zarr import default_compressor

        write_zarr_array(g, "quantile", QUANTILES, dtype="float32")
        for key in ("pred_z_q", "pred_phys_q"):
            g.create_dataset(
                key,
                shape=(n_ref, t_out, len(QUANTILES), h_roi, w_roi),
                chunks=(min(32, n_ref), 1, len(QUANTILES), h_roi, w_roi),
                dtype="f4",
                compressor=default_compressor(),
            )
    for i, ref in enumerate(cache.refs):
        pz = np.asarray(pred_z_by_ref[i], dtype=np.float32)  # (N_pix, T_out)
        if pz.ndim == 1:
            pz = pz[:, None]
        target_days = np.array([int(ref)]) if cache.lead0 else (int(ref) + np.arange(1, t_out + 1))
        clim_t = clim_pix[DOY[target_days]].T  # (N_pix, T_out)
        if probabilistic:
            if i % 32 == 0:
                chunk = np.full(
                    (min(32, n_ref - i), t_out, len(QUANTILES), h_roi, w_roi), np.nan, "f4"
                )
                phys = np.empty_like(chunk)
                phys.fill(np.nan)
            chunk[i % 32, :, :, roi_r, roi_c] = pz
            phys[i % 32, :, :, roi_r, roi_c] = pz * std_pix[:, None, None] + clim_t[..., None]
            if i % 32 == len(chunk) - 1:
                span = slice(i + 1 - len(chunk), i + 1)
                g["pred_z_q"][span] = chunk
                g["pred_phys_q"][span] = phys
            pz = pz[:, :, QUANTILES.index(0.5)]
        p_phys = pz * std_pix[:, None] + clim_t
        pred_z_grid[i, :, roi_r, roi_c] = pz
        pred_phys_grid[i, :, roi_r, roi_c] = p_phys

    leads = (
        np.array([0], dtype=np.int32) if cache.lead0 else np.arange(1, t_out + 1, dtype=np.int32)
    )
    ref_iso = ISO[cache.refs]

    write_zarr_array(g, "ref_date", ref_iso, dtype="U10")
    write_zarr_array(g, "lead", leads, dtype="int32")
    write_zarr_array(
        g, "pred_z", pred_z_grid, dtype="float32", chunks=(min(32, n_ref), 1, h_roi, w_roi)
    )
    write_zarr_array(
        g, "pred_phys", pred_phys_grid, dtype="float32", chunks=(min(32, n_ref), 1, h_roi, w_roi)
    )
    g.attrs.update(attrs)
    return out_path


def predict_torch_to_zarr(
    model,
    model_name: str,
    cache: FastPixelTensorCache,
    device,
    out_path: Path,
    *,
    attrs: dict[str, Any],
) -> Path:
    """Run inference over all dates in `cache` and write `preds_{split}.zarr`."""
    import torch

    model.eval()
    preds = []
    with torch.no_grad():
        for ref in cache.refs:
            out, _ = predict_date(model, model_name, cache, device, int(ref))
            preds.append(out)
    return save_predictions_zarr(out_path, cache, preds, attrs=attrs)


def train_torch_pixel_run(
    cfg: TrainConfig,
    *,
    region: str,
    stage: str,
    group: str,
    depth: str,
    model_name: str,
    scope: str = "B",
    lead0: bool = False,
    eval_splits: tuple[str, ...] = ("val",),
    device_str: str | None = None,
    base_runs_dir: Path | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train a pixel-level PyTorch model with physical-MAE early stopping and isolated-val tracking."""
    import numpy as np
    import torch

    from src.data.daily import DATES
    from src.utils.time_utils import val_isolated_start_date

    run_path, cfg_sha = prepare_run_dir(
        cfg,
        extra_meta={**(extra_meta or {}), "scope": scope, "lead0": lead0},
        base_runs_dir=base_runs_dir,
    )
    if device_str is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    ds_kwargs = dataset_options(cfg, stage, depth, scope, lead0)
    ds_train = PixelSequenceDataset(region, stage, group, "train", **ds_kwargs)
    ds_val = PixelSequenceDataset(
        region, stage, group, "val", isolated=(cfg.val_mode == "isolated"), **ds_kwargs
    )

    spatial = model_name == "unet"
    train_cache = FastPixelTensorCache(ds_train, spatial=spatial)
    val_cache = FastPixelTensorCache(ds_val, spatial=spatial)
    t_out = 1 if ds_train.lead0 else ds_train.horizon
    if spatial:
        from src.models.unet import MinimalUNet2D

        model = MinimalUNet2D(train_cache.patches[0][0].shape[0], t_out).to(device)
        n_params = count_trainable_params(model)
        assert n_params < 400_000
        invariance = verify_spatial_slots(val_cache)
    else:
        model = build_torch_model(
            model_name, ds_train.schema, t_out=t_out, lead0=ds_train.lead0
        ).to(device)
        n_params = count_trainable_params(model)
        assert_model_param_contract(model_name, ds_train.schema, n_params, lead0=ds_train.lead0)

        invariance = verify_closed_slot_contracts(
            model, model_name, val_cache, device, seed=cfg.seed
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    probabilistic = model_name.endswith("_q")

    iso_start = val_isolated_start_date(
        30 if cfg.common_windows else cfg.hist_len, cfg.max_age_days
    )
    isolated_min_ref = (iso_start - DATES[0]).days if cfg.val_mode == "full" else None

    best_val_mae = float("inf")
    best_epoch = -1
    best_iso_mae = float("inf")
    best_iso_epoch = -1
    no_improve = 0
    rng = np.random.default_rng(cfg.seed)

    log_rows: list[dict[str, Any]] = []
    t0_wall = time.perf_counter()

    for epoch in range(1, cfg.max_epochs + 1):
        ep_start = time.perf_counter()
        model.train()
        loss_sum = 0.0
        n_batches = 0

        batches = (
            patch_batches(train_cache, cfg, rng)
            if spatial
            else train_cache.sample_epoch_batches(cfg.max_samples_per_epoch, cfg.batch_size, rng)
        )
        for xh, xf, xs, yy in batches:
            t_h = torch.from_numpy(xh).to(device)
            t_f = torch.from_numpy(xf).to(device)
            t_s = None if spatial else torch.from_numpy(xs).to(device)
            t_y = torch.from_numpy(yy).to(device)
            if not torch.isfinite(t_y).any():
                continue

            optimizer.zero_grad(set_to_none=True)
            if spatial:
                if not t_f.any():
                    continue
                loss = unet_center_loss(model(t_h), t_y, t_f)
            else:
                pred = _forward_pixel_model(model, model_name, t_h, t_f, t_s)
                loss = pinball_loss(pred, t_y) if probabilistic else masked_l1_loss(pred, t_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            optimizer.step()
            loss_sum += float(loss.item())
            n_batches += 1

        if not n_batches:
            raise ValueError("No valid training targets")
        train_loss = loss_sum / n_batches
        val_stats = evaluate_torch_physical_mae(
            model, model_name, val_cache, device, isolated_min_ref=isolated_min_ref
        )
        val_mae = val_stats["val_phys_mae"]
        val_iso_mae = val_stats.get("val_isolated_phys_mae")

        # Strict `<` breaks ties in favor of the earliest epoch per frozen contract
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), run_path / "model.pt")
        else:
            no_improve += 1

        if val_iso_mae is not None and val_iso_mae < best_iso_mae:
            best_iso_mae = val_iso_mae
            best_iso_epoch = epoch
            torch.save(model.state_dict(), run_path / "model_isolated.pt")

        log_rows.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_z_mae": round(val_stats["val_z_mae"], 6),
                "val_phys_mae": round(val_mae, 6),
                "val_isolated_phys_mae": round(val_iso_mae, 6) if val_iso_mae is not None else "",
                "sec": round(time.perf_counter() - ep_start, 2),
            }
        )

        if no_improve >= cfg.patience:
            break

    if best_epoch < 1:
        raise ValueError("No finite validation MAE, cannot select a checkpoint")
    del train_cache, ds_train
    # Persist train_log.csv
    with (run_path / "train_log.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(log_rows[0].keys()))
        writer.writeheader()
        writer.writerows(log_rows)

    # Reload best primary checkpoint and run inference on requested splits
    model.load_state_dict(torch.load(run_path / "model.pt", map_location=device, weights_only=True))
    invariance_post = (
        verify_spatial_slots(val_cache)
        if spatial
        else verify_closed_slot_contracts(model, model_name, val_cache, device, seed=cfg.seed + 1)
    )

    pred_paths: dict[str, str] = {}
    common_attrs = {
        **asdict(cfg),
        "run_id": cfg.run_id,
        "cfg_sha256": cfg_sha,
        "region": region,
        "stage": stage,
        "group": group,
        "depth": depth,
        "model": model_name,
        "seed": cfg.seed,
        "scope": scope,
        "val_mode": cfg.val_mode,
        "best_epoch": best_epoch,
        "best_val_phys_mae": best_val_mae,
        "best_isolated_epoch": best_iso_epoch,
        "best_isolated_val_phys_mae": best_iso_mae if best_iso_epoch > 0 else None,
        "param_count": n_params,
    }

    for sp in eval_splits:
        if sp == "val":
            eval_cache = val_cache
        else:
            ds_sp = PixelSequenceDataset(region, stage, group, sp, **ds_kwargs)
            eval_cache = FastPixelTensorCache(ds_sp, spatial=spatial)
            test_cache = eval_cache
        p_out = predict_torch_to_zarr(
            model,
            model_name,
            eval_cache,
            device,
            run_path / f"preds_{sp}.zarr",
            attrs={**common_attrs, "split": sp},
        )
        pred_paths[sp] = str(p_out)

    # Also save isolated-selected validation predictions when primary val_mode == "full"
    if best_iso_epoch > 0:
        model.load_state_dict(
            torch.load(run_path / "model_isolated.pt", map_location=device, weights_only=True)
        )
        for sp in dict.fromkeys(("val", *eval_splits)):
            selected_cache = val_cache if sp == "val" else test_cache
            key = f"{sp}_isolated_selected"
            pred_paths[key] = str(
                predict_torch_to_zarr(
                    model,
                    model_name,
                    selected_cache,
                    device,
                    run_path / f"preds_{key}.zarr",
                    attrs={**common_attrs, "split": sp, "checkpoint": "model_isolated.pt"},
                )
            )

    summary = {
        **common_attrs,
        "run_dir": str(run_path),
        "device": str(device),
        "epochs_ran": len(log_rows),
        "wall_sec": round(time.perf_counter() - t0_wall, 2),
        "invariance_pre": invariance,
        "invariance_post": invariance_post,
        "preds": pred_paths,
    }
    (run_path / "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def train_lgbm_pixel_run(
    cfg: TrainConfig,
    *,
    region: str,
    stage: str,
    group: str,
    depth: str,
    scope: str = "B",
    lead0: bool = False,
    eval_splits: tuple[str, ...] = ("val",),
    max_val_samples: int = 200_000,
    n_jobs: int = -1,
    base_runs_dir: Path | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train a pixel-level LightGBM multi-lead forecaster and persist predictions."""
    import numpy as np

    from src.models.lgbm import LGBMForecaster

    run_path, cfg_sha = prepare_run_dir(
        cfg,
        extra_meta={**(extra_meta or {}), "scope": scope, "lead0": lead0},
        base_runs_dir=base_runs_dir,
    )
    t0_wall = time.perf_counter()

    ds_kwargs = dataset_options(cfg, stage, depth, scope, lead0)
    ds_train = PixelSequenceDataset(region, stage, group, "train", **ds_kwargs)
    ds_val = PixelSequenceDataset(
        region, stage, group, "val", isolated=(cfg.val_mode == "isolated"), **ds_kwargs
    )
    train_cache = FastPixelTensorCache(ds_train)
    val_cache = FastPixelTensorCache(ds_val)

    def _flatten_batches(cache: FastPixelTensorCache, max_n: int, seed_offset: int):
        rng = np.random.default_rng(cfg.seed + seed_offset)
        xs, ys = [], []
        for xh, xf, st, yy in cache.sample_epoch_batches(max_n, batch_size=32768, rng=rng):
            n = len(xh)
            xs.append(np.concatenate([xh.reshape(n, -1), xf.reshape(n, -1), st], axis=1))
            ys.append(yy)
        x_all = np.concatenate(xs, axis=0)
        y_all = np.concatenate(ys, axis=0)
        leads = (0,) if cache.lead0 else tuple(range(1, cache.horizon + 1))
        return x_all, {ld: y_all[:, idx] for idx, ld in enumerate(leads)}

    x_tr, y_tr = _flatten_batches(train_cache, cfg.max_samples_per_epoch, 0)
    x_va, y_va = _flatten_batches(val_cache, max_val_samples, 100)

    leads = (0,) if ds_train.lead0 else tuple(range(1, ds_train.horizon + 1))
    model = LGBMForecaster(leads=leads, seed=cfg.seed, params={"n_jobs": n_jobs})
    del train_cache, ds_train
    model.fit(x_tr, y_tr, x_val=x_va, y_val_by_lead=y_va)

    with (run_path / "model_lgbm.pkl").open("wb") as fh:
        pickle.dump(model, fh)

    # Evaluate exact physical MAE on full val and save predictions
    def _predict_cache(cache: FastPixelTensorCache):
        preds = []
        for ref in cache.refs:
            xh, xf, st, _ = cache.get_date_batch(int(ref))
            n = len(xh)
            feat = np.concatenate([xh.reshape(n, -1), xf.reshape(n, -1), st], axis=1)
            pred_dict = model.predict(feat)
            preds.append(np.column_stack([pred_dict[ld] for ld in leads]).astype(np.float32))
        return preds

    val_preds = _predict_cache(val_cache)
    std_pix = val_cache.target_std_pix
    abs_sum = np.zeros(len(leads), dtype=np.float64)
    cnt = np.zeros(len(leads), dtype=np.int64)
    for i, ref in enumerate(val_cache.refs):
        _, _, _, yy = val_cache.get_date_batch(int(ref))
        ok = np.isfinite(yy) & np.isfinite(val_preds[i]) & np.isfinite(std_pix[:, None])
        abs_sum += np.where(ok, np.abs(val_preds[i] - yy) * std_pix[:, None], 0.0).sum(axis=0)
        cnt += ok.sum(axis=0)
    per_lead = np.divide(abs_sum, cnt, out=np.full(len(leads), np.nan), where=cnt > 0)
    best_val_mae = float(np.nanmean(per_lead))

    common_attrs = {
        **asdict(cfg),
        "run_id": cfg.run_id,
        "cfg_sha256": cfg_sha,
        "region": region,
        "stage": stage,
        "group": group,
        "depth": depth,
        "model": "lgbm",
        "seed": cfg.seed,
        "scope": scope,
        "val_mode": cfg.val_mode,
        "best_val_phys_mae": best_val_mae,
        "n_features": int(x_tr.shape[1]),
    }

    pred_paths: dict[str, str] = {}
    for sp in eval_splits:
        if sp == "val":
            p_out = save_predictions_zarr(
                run_path / "preds_val.zarr",
                val_cache,
                val_preds,
                attrs={**common_attrs, "split": "val"},
            )
        else:
            ds_sp = PixelSequenceDataset(region, stage, group, sp, **ds_kwargs)
            sp_cache = FastPixelTensorCache(ds_sp)
            p_out = save_predictions_zarr(
                run_path / f"preds_{sp}.zarr",
                sp_cache,
                _predict_cache(sp_cache),
                attrs={**common_attrs, "split": sp},
            )
        pred_paths[sp] = str(p_out)

    summary = {
        **common_attrs,
        "run_dir": str(run_path),
        "val_phys_mae_by_lead": per_lead.tolist(),
        "wall_sec": round(time.perf_counter() - t0_wall, 2),
        "preds": pred_paths,
    }
    (run_path / "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def resolved_dataset_options(summary, split):
    """Recover training options, including those missing in older summaries."""
    from dataclasses import fields

    path = Path(summary["run_dir"]) / "config_resolved.yaml"
    meta = {**(_load_config_text(path.read_text()) if path.exists() else {}), **summary}
    cfg = TrainConfig(**{f.name: meta[f.name] for f in fields(TrainConfig) if f.name in meta})
    lead0 = meta.get("lead0", False) or "__y0__" in cfg.run_id
    return dict(
        dataset_options(cfg, meta["stage"], meta["depth"], meta.get("scope", "B"), lead0),
        isolated=split == "val" and cfg.val_mode == "isolated",
    )


def predict_checkpoint(
    summary,
    split,
    out,
    device=None,
    *,
    overrides=None,
    attrs=None,
    checkpoint="model.pt",
    initial=None,
):
    """Inference only. Never initialize optimizers, fit coefficients or write model weights."""
    import numpy as np
    import torch

    src = Path(summary["run_dir"])
    opts = resolved_dataset_options(summary, split)
    opts.update(overrides or {})
    ds = PixelSequenceDataset(summary["region"], summary["stage"], summary["group"], split, **opts)
    name = summary["model"]
    cache = FastPixelTensorCache(ds, spatial=name == "unet")
    meta = {k: v for k, v in summary.items() if k not in ("preds", "run_dir", "alpha_by_lead")}
    meta.update(split=split, lead0=ds.lead0, **(attrs or {}))
    if name == "baseline" and "kind" in summary:
        from src.data.daily import DOY, ISO

        g = open_zarr_group(initial, mode="r")
        if not np.array_equal(g["ref_date"][:], ISO[cache.refs]):
            raise ValueError("Baseline initial dates differ")
        y0 = g["pred_z"][:, 0][:, cache.rows - UNET_PAD_PX, cache.cols - UNET_PAD_PX]
        preds = []
        leads = np.arange(1, ds.horizon + 1)
        for i, ref in enumerate(cache.refs):
            z = y0[i, :, None]
            kind = summary["kind"]
            if kind == "climatology":
                pred = np.zeros((cache.n_pixels, ds.horizon))
            elif kind == "persist_anom":
                pred = np.repeat(z, ds.horizon, axis=1)
            elif kind == "persist_phys":
                clim = cache.target_clim_pix
                pred = (
                    z
                    + (clim[DOY[ref]][:, None] - clim[DOY[ref + leads]].T)
                    / cache.target_std_pix[:, None]
                )
            elif kind == "lin_decay":
                coeff = {int(k): v for k, v in summary["alpha_by_lead"].items()}
                pred = z * np.array([coeff[j] for j in leads])
            elif kind == "ar1":
                pred = z * summary["phi"] ** leads
            else:
                raise ValueError(kind)
            preds.append(pred)
        return save_predictions_zarr(out, cache, preds, attrs=meta)
    if name in ("lgbm", "baseline"):
        with (src / "model_lgbm.pkl").open("rb") as fh:
            model = pickle.load(fh)
        preds = []
        width = model.models[model.leads[0]].n_features_in_
        for ref in ds.refs:
            h, f, s, _ = cache.get_date_batch(ref)
            if name == "baseline":
                offset = ds.schema.hist_channels.index(ds.schema.active_satellites[0] + "_val")
                h = h[:, -1, offset : offset + 3]
            else:
                h = h.reshape(len(h), -1)
            blocks = (
                (h, s)
                if name == "baseline" or (ds.lead0 and width == h.shape[1] + s.shape[1])
                else (h, f.reshape(len(h), -1), s)
            )
            x = np.concatenate(blocks, axis=1)
            if x.shape[1] != width:
                raise ValueError("Checkpoint feature width mismatch")
            y = model.predict(x)
            preds.append(np.column_stack([y[k] for k in model.leads]).astype("f4"))
        return save_predictions_zarr(out, cache, preds, attrs=meta)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    horizon = 1 if ds.lead0 else ds.horizon
    if name == "unet":
        from src.models.unet import MinimalUNet2D

        model = MinimalUNet2D(cache.patches[0][0].shape[0], horizon)
    else:
        model = build_torch_model(name, ds.schema, horizon, lead0=ds.lead0)
    model.load_state_dict(torch.load(src / checkpoint, map_location="cpu", weights_only=True))
    return predict_torch_to_zarr(
        model.to(device), name, cache, device, out, attrs=dict(meta, checkpoint=checkpoint)
    )
