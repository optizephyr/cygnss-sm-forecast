"""Experiment 5 zero-retrain counterfactual temporal ablations on frozen CYGNSS models.

Modes (`slice_type = "cf_mode"`):
  - cf0_orig      : original daily CYGNSS 5-channel sequence
  - cf1_smap_freq : mask CYGNSS observations using SMAP valid mask and recompute 5 channels
  - cf2_no_age    : replace `cyg_age` channel (index 2) with training-set mean constant
  - cf3_shuffle   : randomly permute the T_in history steps within each sample
"""

from __future__ import annotations

from configs.constants import SEED_DEFAULT
from src.data.sat_encoding import encode_satellite_5ch


def apply_cf1_smap_freq(cyg_z_anom, smap_valid_mask, valid_land_mask):
    """Mask CYGNSS observations to SMAP revisit mask and recompute all 5 channels."""
    import numpy as np

    masked_cyg = np.where(np.asarray(smap_valid_mask, dtype=bool), cyg_z_anom, np.nan)
    return encode_satellite_5ch(masked_cyg, valid_land_mask)


def apply_cf2_no_age(x_hist_sat, age_mean_const: float, age_channel_idx: int = 2):
    """Replace satellite age channel with training-set mean constant."""
    import numpy as np

    out = np.array(x_hist_sat, copy=True)
    out[..., age_channel_idx] = float(age_mean_const)
    return out


def apply_cf3_shuffle(x_hist_sat, seed: int = SEED_DEFAULT):
    """Shuffle temporal dimension (`axis=1` for `(B, T_in, C)`) independently per sample."""
    import numpy as np

    rng = np.random.default_rng(seed)
    out = np.array(x_hist_sat, copy=True)
    if out.ndim != 3:
        raise ValueError(f"Expected (B, T_in, C), got {out.shape}")
    for b in range(out.shape[0]):
        perm = rng.permutation(out.shape[1])
        out[b] = out[b, perm]
    return out
