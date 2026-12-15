"""Area-weighted conservative regridding (`conservative_normed`) via scipy.sparse matrices.

Cached per (source_grid, region) under `data/weights/regrid_{src}_to_{region}.npz` so
AMSR2 LPRM (0.25 deg), FAO GMIA v5 (5 arc-min), and external NWP grids reuse identical weights.
"""

from __future__ import annotations

from pathlib import Path

from configs.constants import REGIONS
from configs.paths import regrid_weights_path


def save_weights(weights_csr, src_name: str, region: str) -> Path:
    """Persist sparse CSR regridding matrix (N_dst, N_src) to data/weights/."""
    from scipy import sparse

    path = regrid_weights_path(src_name, region)
    path.parent.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(path, weights_csr.tocsr())
    return path


def load_weights(src_name: str, region: str):
    """Load cached CSR regridding matrix (N_dst, N_src)."""
    from scipy import sparse

    path = regrid_weights_path(src_name, region)
    if not path.is_file():
        raise FileNotFoundError(f"Regridding weights not found: {path}")
    return sparse.load_npz(path).tocsr()


def apply_conservative_normed(
    src_field,
    weights_csr,
    region: str,
    min_valid_weight: float = 1e-6,
):
    """Apply land-mask-normalized area-weighted conservative regridding (`conservative_normed`).

    Args:
        src_field: 2D `(H_src, W_src)` or 3D `(T, H_src, W_src)` array (NaN = masked/ocean).
        weights_csr: Sparse CSR matrix of shape `(H_canvas * W_canvas, H_src * W_src)` where
            row sums equal overlap area weights.
        region: Target region ID (`r1_us` | `r2_au` | `r3_cn`).
        min_valid_weight: Minimum valid source area weight required to output a finite value.
    """
    import numpy as np

    h_c, w_c = REGIONS[region].canvas_shape
    arr = np.asarray(src_field, dtype=np.float64)
    squeeze = arr.ndim == 2
    if squeeze:
        arr = arr[None, :, :]

    t_len = arr.shape[0]
    flat = arr.reshape(t_len, -1)
    out = np.full((t_len, h_c * w_c), np.nan, dtype=np.float32)

    for t in range(t_len):
        valid = np.isfinite(flat[t])
        vals = np.where(valid, flat[t], 0.0)
        num = weights_csr.dot(vals)
        den = weights_csr.dot(valid.astype(np.float64))
        ok = den > min_valid_weight
        res = np.full_like(num, np.nan, dtype=np.float64)
        res[ok] = num[ok] / den[ok]
        out[t] = res.astype(np.float32)

    out = out.reshape(t_len, h_c, w_c)
    return out[0] if squeeze else out
