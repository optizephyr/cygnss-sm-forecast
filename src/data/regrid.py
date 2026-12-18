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


def canvas_edges(region):
    import numpy as np

    from configs.constants import GRID_CELL_M, GRID_X0_M, GRID_Y0_M

    spec = REGIONS[region]
    r, b = spec.canvas_rows
    c, e = spec.canvas_cols
    return (
        GRID_X0_M + np.arange(c, e + 1) * GRID_CELL_M,
        GRID_Y0_M - np.arange(r, b + 1) * GRID_CELL_M,
    )


def axis_overlap(source, dest):
    """Unnormalized intersection lengths. Preserve either orientation."""
    import numpy as np
    from scipy.sparse import csr_matrix

    edges = np.asarray(source, dtype=float)
    if edges.size < 2 or not np.isfinite(edges).all():
        raise ValueError("Invalid source edges")
    reverse = edges[0] > edges[-1]
    if reverse:
        edges = edges[::-1]
    if not (np.diff(edges) > 0).all():
        raise ValueError("Non-monotonic source edges")
    rows, cols, lengths = [], [], []
    for i, (a, b) in enumerate(zip(dest[:-1], dest[1:])):
        lo, hi = sorted((a, b))
        j = np.arange(
            max(0, edges.searchsorted(lo, "right") - 1), min(len(edges) - 1, edges.searchsorted(hi))
        )
        rows.extend([i] * len(j))
        cols.extend(len(edges) - 2 - j if reverse else j)
        lengths.extend(np.minimum(edges[j + 1], hi) - np.maximum(edges[j], lo))
    return csr_matrix((lengths, (rows, cols)), shape=(len(dest) - 1, len(edges) - 1))


def build_conservative_weights(lon_edges, lat_edges, region, src_name=None, *, factorized=False):
    """Exact EPSG:4326 rectangle intersections in cylindrical equal area, in m².

    For high resolution grids cache the two CSR factors as a block diagonal
    matrix, avoiding a billion-entry Kronecker product.
    """
    import hashlib

    import numpy as np
    from pyproj import Transformer
    from scipy import sparse

    x, y = canvas_edges(region)
    tr = Transformer.from_crs(4326, 6933, always_xy=True)
    sx = tr.transform(lon_edges, np.zeros_like(lon_edges))[0]
    sy = tr.transform(np.zeros_like(lat_edges), lat_edges)[1]
    h, w = REGIONS[region].canvas_shape
    if src_name:
        path = regrid_weights_path(src_name, region)
        stamp = path.with_suffix(".sha256")
        key = hashlib.sha256(str(factorized).encode())
        for axis in (sx, sy, x, y):
            key.update(np.asarray(axis, dtype="<f8").tobytes())
        if path.exists() and stamp.exists() and stamp.read_text() == key.hexdigest():
            mat = load_weights(src_name, region)
            if factorized:
                return mat[:h, : len(sy) - 1], mat[h:, len(sy) - 1 :]
            return mat
    wy, wx = axis_overlap(sy, y), axis_overlap(sx, x)
    mat = (
        sparse.block_diag((wy, wx), format="csr")
        if factorized
        else sparse.kron(wy, wx, format="csr")
    )
    if src_name:
        save_weights(mat, src_name, region)
        stamp.write_text(key.hexdigest())
    return (wy, wx) if factorized else mat
