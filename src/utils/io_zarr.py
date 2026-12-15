"""Standardized Zarr I/O (zstd clevel=3, float32/uint8/int8, chunk=(32, H, W))."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from configs.constants import (
    PHYSICAL_BOUNDS,
    ZARR_CODEC_CLEVEL,
    ZARR_CODEC_CNAME,
    ZARR_TIME_CHUNK,
)


def default_compressor():
    """Return standard Blosc(zstd, clevel=3) compressor."""
    from numcodecs import Blosc

    return Blosc(cname=ZARR_CODEC_CNAME, clevel=ZARR_CODEC_CLEVEL, shuffle=Blosc.BITSHUFFLE)


def open_zarr_group(path: Path, mode: str = "a"):
    """Open or create a local Zarr directory group."""
    import zarr

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return zarr.open_group(str(path), mode=mode)


def write_zarr_array(
    group: Any,
    name: str,
    data: Any,
    dtype: str | None = None,
    chunks: tuple[int, ...] | None = None,
    attrs: dict[str, Any] | None = None,
) -> Any:
    """Write a NumPy array into a Zarr group with standard compression and chunking."""
    import numpy as np

    arr = np.asarray(data, dtype=dtype) if dtype is not None else np.asarray(data)
    if chunks is None:
        if arr.ndim == 3:
            chunks = (min(ZARR_TIME_CHUNK, arr.shape[0]), arr.shape[1], arr.shape[2])
        elif arr.ndim == 4:
            chunks = (min(ZARR_TIME_CHUNK, arr.shape[0]), arr.shape[1], arr.shape[2], arr.shape[3])
        else:
            chunks = arr.shape

    ds = group.create_dataset(
        name,
        data=arr,
        chunks=chunks,
        compressor=default_compressor(),
        overwrite=True,
    )
    if attrs:
        ds.attrs.update(attrs)
    return ds


def check_physical_bounds(
    kind: str,
    values: Any,
    *,
    allow_nan: bool = True,
    allow_all_nan: bool = False,
) -> None:
    """Raise ValueError if finite values violate bounds, contain +/-Inf, or are unexpectedly all-NaN."""
    import numpy as np

    if kind not in PHYSICAL_BOUNDS:
        raise ValueError(f"Unknown physical kind {kind!r}; expected one of {tuple(PHYSICAL_BOUNDS)}")

    arr = np.asarray(values, dtype=np.float64)
    if np.isinf(arr).any():
        raise ValueError(f"{kind} contains infinite values")

    finite_mask = np.isfinite(arr)
    if not allow_nan and not finite_mask.all():
        raise ValueError(f"{kind} contains non-finite values")
    if not finite_mask.any():
        if allow_all_nan:
            return
        raise ValueError(f"{kind} contains no finite values (all NaN)")

    lo, hi = PHYSICAL_BOUNDS[kind]
    vmin = float(np.min(arr[finite_mask]))
    vmax = float(np.max(arr[finite_mask]))
    if vmin < lo - 1e-5 or vmax > hi + 1e-5:
        raise ValueError(f"{kind} out of physical bounds [{lo}, {hi}]: observed [{vmin:.4f}, {vmax:.4f}]")
