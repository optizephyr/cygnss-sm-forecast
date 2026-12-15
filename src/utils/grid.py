"""EASE-Grid 2.0 Global 36 km (EPSG:6933) coordinate and canvas/ROI geometry helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass

from configs.constants import (
    CRS_GRID,
    CRS_WGS84,
    GRID_CELL_M,
    GRID_X0_M,
    GRID_Y0_M,
    REGIONS,
    UNET_PAD_PX,
)

# WGS84 ellipsoid & EASE-Grid 2.0 Global (EPSG:6933) exact parameters
_WGS84_A: float = 6378137.0
_WGS84_F: float = 1.0 / 298.257223563
_WGS84_E2: float = 2.0 * _WGS84_F - _WGS84_F * _WGS84_F
_WGS84_E: float = math.sqrt(_WGS84_E2)
_PHI1_RAD: float = math.radians(30.0)
_K0: float = math.cos(_PHI1_RAD) / math.sqrt(1.0 - _WGS84_E2 * (math.sin(_PHI1_RAD) ** 2))


def _q_func(sin_phi: float) -> float:
    es = _WGS84_E * sin_phi
    return (1.0 - _WGS84_E2) * (
        sin_phi / (1.0 - es * es) - (1.0 / (2.0 * _WGS84_E)) * math.log((1.0 - es) / (1.0 + es))
    )


_QP: float = _q_func(1.0)


def ease2_xy_to_lonlat_scalar(x_m: float, y_m: float) -> tuple[float, float]:
    """Exact analytical inverse of WGS84 Lambert Cylindrical Equal-Area (EPSG:6933)."""
    lon_deg = math.degrees(x_m / (_WGS84_A * _K0))
    sin_beta = max(-1.0, min(1.0, (2.0 * y_m * _K0) / (_WGS84_A * _QP)))
    q_target = _QP * sin_beta
    phi = math.asin(sin_beta)
    # 5 Newton iterations converge to <1e-14 rad everywhere in [-85, 85] deg
    for _ in range(5):
        sin_p = math.sin(phi)
        cos_p = math.cos(phi)
        dq_dphi = 2.0 * (1.0 - _WGS84_E2) * cos_p / ((1.0 - _WGS84_E2 * sin_p * sin_p) ** 2)
        phi -= (_q_func(sin_p) - q_target) / dq_dphi
    lat_deg = math.degrees(phi)
    return lon_deg, lat_deg


def rowcol_to_xy_center(row: int, col: int) -> tuple[float, float]:
    """Return EPSG:6933 pixel center (x_m, y_m) for global (row, col)."""
    x_m = GRID_X0_M + (col + 0.5) * GRID_CELL_M
    y_m = GRID_Y0_M - (row + 0.5) * GRID_CELL_M
    return x_m, y_m


def expected_canvas_geotransform(region_id: str) -> tuple[float, float, float, float, float, float]:
    """Return GDAL/rasterio affine transform (x_origin, x_res, 0, y_origin, 0, -y_res) for canvas."""
    spec = REGIONS[region_id]
    r0 = spec.canvas_rows[0]
    c0 = spec.canvas_cols[0]
    xmin = GRID_X0_M + c0 * GRID_CELL_M
    ymax = GRID_Y0_M - r0 * GRID_CELL_M
    return (xmin, GRID_CELL_M, 0.0, ymax, 0.0, -GRID_CELL_M)


@dataclass(frozen=True)
class GridMeta:
    """2D coordinate arrays (stored as nested lists when NumPy unavailable, or ndarray)."""

    region_id: str
    scope: str  # "canvas" | "roi"
    shape: tuple[int, int]
    global_row: list[list[int]]
    global_col: list[list[int]]
    lat: list[list[float]]
    lon: list[list[float]]
    roi_mask: list[list[int]]


def build_grid_meta(region_id: str, scope: str = "canvas", use_pyproj: bool = True) -> GridMeta:
    """Build exact 2D (global_row, global_col, lat, lon, roi_mask) for canvas or roi."""
    spec = REGIONS[region_id]
    if scope == "canvas":
        r0, r1 = spec.canvas_rows
        c0, c1 = spec.canvas_cols
    elif scope == "roi":
        r0, r1 = spec.roi_rows
        c0, c1 = spec.roi_cols
    else:
        raise ValueError(f"scope must be 'canvas' or 'roi', got {scope!r}")

    transformer = None
    if use_pyproj:
        try:
            from pyproj import Transformer

            transformer = Transformer.from_crs(CRS_GRID, CRS_WGS84, always_xy=True)
        except ImportError:
            transformer = None

    roi_r0, roi_r1 = spec.roi_rows
    roi_c0, roi_c1 = spec.roi_cols

    g_rows: list[list[int]] = []
    g_cols: list[list[int]] = []
    lats: list[list[float]] = []
    lons: list[list[float]] = []
    roi_mask: list[list[int]] = []

    for r in range(r0, r1):
        row_ids = []
        col_ids = []
        row_lats = []
        row_lons = []
        row_mask = []
        for c in range(c0, c1):
            x_m, y_m = rowcol_to_xy_center(r, c)
            if transformer is not None:
                lon_val, lat_val = transformer.transform(x_m, y_m)
            else:
                lon_val, lat_val = ease2_xy_to_lonlat_scalar(x_m, y_m)
            row_ids.append(r)
            col_ids.append(c)
            row_lats.append(float(lat_val))
            row_lons.append(float(lon_val))
            row_mask.append(1 if (roi_r0 <= r < roi_r1 and roi_c0 <= c < roi_c1) else 0)
        g_rows.append(row_ids)
        g_cols.append(col_ids)
        lats.append(row_lats)
        lons.append(row_lons)
        roi_mask.append(row_mask)

    return GridMeta(
        region_id=region_id,
        scope=scope,
        shape=(r1 - r0, c1 - c0),
        global_row=g_rows,
        global_col=g_cols,
        lat=lats,
        lon=lons,
        roi_mask=roi_mask,
    )


def slice_canvas_to_roi(arr_2d: list[list], pad: int = UNET_PAD_PX) -> list[list]:
    """Slice a 2D canvas array [pad:-pad, pad:-pad] into ROI space."""
    return [row[pad:-pad] for row in arr_2d[pad:-pad]]
