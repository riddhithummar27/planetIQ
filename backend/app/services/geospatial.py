"""Geospatial processing with GeoPandas, Shapely, Rasterio, and NumPy."""
import math
from pathlib import Path
import geopandas as gpd
import numpy as np
import rasterio
from shapely.geometry import box


def _sector_name(row: int, col: int, grid_size: int) -> str:
    if row == grid_size // 2 and col == grid_size // 2:
        return "Central Sector"
    v_labels = ["South", "Mid-South", "Mid", "Mid-North", "North"] if grid_size == 5 else ["South", "Mid", "North"]
    h_labels = ["West", "Mid-West", "Center", "Mid-East", "East"] if grid_size == 5 else ["West", "Center", "East"]
    v = v_labels[row] if row < len(v_labels) else f"R{row+1}"
    h = h_labels[col] if col < len(h_labels) else f"C{col+1}"
    return f"{v}-{h} Sector"


def build_zone_grid(lat: float, lon: float, radius_km: float = 3.0, grid_size: int = 5) -> gpd.GeoDataFrame:
    """Create a grid_size x grid_size GeoDataFrame of sub-zones around (lat, lon) with geodesic area."""
    lat_deg_per_km = 1.0 / 110.574
    lon_deg_per_km = 1.0 / (111.320 * max(math.cos(math.radians(lat)), 0.15))

    half_lat = radius_km * lat_deg_per_km
    half_lon = radius_km * lon_deg_per_km
    step_lat = (2.0 * half_lat) / grid_size
    step_lon = (2.0 * half_lon) / grid_size

    rows = []
    idx = 0
    for r in range(grid_size):
        for c in range(grid_size):
            minx = (lon - half_lon) + c * step_lon
            maxx = minx + step_lon
            miny = (lat - half_lat) + r * step_lat
            maxy = miny + step_lat
            rows.append(
                {
                    "zone_index": idx,
                    "zone_name": _sector_name(r, c, grid_size),
                    "grid_row": r,
                    "grid_col": c,
                    "geometry": box(minx, miny, maxx, maxy),
                }
            )
            idx += 1

    gdf = gpd.GeoDataFrame(rows, crs="EPSG:4326")
    metric_gdf = gdf.to_crs(epsg=6933)
    gdf["area_sq_km"] = (metric_gdf.geometry.area / 1_000_000.0).round(3)
    return gdf


def compute_spectral_indices_from_arrays(
    red: np.ndarray,
    green: np.ndarray,
    blue: np.ndarray,
    nir: np.ndarray,
    swir1: np.ndarray,
) -> dict[str, float]:
    """Compute mean NDVI, EVI, NDWI, and MNDWI from surface reflectance arrays."""
    eps = 1e-6
    r = red.astype(np.float64)
    g = green.astype(np.float64)
    b = blue.astype(np.float64)
    n = nir.astype(np.float64)
    s = swir1.astype(np.float64)

    ndvi = (n - r) / (n + r + eps)
    evi = 2.5 * (n - r) / (n + 6.0 * r - 7.5 * b + 1.0 + eps)
    ndwi = (g - n) / (g + n + eps)
    mndwi = (g - s) / (g + s + eps)

    return {
        "ndvi": float(np.nanmean(np.clip(ndvi, -1.0, 1.0))),
        "evi": float(np.nanmean(np.clip(evi, -1.0, 1.0))),
        "ndwi": float(np.nanmean(np.clip(ndwi, -1.0, 1.0))),
        "mndwi": float(np.nanmean(np.clip(mndwi, -1.0, 1.0))),
    }


def summarize_geotiff_indices(tif_path: Path) -> dict[str, float]:
    """Read a 5-band Sentinel-2 GeoTIFF (B2, B3, B4, B8, B11) via Rasterio and compute indices."""
    with rasterio.open(tif_path) as src:
        blue = src.read(1) * 0.0001
        green = src.read(2) * 0.0001
        red = src.read(3) * 0.0001
        nir = src.read(4) * 0.0001
        swir1 = src.read(5) * 0.0001
    return compute_spectral_indices_from_arrays(red, green, blue, nir, swir1)
