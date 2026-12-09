"""Geospatial input parsing, grid subdivision, spectral indices, and Rasterio/NumPy pixel math."""
from __future__ import annotations
import json
import math
from dataclasses import dataclass
from typing import Any
import geopandas as gpd
import numpy as np
from shapely import wkt
from shapely.geometry import Point, Polygon, box, shape
from app.services.osm_service import reverse_geocode, search_locations


@dataclass
class AOIGeometry:
    """Resolved Area of Interest (AOI) supporting point+radius, city, bbox, or GeoJSON/WKT polygon."""

    label: str
    lat: float
    lon: float
    bbox: tuple[float, float, float, float]  # (min_lon, min_lat, max_lon, max_lat)
    geometry: Any
    input_type: str
    grid_gdf: gpd.GeoDataFrame
    spatial_resolution_m: int


def parse_bbox_string(bbox_str: str) -> tuple[float, float, float, float]:
    """Parse 'min_lon,min_lat,max_lon,max_lat' bounding box string."""
    parts = [float(p.strip()) for p in bbox_str.split(",")]
    if len(parts) != 4:
        raise ValueError("bbox must contain 4 comma-separated floats: min_lon,min_lat,max_lon,max_lat")
    min_lon, min_lat, max_lon, max_lat = parts
    if min_lon >= max_lon or min_lat >= max_lat:
        raise ValueError("Invalid bbox bounds: min values must be strictly less than max values.")
    if not (-180.0 <= min_lon <= 180.0 and -180.0 <= max_lon <= 180.0 and -90.0 <= min_lat <= 90.0 and -90.0 <= max_lat <= 90.0):
        raise ValueError("bbox coordinates out of WGS84 lat/lon range.")
    return min_lon, min_lat, max_lon, max_lat


def parse_polygon_input(polygon_input: str | dict[str, Any]) -> Any:
    """Parse a GeoJSON Geometry/Feature string/dict or WKT polygon into a Shapely geometry."""
    if isinstance(polygon_input, dict):
        geom_obj = polygon_input.get("geometry", polygon_input)
        geom = shape(geom_obj)
    else:
        raw = polygon_input.strip()
        if raw.startswith("{"):
            data = json.loads(raw)
            geom_obj = data.get("geometry", data)
            geom = shape(geom_obj)
        else:
            geom = wkt.loads(raw)
    if geom.is_empty or not geom.is_valid:
        geom = geom.buffer(0)
    if geom.is_empty:
        raise ValueError("Provided polygon geometry is empty or invalid.")
    return geom


def build_aoi_grid(
    geometry: Polygon | Any,
    grid_size: int = 5,
) -> gpd.GeoDataFrame:
    """Subdivide an arbitrary polygon/bbox into clipped geographical grid cells with EPSG:6933 areas."""
    minx, miny, maxx, maxy = geometry.bounds
    step_x = max(1e-5, (maxx - minx) / grid_size)
    step_y = max(1e-5, (maxy - miny) / grid_size)

    rows = []
    idx = 0
    for r in range(grid_size):
        for c in range(grid_size):
            cell = box(
                minx + c * step_x,
                miny + r * step_y,
                minx + (c + 1) * step_x,
                miny + (r + 1) * step_y,
            )
            clipped = cell.intersection(geometry)
            if clipped.is_empty or clipped.area <= 0:
                continue
            rows.append(
                {
                    "zone_index": idx,
                    "zone_name": f"Cell R{r + 1}-C{c + 1}",
                    "grid_row": r,
                    "grid_col": c,
                    "geometry": clipped,
                }
            )
            idx += 1

    if not rows:
        rows.append({"zone_index": 0, "zone_name": "Cell R1-C1", "grid_row": 0, "grid_col": 0, "geometry": geometry})

    gdf = gpd.GeoDataFrame(rows, crs="EPSG:4326")
    metric = gdf.to_crs(epsg=6933)
    gdf["area_sq_km"] = (metric.geometry.area / 1_000_000.0).round(4)
    return gdf


async def resolve_geographical_input(
    *,
    lat: float | None = None,
    lon: float | None = None,
    city: str | None = None,
    bbox: str | None = None,
    polygon: str | dict[str, Any] | None = None,
    radius_km: float = 3.0,
    grid_size: int = 5,
    resolution_m: int = 30,
) -> AOIGeometry:
    """Resolve coordinates, city/neighbourhood name, bounding box, or polygon into a gridded AOIGeometry."""
    if polygon is not None and str(polygon).strip():
        geom = parse_polygon_input(polygon)
        centroid = geom.centroid
        bounds = geom.bounds
        grid = build_aoi_grid(geom, grid_size=grid_size)
        return AOIGeometry(
            label=city or f"Polygon ({centroid.y:.4f}, {centroid.x:.4f})",
            lat=float(centroid.y),
            lon=float(centroid.x),
            bbox=(float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3])),
            geometry=geom,
            input_type="polygon",
            grid_gdf=grid,
            spatial_resolution_m=resolution_m,
        )

    if bbox is not None and bbox.strip():
        min_lon, min_lat, max_lon, max_lat = parse_bbox_string(bbox)
        geom = box(min_lon, min_lat, max_lon, max_lat)
        c_lat = (min_lat + max_lat) / 2.0
        c_lon = (min_lon + max_lon) / 2.0
        grid = build_aoi_grid(geom, grid_size=grid_size)
        return AOIGeometry(
            label=city or f"BBox ({c_lat:.3f}, {c_lon:.3f})",
            lat=c_lat,
            lon=c_lon,
            bbox=(min_lon, min_lat, max_lon, max_lat),
            geometry=geom,
            input_type="bbox",
            grid_gdf=grid,
            spatial_resolution_m=resolution_m,
        )

    if lat is not None and lon is not None:
        label = city
        if not label:
            try:
                rev = await reverse_geocode(lat, lon)
                label = rev.name
            except Exception:  # noqa: BLE001
                label = f"Location ({lat:.4f}, {lon:.4f})"
        input_type = "lat_lon"
    elif city and city.strip():
        matches = await search_locations(city.strip(), limit=1)
        if not matches:
            raise ValueError(f"Could not geocode geographical area '{city}'.")
        lat = matches[0].lat
        lon = matches[0].lon
        label = matches[0].name
        input_type = "city_name"
    else:
        raise ValueError("Provide at least one spatial input: (lat & lon), city/name, bbox, or polygon.")

    lat_deg = radius_km / 110.574
    lon_deg = radius_km / (111.320 * max(math.cos(math.radians(lat)), 0.15))
    geom = box(lon - lon_deg, lat - lat_deg, lon + lon_deg, lat + lat_deg)
    grid = build_aoi_grid(geom, grid_size=grid_size)
    return AOIGeometry(
        label=label,
        lat=float(lat),
        lon=float(lon),
        bbox=(lon - lon_deg, lat - lat_deg, lon + lon_deg, lat + lat_deg),
        geometry=geom,
        input_type=input_type,
        grid_gdf=grid,
        spatial_resolution_m=resolution_m,
    )


def compute_ndvi_array(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    """NDVI = (NIR - RED) / (NIR + RED) using Sentinel-2 B8 and B4."""
    n = nir.astype(np.float64)
    r = red.astype(np.float64)
    denom = n + r
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(np.abs(denom) > 1e-9, (n - r) / denom, np.nan)
    return np.clip(out, -1.0, 1.0)


def compute_ndwi_array(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """NDWI = (GREEN - NIR) / (GREEN + NIR) using Sentinel-2 B3 and B8."""
    g = green.astype(np.float64)
    n = nir.astype(np.float64)
    denom = g + n
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(np.abs(denom) > 1e-9, (g - n) / denom, np.nan)
    return np.clip(out, -1.0, 1.0)


def compute_mndwi_array(green: np.ndarray, swir: np.ndarray) -> np.ndarray:
    """MNDWI = (GREEN - SWIR) / (GREEN + SWIR) using Sentinel-2 B3 and B11."""
    g = green.astype(np.float64)
    s = swir.astype(np.float64)
    denom = g + s
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(np.abs(denom) > 1e-9, (g - s) / denom, np.nan)
    return np.clip(out, -1.0, 1.0)


def compute_vegetation_coverage_pct(
    ndvi: np.ndarray,
    valid_land_mask: np.ndarray | None = None,
    ndvi_threshold: float = 0.25,
) -> float | None:
    """
    Vegetation Coverage (%) = (Vegetated valid land pixels / Total valid land pixels) * 100.
    Returns None cleanly if zero valid pixels exist.
    """
    mask = np.isfinite(ndvi) if valid_land_mask is None else (np.isfinite(ndvi) & valid_land_mask.astype(bool))
    total_valid = int(np.count_nonzero(mask))
    if total_valid == 0:
        return None
    vegetated = int(np.count_nonzero((ndvi >= ndvi_threshold) & mask))
    return round((vegetated / total_valid) * 100.0, 2)


def compute_water_coverage_pct(
    ndwi: np.ndarray,
    mndwi: np.ndarray,
    valid_mask: np.ndarray | None = None,
    ndwi_threshold: float = 0.05,
    mndwi_threshold: float = 0.02,
) -> float | None:
    """
    Water Coverage (%) = (Water Pixels / Total Valid Pixels) * 100.
    Uses calibrated NDWI and MNDWI water detection criteria.
    """
    valid = np.isfinite(ndwi) & np.isfinite(mndwi)
    if valid_mask is not None:
        valid = valid & valid_mask.astype(bool)
    total_valid = int(np.count_nonzero(valid))
    if total_valid == 0:
        return None
    water = int(np.count_nonzero(((mndwi >= mndwi_threshold) | (ndwi >= ndwi_threshold)) & valid))
    return round((water / total_valid) * 100.0, 2)


def compute_built_up_ratio_pct(
    built_mask: np.ndarray,
    valid_land_mask: np.ndarray | None = None,
) -> float | None:
    """Built-up Ratio (%) = (Built-up Pixels / Total Valid Land Pixels) * 100."""
    valid = np.ones_like(built_mask, dtype=bool) if valid_land_mask is None else valid_land_mask.astype(bool)
    total = int(np.count_nonzero(valid))
    if total == 0:
        return None
    built = int(np.count_nonzero(built_mask.astype(bool) & valid))
    return round((built / total) * 100.0, 2)


def compute_percentage_loss(previous_pct: float | None, current_pct: float | None) -> float | None:
    """
    Loss (%) = ((Previous - Current) / Previous) * 100.
    Positive values represent coverage loss; negative values represent coverage gain.
    Returns None cleanly if previous is None or <= 0.
    """
    if previous_pct is None or current_pct is None or previous_pct <= 1e-6:
        return None
    return round(((float(previous_pct) - float(current_pct)) / float(previous_pct)) * 100.0, 2)


def compute_urban_expansion_pct(previous_area: float | None, current_area: float | None) -> float | None:
    """Urban Expansion (%) = ((Current Built-up Area - Previous Built-up Area) / Previous Built-up Area) * 100."""
    if previous_area is None or current_area is None or previous_area <= 1e-6:
        return None
    return round(((float(current_area) - float(previous_area)) / float(previous_area)) * 100.0, 2)
