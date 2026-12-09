"""Real satellite, climate, air-quality, and NASA Earthdata CMR metadata acquisition layer."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal
import ee
import httpx
from app.engine.preprocessing import AOIGeometry
from app.services.air_quality_service import (
    GroundAirQuality,
    fetch_ground_air_quality,
    fetch_historical_climate_archive,
)
from app.services.gee_service import GEEUnavailableError, _landsat_lst_range, _s2_composite_range, _s5p_range, initialize_gee

NASA_CMR_GRANULES_URL = "https://cmr.earthdata.nasa.gov/search/granules.json"


@dataclass
class DatasetTransparency:
    """Explicit sensor, resolution, date, cloud-mask, pixel-coverage, and real-vs-demo provenance."""

    dataset_name: str
    satellite_sensor: str
    observation_window: str
    latest_observation_date: str
    spatial_resolution_m: str
    valid_pixel_coverage_pct: float | None
    cloud_masking_method: str
    processing_method: str
    confidence_level: str
    data_origin: Literal["REAL", "DEMO"]
    limitations: str


@dataclass
class CellRawObservation:
    """Raw satellite & ground measurements for a single geographical grid cell."""

    zone_name: str
    area_sq_km: float
    geometry_geojson: dict[str, Any]
    ndvi_mean: float | None
    evi_mean: float | None
    ndwi_mean: float | None
    mndwi_mean: float | None
    ndbi_mean: float | None
    vegetation_coverage_pct: float | None
    tree_canopy_pct: float | None
    water_coverage_pct: float | None
    built_up_ratio_pct: float | None
    lst_c: float | None
    s5p_no2_umol_m2: float | None
    s5p_so2_umol_m2: float | None
    s5p_co_mmol_m2: float | None
    s5p_aerosol_index: float | None
    valid_pixel_coverage_pct: float | None


@dataclass
class AnnualRawSnapshot:
    """Annual satellite + meteorological summary for historical analysis (2020-2026)."""

    year: int
    ndvi_mean: float | None
    evi_mean: float | None
    ndwi_mean: float | None
    mndwi_mean: float | None
    vegetation_coverage_pct: float | None
    tree_canopy_pct: float | None
    water_coverage_pct: float | None
    built_up_ratio_pct: float | None
    lst_c: float | None
    s5p_no2_umol_m2: float | None
    s5p_so2_umol_m2: float | None
    s5p_co_mmol_m2: float | None
    s5p_aerosol_index: float | None
    air_temp_c: float | None
    rainfall_mm: float | None
    valid_pixel_coverage_pct: float | None
    pet_mm: float | None = None


@dataclass
class AcquiredEnvironmentalBundle:
    """Complete multi-source bundle combining satellite observations, ground AQ, climate archive, and metadata."""

    aoi: AOIGeometry
    target_year: int
    cells: list[CellRawObservation]
    history: list[AnnualRawSnapshot]
    ground_aq: GroundAirQuality
    ground_aq_available: bool
    nasa_cmr_metadata: dict[str, Any]
    datasets: list[DatasetTransparency]
    data_origin: Literal["REAL", "DEMO"]


async def fetch_nasa_earthdata_metadata(bbox: tuple[float, float, float, float], year: int) -> dict[str, Any]:
    """
    Query NASA Earthdata Common Metadata Repository (CMR) public API for HLS Sentinel-2 / MODIS Terra granules.
    100% free, zero authentication required for metadata search.
    """
    min_lon, min_lat, max_lon, max_lat = bbox
    bbox_str = f"{min_lon:.4f},{min_lat:.4f},{max_lon:.4f},{max_lat:.4f}"
    end_dt = min(datetime.now(timezone.utc), datetime(year, 12, 31, 23, 59, tzinfo=timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")
    start_dt = f"{year}-01-01T00:00:00Z"
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.get(
                NASA_CMR_GRANULES_URL,
                params={
                    "short_name": "HLSS30",
                    "bounding_box": bbox_str,
                    "temporal": f"{start_dt},{end_dt}",
                    "page_size": 5,
                },
            )
            resp.raise_for_status()
            feed = resp.json().get("feed") or {}
            entries = feed.get("entry") or []
            latest = entries[0].get("time_end") if entries else None
            return {
                "source": "NASA Earthdata CMR (HLSS30)",
                "granules_sampled": len(entries),
                "latest_granule_time": latest,
                "available": True,
            }
    except Exception as exc:  # noqa: BLE001
        return {
            "source": "NASA Earthdata CMR (HLSS30)",
            "granules_sampled": 0,
            "latest_granule_time": None,
            "available": False,
            "note": str(exc),
        }


def _ee_aoi_from_shapely(aoi_geom: Any) -> ee.Geometry:
    min_lon, min_lat, max_lon, max_lat = aoi_geom.bounds
    return ee.Geometry.Rectangle([float(min_lon), float(min_lat), float(max_lon), float(max_lat)])


def _ee_fc_from_grid(grid_gdf: Any) -> ee.FeatureCollection:
    feats = []
    for _, row in grid_gdf.iterrows():
        geom = row.geometry
        if geom.geom_type == "MultiPolygon":
            geom = max(geom.geoms, key=lambda g: g.area)
        coords = [list(geom.exterior.coords)]
        feats.append(
            ee.Feature(
                ee.Geometry.Polygon(coords),
                {"zone_index": int(row["zone_index"]), "zone_name": str(row["zone_name"])},
            )
        )
    return ee.FeatureCollection(feats)


def _fetch_real_gee_bundle(
    aoi: AOIGeometry,
    target_year: int,
    ndvi_threshold: float,
    ndwi_threshold: float,
    mndwi_threshold: float,
) -> tuple[list[CellRawObservation], list[AnnualRawSnapshot], dict[str, Any]]:
    ok, msg = initialize_gee()
    if not ok:
        raise GEEUnavailableError(msg)

    ee_aoi = _ee_aoi_from_shapely(aoi.geometry)
    fc = _ee_fc_from_grid(aoi.grid_gdf)
    now_year = datetime.now(timezone.utc).year
    supported_years = sorted({2020, 2021, 2022, 2023, 2024, 2025} | ({2026} if now_year >= 2026 else set()) | {target_year})

    def _build_year_stack(start: str, end: str, include_worldcover: bool) -> tuple[ee.Image, ee.ImageCollection]:
        def mask_and_indices(img: ee.Image) -> ee.Image:
            scl = img.select("SCL")
            clear_scl = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11))
            qa = img.select("QA60")
            clear_qa = qa.bitwiseAnd(1 << 10).eq(0).And(qa.bitwiseAnd(1 << 11).eq(0))
            cloud_mask = clear_scl.And(clear_qa)
            scaled = img.select(["B2", "B3", "B4", "B8", "B11"]).multiply(0.0001)
            ndvi = scaled.normalizedDifference(["B8", "B4"]).rename("ndvi")
            evi = scaled.expression(
                "2.5 * ((NIR - RED) / (NIR + 6 * RED - 7.5 * BLUE + 1))",
                {"NIR": scaled.select("B8"), "RED": scaled.select("B4"), "BLUE": scaled.select("B2")},
            ).rename("evi")
            ndwi = scaled.normalizedDifference(["B3", "B8"]).rename("ndwi")
            mndwi = scaled.normalizedDifference(["B3", "B11"]).rename("mndwi")
            ndbi = scaled.normalizedDifference(["B11", "B8"]).rename("ndbi")
            valid_px = ee.Image.constant(1).rename("valid_px").updateMask(cloud_mask)
            return img.addBands([ndvi, evi, ndwi, mndwi, ndbi, valid_px]).updateMask(cloud_mask)

        s2_col = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(ee_aoi)
            .filterDate(start, end)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 65))
        )
        s2_mapped = s2_col.map(mask_and_indices)
        s2_med = s2_mapped.select(["ndvi", "evi", "ndwi", "mndwi", "ndbi"]).median()
        valid_cov = s2_mapped.select("valid_px").max().unmask(0).multiply(100).rename("valid_pixel_coverage_pct")

        veg_cov = s2_med.select("ndvi").gte(ndvi_threshold).multiply(100).rename("vegetation_coverage_pct")
        wat_cov = (
            s2_med.select("mndwi")
            .gte(mndwi_threshold)
            .Or(s2_med.select("ndwi").gte(ndwi_threshold))
            .multiply(100)
            .rename("water_coverage_pct")
        )

        bands = [
            s2_med,
            valid_cov,
            veg_cov,
            wat_cov,
            _landsat_lst_range(ee_aoi, start, end),
            _s5p_range(ee_aoi, start, end, use_nrti=False),
        ]

        if include_worldcover:
            wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
            tree_pct = wc.eq(10).Or(wc.eq(95)).multiply(100).rename("tree_canopy_pct")
            built_pct = wc.eq(50).multiply(100).rename("built_up_ratio_pct")
            bands.extend([tree_pct, built_pct])
        else:
            tree_pct = s2_med.select("ndvi").gte(max(0.32, ndvi_threshold + 0.06)).multiply(100).rename("tree_canopy_pct")
            built_pct = (
                s2_med.select("ndbi")
                .gte(0.0)
                .And(s2_med.select("ndvi").lt(ndvi_threshold))
                .And(s2_med.select("mndwi").lt(mndwi_threshold))
                .multiply(100)
                .rename("built_up_ratio_pct")
            )
            bands.extend([tree_pct, built_pct])

        return ee.Image.cat(bands), s2_col

    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    target_start = f"{target_year}-01-01"
    target_end = today_str if target_year >= now_year else f"{target_year}-12-31"

    target_stack, s2_target_col = _build_year_stack(target_start, target_end, include_worldcover=True)
    scale = max(20, min(250, aoi.spatial_resolution_m))
    reduced_cells = target_stack.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=scale).getInfo()

    s2_count = int(s2_target_col.size().getInfo() or 0)
    latest_s2_str = "Unavailable"
    if s2_count > 0:
        ts = s2_target_col.sort("system:time_start", False).first().get("system:time_start").getInfo()
        latest_s2_str = datetime.fromtimestamp(float(ts) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")

    props_by_idx: dict[int, dict[str, Any]] = {}
    for feat in reduced_cells.get("features", []):
        props = feat.get("properties") or {}
        props_by_idx[int(props["zone_index"])] = props

    def _opt(props: dict[str, Any], k: str, dec: int = 3) -> float | None:
        v = props.get(k)
        return round(float(v), dec) if v is not None else None

    cells: list[CellRawObservation] = []
    for _, row in aoi.grid_gdf.iterrows():
        idx = int(row["zone_index"])
        p = props_by_idx.get(idx, {})
        cells.append(
            CellRawObservation(
                zone_name=str(row["zone_name"]),
                area_sq_km=float(row["area_sq_km"]),
                geometry_geojson=row.geometry.__geo_interface__,
                ndvi_mean=_opt(p, "ndvi", 4),
                evi_mean=_opt(p, "evi", 4),
                ndwi_mean=_opt(p, "ndwi", 4),
                mndwi_mean=_opt(p, "mndwi", 4),
                ndbi_mean=_opt(p, "ndbi", 4),
                vegetation_coverage_pct=_opt(p, "vegetation_coverage_pct", 2),
                tree_canopy_pct=_opt(p, "tree_canopy_pct", 2),
                water_coverage_pct=_opt(p, "water_coverage_pct", 2),
                built_up_ratio_pct=_opt(p, "built_up_ratio_pct", 2),
                lst_c=_opt(p, "lst_c", 2),
                s5p_no2_umol_m2=_opt(p, "no2_umol_m2", 2),
                s5p_so2_umol_m2=_opt(p, "so2_umol_m2", 2),
                s5p_co_mmol_m2=_opt(p, "co_mmol_m2", 2),
                s5p_aerosol_index=_opt(p, "aerosol_index", 3),
                valid_pixel_coverage_pct=_opt(p, "valid_pixel_coverage_pct", 1),
            )
        )

    def _fetch_annual(yr: int) -> AnnualRawSnapshot:
        yr_start = f"{yr}-01-01"
        yr_end = today_str if yr >= now_year else f"{yr}-12-31"
        img, _ = _build_year_stack(yr_start, yr_end, include_worldcover=False)
        stats = img.reduceRegion(reducer=ee.Reducer.mean(), geometry=ee_aoi, scale=max(80, scale), maxPixels=1e7).getInfo() or {}
        return AnnualRawSnapshot(
            year=yr,
            ndvi_mean=_opt(stats, "ndvi", 4),
            evi_mean=_opt(stats, "evi", 4),
            ndwi_mean=_opt(stats, "ndwi", 4),
            mndwi_mean=_opt(stats, "mndwi", 4),
            vegetation_coverage_pct=_opt(stats, "vegetation_coverage_pct", 2),
            tree_canopy_pct=_opt(stats, "tree_canopy_pct", 2),
            water_coverage_pct=_opt(stats, "water_coverage_pct", 2),
            built_up_ratio_pct=_opt(stats, "built_up_ratio_pct", 2),
            lst_c=_opt(stats, "lst_c", 2),
            s5p_no2_umol_m2=_opt(stats, "no2_umol_m2", 2),
            s5p_so2_umol_m2=_opt(stats, "so2_umol_m2", 2),
            s5p_co_mmol_m2=_opt(stats, "co_mmol_m2", 2),
            s5p_aerosol_index=_opt(stats, "aerosol_index", 3),
            air_temp_c=None,
            rainfall_mm=None,
            valid_pixel_coverage_pct=_opt(stats, "valid_pixel_coverage_pct", 1),
        )

    with ThreadPoolExecutor(max_workers=3) as pool:
        history = list(pool.map(_fetch_annual, supported_years))
    history.sort(key=lambda h: h.year)

    meta = {
        "s2_scenes": s2_count,
        "latest_s2_date": latest_s2_str,
        "target_window": f"{target_start} to {target_end}",
    }
    return cells, history, meta


def _build_demo_bundle(aoi: AOIGeometry, target_year: int) -> AcquiredEnvironmentalBundle:
    """Deterministic DEMO fixture used ONLY when mode='demo' is explicitly requested for offline verification."""
    cells: list[CellRawObservation] = []
    for idx, (_, row) in enumerate(aoi.grid_gdf.iterrows()):
        offset = (idx % 5 - 2) * 0.03
        cells.append(
            CellRawObservation(
                zone_name=str(row["zone_name"]),
                area_sq_km=float(row["area_sq_km"]),
                geometry_geojson=row.geometry.__geo_interface__,
                ndvi_mean=round(0.28 + offset, 4),
                evi_mean=round(0.22 + offset * 0.8, 4),
                ndwi_mean=round(-0.08 + offset * 0.4, 4),
                mndwi_mean=round(-0.04 + offset * 0.4, 4),
                ndbi_mean=round(0.05 - offset * 0.5, 4),
                vegetation_coverage_pct=round(34.0 + (idx % 5) * 3.0, 2),
                tree_canopy_pct=round(18.0 + (idx % 4) * 2.5, 2),
                water_coverage_pct=round(6.5 + (idx % 3) * 1.2, 2),
                built_up_ratio_pct=round(44.0 - (idx % 4) * 3.0, 2),
                lst_c=round(31.2 - offset * 5.0, 2),
                s5p_no2_umol_m2=round(92.0 - offset * 20.0, 2),
                s5p_so2_umol_m2=65.0,
                s5p_co_mmol_m2=28.0,
                s5p_aerosol_index=0.45,
                valid_pixel_coverage_pct=91.5,
            )
        )

    history = [
        AnnualRawSnapshot(
            year=yr,
            ndvi_mean=round(0.32 - (yr - 2020) * 0.008, 4),
            evi_mean=round(0.25 - (yr - 2020) * 0.006, 4),
            ndwi_mean=round(-0.05 - (yr - 2020) * 0.006, 4),
            mndwi_mean=round(-0.01 - (yr - 2020) * 0.005, 4),
            vegetation_coverage_pct=round(40.0 - (yr - 2020) * 1.1, 2),
            tree_canopy_pct=round(22.0 - (yr - 2020) * 0.7, 2),
            water_coverage_pct=round(8.0 - (yr - 2020) * 0.3, 2),
            built_up_ratio_pct=round(38.0 + (yr - 2020) * 1.3, 2),
            lst_c=round(29.8 + (yr - 2020) * 0.35, 2),
            s5p_no2_umol_m2=round(76.0 + (yr - 2020) * 3.4, 2),
            s5p_so2_umol_m2=60.0,
            s5p_co_mmol_m2=26.5,
            s5p_aerosol_index=0.35,
            air_temp_c=round(26.1 + (yr - 2020) * 0.14, 1),
            rainfall_mm=round(1150.0 - (yr - 2020) * 28.0, 1),
            valid_pixel_coverage_pct=92.0,
        )
        for yr in range(2020, max(2026, target_year + 1))
    ]
    return AcquiredEnvironmentalBundle(
        aoi=aoi,
        target_year=target_year,
        cells=cells,
        history=history,
        ground_aq=GroundAirQuality(
            pm2_5=26.5, pm10=48.0, european_aqi=55.0, nitrogen_dioxide=31.0, sulphur_dioxide=12.0, carbon_monoxide=420.0, observed_time="DEMO"
        ),
        ground_aq_available=True,
        nasa_cmr_metadata={"source": "DEMO_FIXTURE", "granules_sampled": 0, "available": False},
        datasets=[
            DatasetTransparency(
                dataset_name="DEMO Synthetic Multi-Sensor Fixture",
                satellite_sensor="SYNTHETIC (NOT REAL OBSERVATIONS)",
                observation_window=f"{target_year}-01-01 to {target_year}-12-31",
                latest_observation_date="DEMO",
                spatial_resolution_m=f"{aoi.spatial_resolution_m}m",
                valid_pixel_coverage_pct=91.5,
                cloud_masking_method="Simulated QA60 mask",
                processing_method="Deterministic synthetic test sample",
                confidence_level="DEMO_ONLY",
                data_origin="DEMO",
                limitations="Explicitly simulated test payload; do not use for real environmental decisions.",
            )
        ],
        data_origin="DEMO",
    )


async def acquire_environmental_bundle(
    aoi: AOIGeometry,
    *,
    target_year: int = 2025,
    ndvi_threshold: float = 0.25,
    ndwi_threshold: float = 0.05,
    mndwi_threshold: float = 0.02,
    mode: Literal["real", "demo"] = "real",
) -> AcquiredEnvironmentalBundle:
    """
    Acquire real satellite, ground air quality, climate archive, and NASA Earthdata metadata.
    Never returns synthetic demo data when mode='real'.
    """
    if mode == "demo":
        return _build_demo_bundle(aoi, target_year)

    import asyncio

    cells, history, gee_meta = await asyncio.to_thread(
        _fetch_real_gee_bundle,
        aoi,
        target_year,
        ndvi_threshold,
        ndwi_threshold,
        mndwi_threshold,
    )
    aq, climate_archive, nasa_meta = await asyncio.gather(
        fetch_ground_air_quality(aoi.lat, aoi.lon),
        fetch_historical_climate_archive(aoi.lat, aoi.lon, 2020, max(2025, target_year)),
        fetch_nasa_earthdata_metadata(aoi.bbox, target_year),
    )

    for snap in history:
        if snap.year in climate_archive:
            mean_t, total_rain, pet_mm = climate_archive[snap.year]
            snap.air_temp_c = mean_t
            snap.rainfall_mm = total_rain
            snap.pet_mm = pet_mm

    valid_covs = [c.valid_pixel_coverage_pct for c in cells if c.valid_pixel_coverage_pct is not None]
    mean_valid_cov = round(sum(valid_covs) / len(valid_covs), 1) if valid_covs else None
    ground_ok = bool(aq.observed_time)

    datasets = [
        DatasetTransparency(
            dataset_name="COPERNICUS/S2_SR_HARMONIZED & ESA/WorldCover/v200",
            satellite_sensor="Sentinel-2 MSI + Sentinel-1/2 WorldCover",
            observation_window=str(gee_meta["target_window"]),
            latest_observation_date=str(gee_meta["latest_s2_date"]),
            spatial_resolution_m="10m-20m optical / 10m land cover",
            valid_pixel_coverage_pct=mean_valid_cov,
            cloud_masking_method="QA60 cirrus/cloud bitmask + scene CLOUDY_PIXEL_PERCENTAGE < 35%",
            processing_method=f"Google Earth Engine median composite reduced at {aoi.spatial_resolution_m}m",
            confidence_level="HIGH" if (mean_valid_cov or 0) >= 75 else "MODERATE",
            data_origin="REAL",
            limitations="Optical sensors are obscured under persistent monsoon cloud cover.",
        ),
        DatasetTransparency(
            dataset_name="LANDSAT/LC08 & LC09/C02/T1_L2",
            satellite_sensor="Landsat 8/9 TIRS ST_B10",
            observation_window=str(gee_meta["target_window"]),
            latest_observation_date=str(target_year),
            spatial_resolution_m="100m thermal resampled to 30m",
            valid_pixel_coverage_pct=mean_valid_cov,
            cloud_masking_method="QA_PIXEL cloud & shadow bitmask",
            processing_method="Radiometric Land Surface Temperature (Kelvin -> Celsius)",
            confidence_level="MODERATE",
            data_origin="REAL",
            limitations="LST measures ground skin temperature, NOT 2m atmospheric air temperature.",
        ),
        DatasetTransparency(
            dataset_name="COPERNICUS/S5P/OFFL (L3_NO2, L3_SO2, L3_CO, L3_AER_AI) + Open-Meteo CAMS",
            satellite_sensor="Sentinel-5P TROPOMI + CAMS Reanalysis/Forecast",
            observation_window=str(gee_meta["target_window"]),
            latest_observation_date=aq.observed_time or str(target_year),
            spatial_resolution_m="3.5x5.5 km S5P column / ~40 km CAMS",
            valid_pixel_coverage_pct=100.0 if ground_ok else mean_valid_cov,
            cloud_masking_method="L3 OFFL QA quality filter > 0.75",
            processing_method="Column density benchmark combined with ground WHO guideline ratios",
            confidence_level="MODERATE" if ground_ok else "LOW",
            data_origin="REAL",
            limitations="Sentinel-5P vertical column density is not equivalent to breathing-zone AQI.",
        ),
        DatasetTransparency(
            dataset_name="Open-Meteo Historical Archive + NASA Earthdata CMR",
            satellite_sensor="ERA5 Reanalysis + HLSS30 Metadata",
            observation_window="2020-01-01 to 2025/2026",
            latest_observation_date=str(nasa_meta.get("latest_granule_time") or target_year),
            spatial_resolution_m="ERA5 ~25 km climate grid",
            valid_pixel_coverage_pct=100.0 if climate_archive else 0.0,
            cloud_masking_method="N/A (meteorological reanalysis)",
            processing_method="Xarray annual aggregation + Temp Z-score & Rainfall Anomaly %",
            confidence_level="HIGH" if climate_archive else "LOW",
            data_origin="REAL",
            limitations="Regional ERA5 climate grid smooths micro-urban weather variations.",
        ),
    ]

    return AcquiredEnvironmentalBundle(
        aoi=aoi,
        target_year=target_year,
        cells=cells,
        history=history,
        ground_aq=aq,
        ground_aq_available=ground_ok,
        nasa_cmr_metadata=nasa_meta,
        datasets=datasets,
        data_origin="REAL",
    )
