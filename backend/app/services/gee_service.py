"""Google Earth Engine satellite processing service (Sentinel-2, Landsat, Sentinel-5P)."""
import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any
import ee
from app.config import settings
from app.schemas import HistoricalPoint, SatellitePassInfo, SpectralMetrics
from app.services.geospatial import build_zone_grid
from app.services.ml_models import model_suite, reconcile_land_cover_ratios


class GEEUnavailableError(RuntimeError):
    """Raised when Google Earth Engine is not authenticated or configured."""


_gee_initialized = False


def initialize_gee() -> tuple[bool, str]:
    """Initialize Google Earth Engine using configured project and credentials."""
    global _gee_initialized
    project = settings.gee_project_id.strip()
    if not project or project == "your-gee-cloud-project-id":
        return False, (
            "GEE_PROJECT_ID is not set in backend/.env. "
            "Register a free Google Earth Engine Cloud project, run `earthengine authenticate`, "
            "and set GEE_PROJECT_ID."
        )

    if _gee_initialized:
        return True, f"Google Earth Engine initialized (project: {project})"

    try:
        key_path = settings.gee_service_account_key.strip()
        raw_creds = settings.gee_credentials_json.strip()
        if key_path:
            creds = ee.ServiceAccountCredentials(None, key_file=key_path)
            ee.Initialize(credentials=creds, project=project)
        elif raw_creds:
            decoded = raw_creds
            if not decoded.startswith("{"):
                decoded = base64.b64decode(decoded).decode("utf-8")
            cred_obj = json.loads(decoded)
            if cred_obj.get("type") == "service_account":
                creds = ee.ServiceAccountCredentials(cred_obj["client_email"], key_data=decoded)
                ee.Initialize(credentials=creds, project=project)
            else:
                from google.oauth2.credentials import Credentials

                creds = Credentials(
                    None,
                    refresh_token=cred_obj["refresh_token"],
                    token_uri=cred_obj.get("token_uri") or ee.oauth.TOKEN_URI,
                    client_id=cred_obj.get("client_id") or ee.oauth.CLIENT_ID,
                    client_secret=cred_obj.get("client_secret") or ee.oauth.CLIENT_SECRET,
                    scopes=cred_obj.get("scopes") or ee.oauth.SCOPES,
                )
                ee.Initialize(credentials=creds, project=project)
        else:
            ee.Initialize(project=project)
        _gee_initialized = True
        return True, f"Google Earth Engine initialized (project: {project})"
    except Exception as exc:  # noqa: BLE001
        return False, (
            f"Google Earth Engine authentication required ({exc}). "
            "Run `d:\\planetIQ\\backend\\.venv\\Scripts\\earthengine.exe authenticate` "
            "and ensure GEE_PROJECT_ID is set in backend/.env."
        )


def _s2_composite_range(aoi: ee.Geometry, start: str, end: str, max_cloud: int = 65) -> ee.Image:
    """Build Sentinel-2 SR composite with SCL cloud/shadow/cirrus pixel masking and NDVI/EVI/NDWI/MNDWI/NDBI."""
    def mask_and_indices(img: ee.Image) -> ee.Image:
        scl = img.select("SCL")
        # SCL: 3=cloud shadow, 8=cloud med, 9=cloud high, 10=cirrus, 11=snow/ice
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
        return img.addBands([ndvi, evi, ndwi, mndwi, ndbi]).updateMask(cloud_mask)

    col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloud))
        .map(mask_and_indices)
    )
    return col.select(["ndvi", "evi", "ndwi", "mndwi", "ndbi"]).median()


def _landsat_lst_range(aoi: ee.Geometry, start: str, end: str) -> ee.Image:
    """Compute Landsat 8/9 Land Surface Temperature in Celsius."""
    def prep_lst(img: ee.Image) -> ee.Image:
        qa = img.select("QA_PIXEL")
        clear = qa.bitwiseAnd(1 << 3).eq(0).And(qa.bitwiseAnd(1 << 4).eq(0))
        lst_c = img.select("ST_B10").multiply(0.00341802).add(149.0).subtract(273.15).rename("lst_c")
        return lst_c.updateMask(clear)

    l8 = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").filterBounds(aoi).filterDate(start, end).map(prep_lst)
    l9 = ee.ImageCollection("LANDSAT/LC09/C02/T1_L2").filterBounds(aoi).filterDate(start, end).map(prep_lst)
    return l8.merge(l9).median()


def _s5p_range(aoi: ee.Geometry, start: str, end: str, use_nrti: bool = False) -> ee.Image:
    """Aggregate Sentinel-5P TROPOMI NO2, SO2, CO, and Absorbing Aerosol Index."""
    tier = "NRTI" if use_nrti else "OFFL"
    no2 = (
        ee.ImageCollection(f"COPERNICUS/S5P/{tier}/L3_NO2")
        .filterBounds(aoi)
        .filterDate(start, end)
        .select("tropospheric_NO2_column_number_density")
        .mean()
        .multiply(1e6)
        .rename("no2_umol_m2")
    )
    so2 = (
        ee.ImageCollection(f"COPERNICUS/S5P/{tier}/L3_SO2")
        .filterBounds(aoi)
        .filterDate(start, end)
        .select("SO2_column_number_density")
        .mean()
        .multiply(1e6)
        .rename("so2_umol_m2")
    )
    co = (
        ee.ImageCollection(f"COPERNICUS/S5P/{tier}/L3_CO")
        .filterBounds(aoi)
        .filterDate(start, end)
        .select("CO_column_number_density")
        .mean()
        .multiply(1e3)
        .rename("co_mmol_m2")
    )
    aer = (
        ee.ImageCollection(f"COPERNICUS/S5P/{tier}/L3_AER_AI")
        .filterBounds(aoi)
        .filterDate(start, end)
        .select("absorbing_aerosol_index")
        .mean()
        .rename("aerosol_index")
    )
    return ee.Image.cat([no2, so2, co, aer])


def _worldcover_ratios() -> ee.Image:
    """Fallback 10m ESA WorldCover v200 (2021 baseline) percentage bands when Dynamic World has no scenes."""
    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    tree_pct = wc.eq(10).Or(wc.eq(95)).multiply(100).rename("tree_ratio_pct")
    water_pct = wc.eq(80).Or(wc.eq(90)).multiply(100).rename("water_ratio_pct")
    built_pct = wc.eq(50).multiply(100).rename("built_ratio_pct")
    return ee.Image.cat([tree_pct, water_pct, built_pct]).toFloat()


def _dynamic_world_ratios(aoi: ee.Geometry, start: str, end: str) -> ee.Image:
    """Return 10m Google Dynamic World V1 annual discrete class ratios (0 or 100) for tree, water, and built."""
    dw = ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1").filterBounds(aoi).filterDate(start, end)
    lbl = dw.select("label").mode()
    tree_pct = lbl.eq(1).multiply(100).rename("tree_ratio_pct")
    water_pct = lbl.eq(0).multiply(100).rename("water_ratio_pct")
    built_pct = lbl.eq(6).multiply(100).rename("built_ratio_pct")
    dw_img = ee.Image.cat([tree_pct, water_pct, built_pct]).toFloat()
    return ee.Image(ee.Algorithms.If(dw.size().gt(0), dw_img, _worldcover_ratios()))


def _combined_stack_range(
    aoi: ee.Geometry,
    start: str,
    end: str,
    use_nrti: bool = False,
    max_cloud: int = 45,
) -> ee.Image:
    s2 = _s2_composite_range(aoi, start, end, max_cloud=max_cloud)
    bands = [
        s2,
        _landsat_lst_range(aoi, start, end),
        _s5p_range(aoi, start, end, use_nrti=use_nrti),
        _dynamic_world_ratios(aoi, start, end),
    ]
    return ee.Image.cat(bands)


def _props_to_metrics(props: dict[str, Any]) -> SpectralMetrics:
    def f(key: str, default: float) -> float:
        val = props.get(key)
        return float(val) if val is not None else default

    ndbi = f("ndbi", 0.0)
    raw_built = max(0.0, min(100.0, f("built_ratio_pct", max(2.0, min(98.0, (ndbi + 0.35) / 0.70 * 100.0)))))
    raw_tree = max(0.0, min(100.0, f("tree_ratio_pct", 0.0)))
    raw_water = max(0.0, min(100.0, f("water_ratio_pct", 0.0)))
    tree_r, water_r, built_r, other_r = reconcile_land_cover_ratios(raw_tree, raw_water, raw_built)
    urban_fraction = max(0.02, min(0.98, built_r / 100.0 if built_r > 0 else (ndbi + 0.35) / 0.70))
    return SpectralMetrics(
        ndvi=round(f("ndvi", 0.25), 4),
        evi=round(f("evi", 0.20), 4),
        ndwi=round(f("ndwi", -0.10), 4),
        mndwi=round(f("mndwi", -0.12), 4),
        lst_c=round(f("lst_c", 29.0), 2),
        no2_umol_m2=round(max(0.0, f("no2_umol_m2", 45.0)), 2),
        so2_umol_m2=round(max(0.0, f("so2_umol_m2", 60.0)), 2),
        co_mmol_m2=round(max(0.0, f("co_mmol_m2", 26.0)), 2),
        aerosol_index=round(f("aerosol_index", 0.2), 3),
        urban_fraction=round(urban_fraction, 3),
        tree_ratio_pct=tree_r,
        water_ratio_pct=water_r,
        built_ratio_pct=built_r,
        other_ratio_pct=other_r,
    )


def _grid_to_ee_fc(grid_gdf: Any) -> ee.FeatureCollection:
    ee_features = []
    for _, row in grid_gdf.iterrows():
        coords = [list(row.geometry.exterior.coords)]
        ee_features.append(
            ee.Feature(
                ee.Geometry.Polygon(coords),
                {"zone_index": int(row["zone_index"]), "zone_name": str(row["zone_name"])},
            )
        )
    return ee.FeatureCollection(ee_features)


def compute_aoi_mean_metrics(zone_metrics: list[SpectralMetrics]) -> SpectralMetrics:
    """Compute exact spatial average SpectralMetrics across all equal-area grid cells."""
    n = max(1, len(zone_metrics))
    avg = lambda attr: sum(float(getattr(m, attr)) for m in zone_metrics) / n
    tree_r, water_r, built_r, other_r = reconcile_land_cover_ratios(
        avg("tree_ratio_pct"), avg("water_ratio_pct"), avg("built_ratio_pct")
    )
    return SpectralMetrics(
        ndvi=round(avg("ndvi"), 4),
        evi=round(avg("evi"), 4),
        ndwi=round(avg("ndwi"), 4),
        mndwi=round(avg("mndwi"), 4),
        lst_c=round(avg("lst_c"), 2),
        no2_umol_m2=round(avg("no2_umol_m2"), 2),
        so2_umol_m2=round(avg("so2_umol_m2"), 2),
        co_mmol_m2=round(avg("co_mmol_m2"), 2),
        aerosol_index=round(avg("aerosol_index"), 3),
        urban_fraction=round(max(0.02, min(0.98, avg("urban_fraction"))), 3),
        tree_ratio_pct=tree_r,
        water_ratio_pct=water_r,
        built_ratio_pct=built_r,
        other_ratio_pct=other_r,
    )


def fetch_location_satellite_data(
    lat: float,
    lon: float,
    radius_km: float = 1.0,
    target_year: int = 2025,
) -> tuple[Any, list[SpectralMetrics], list[HistoricalPoint], str]:
    """Query GEE for sub-zone metrics, annual Dynamic World 10m ratios, RGB tiles, and consistent history."""
    ok, msg = initialize_gee()
    if not ok:
        raise GEEUnavailableError(msg)

    grid_gdf = build_zone_grid(lat, lon, radius_km=radius_km, grid_size=5)
    fc = _grid_to_ee_fc(grid_gdf)
    study_geom = fc.geometry().dissolve()

    start, end = f"{target_year}-01-01", f"{target_year}-12-31"
    stack = _combined_stack_range(study_geom, start, end)
    reduced = stack.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=30).getInfo()

    zone_metrics_by_idx: dict[int, SpectralMetrics] = {}
    for feat in reduced.get("features", []):
        props = feat.get("properties") or {}
        idx = int(props["zone_index"])
        zone_metrics_by_idx[idx] = _props_to_metrics(props)

    zone_metrics = [zone_metrics_by_idx[i] for i in range(len(grid_gdf))]
    aoi_target_metrics = compute_aoi_mean_metrics(zone_metrics)

    # Generate live Sentinel-2 true-color RGB satellite tile URL for MapLibre
    s2_rgb = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(study_geom)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 25))
        .median()
    )
    satellite_tile_url = ""
    try:
        map_id = s2_rgb.getMapId({"bands": ["B4", "B3", "B2"], "min": 200, "max": 2800, "gamma": 1.3})
        satellite_tile_url = str(map_id["tile_fetcher"].url_format)
    except Exception:  # noqa: BLE001
        satellite_tile_url = ""

    prior_years = [yr for yr in sorted({2020, 2021, 2022, 2023, 2024, target_year}) if yr != target_year]

    def _fetch_year(yr: int) -> HistoricalPoint:
        yr_stats = _combined_stack_range(study_geom, f"{yr}-01-01", f"{yr}-12-31").reduceRegion(
            reducer=ee.Reducer.mean(), geometry=study_geom, scale=40, maxPixels=1e7
        ).getInfo()
        m = _props_to_metrics(yr_stats or {})
        scores, _ = model_suite.evaluate(m)
        return HistoricalPoint(
            year=yr,
            ndvi=m.ndvi,
            evi=m.evi,
            ndwi=m.ndwi,
            mndwi=m.mndwi,
            lst_c=m.lst_c,
            no2_umol_m2=m.no2_umol_m2,
            so2_umol_m2=m.so2_umol_m2,
            co_mmol_m2=m.co_mmol_m2,
            aerosol_index=m.aerosol_index,
            urban_fraction=m.urban_fraction,
            tree_ratio_pct=m.tree_ratio_pct,
            water_ratio_pct=m.water_ratio_pct,
            built_ratio_pct=m.built_ratio_pct,
            other_ratio_pct=m.other_ratio_pct,
            water_score=scores.water_score,
            vegetation_score=scores.vegetation_score,
            pollution_score=scores.pollution_score,
            health_score=scores.health_score,
        )

    with ThreadPoolExecutor(max_workers=3) as pool:
        history = list(pool.map(_fetch_year, prior_years))

    target_scores, _ = model_suite.evaluate(aoi_target_metrics)
    history.append(
        HistoricalPoint(
            year=target_year,
            ndvi=aoi_target_metrics.ndvi,
            evi=aoi_target_metrics.evi,
            ndwi=aoi_target_metrics.ndwi,
            mndwi=aoi_target_metrics.mndwi,
            lst_c=aoi_target_metrics.lst_c,
            no2_umol_m2=aoi_target_metrics.no2_umol_m2,
            so2_umol_m2=aoi_target_metrics.so2_umol_m2,
            co_mmol_m2=aoi_target_metrics.co_mmol_m2,
            aerosol_index=aoi_target_metrics.aerosol_index,
            urban_fraction=aoi_target_metrics.urban_fraction,
            tree_ratio_pct=aoi_target_metrics.tree_ratio_pct,
            water_ratio_pct=aoi_target_metrics.water_ratio_pct,
            built_ratio_pct=aoi_target_metrics.built_ratio_pct,
            other_ratio_pct=aoi_target_metrics.other_ratio_pct,
            water_score=target_scores.water_score,
            vegetation_score=target_scores.vegetation_score,
            pollution_score=target_scores.pollution_score,
            health_score=target_scores.health_score,
        )
    )
    history.sort(key=lambda pt: pt.year)

    return grid_gdf, zone_metrics, history, satellite_tile_url


def _latest_pass_meta(collection_id: str, aoi: ee.Geometry, start: str, end: str, label: str) -> SatellitePassInfo:
    col = ee.ImageCollection(collection_id).filterBounds(aoi).filterDate(start, end)
    count = int(col.size().getInfo() or 0)
    if count == 0:
        return SatellitePassInfo(sensor=label, latest_acquisition="No clear scenes in window", scenes_found=0)
    latest_ts = col.sort("system:time_start", False).first().get("system:time_start").getInfo()
    dt = datetime.fromtimestamp(float(latest_ts) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return SatellitePassInfo(sensor=label, latest_acquisition=dt, scenes_found=count)


def fetch_live_detection(
    lat: float,
    lon: float,
    radius_km: float = 1.0,
    window_days: int = 30,
) -> tuple[Any, list[SpectralMetrics], list[SpectralMetrics], list[SatellitePassInfo]]:
    """Compare latest near-real-time GEE window against the same seasonal window one year ago."""
    ok, msg = initialize_gee()
    if not ok:
        raise GEEUnavailableError(msg)

    now = datetime.now(timezone.utc)
    recent_end = (now + timedelta(days=1)).strftime("%Y-%m-%d")
    recent_start = (now - timedelta(days=window_days)).strftime("%Y-%m-%d")

    base_end = (now - timedelta(days=364)).strftime("%Y-%m-%d")
    base_start = (now - timedelta(days=365 + window_days)).strftime("%Y-%m-%d")

    grid_gdf = build_zone_grid(lat, lon, radius_km=radius_km)
    aoi = ee.Geometry.Point([lon, lat]).buffer(radius_km * 1200)
    fc = _grid_to_ee_fc(grid_gdf)

    passes = [
        _latest_pass_meta("COPERNICUS/S2_SR_HARMONIZED", aoi, recent_start, recent_end, "Sentinel-2 SR"),
        _latest_pass_meta("COPERNICUS/S5P/NRTI/L3_NO2", aoi, recent_start, recent_end, "Sentinel-5P NRTI"),
        _latest_pass_meta("LANDSAT/LC09/C02/T1_L2", aoi, recent_start, recent_end, "Landsat 9 C2"),
    ]

    recent_stack = _combined_stack_range(aoi, recent_start, recent_end, use_nrti=True, max_cloud=55)
    base_stack = _combined_stack_range(aoi, base_start, base_end, use_nrti=False, max_cloud=55)

    recent_reduced = recent_stack.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=100).getInfo()
    base_reduced = base_stack.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=100).getInfo()

    recent_by_idx = {
        int(f["properties"]["zone_index"]): _props_to_metrics(f.get("properties") or {})
        for f in recent_reduced.get("features", [])
    }
    base_by_idx = {
        int(f["properties"]["zone_index"]): _props_to_metrics(f.get("properties") or {})
        for f in base_reduced.get("features", [])
    }

    recent_list = [recent_by_idx[i] for i in range(len(grid_gdf))]
    base_list = [base_by_idx[i] for i in range(len(grid_gdf))]
    return grid_gdf, recent_list, base_list, passes
