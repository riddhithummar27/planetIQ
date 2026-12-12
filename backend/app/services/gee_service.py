"""Google Earth Engine satellite processing service (Sentinel-2, Landsat, Sentinel-5P)."""
import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import math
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


def _growing_season_range(year: int, lat: float) -> tuple[str, str, str]:
    """Return hemisphere-aware optical growing-season window plus human label."""
    if lat >= 52.0:
        return f"{year}-05-01", f"{year}-09-30", "Boreal/Sub-Arctic Growing Season (May-Sep)"
    if lat >= 15.0:
        return f"{year}-04-01", f"{year}-10-31", "Northern Growing Season (Apr-Oct)"
    if lat <= -15.0:
        return f"{year - 1}-10-01", f"{year}-04-30", "Southern Growing Season (Oct-Apr)"
    return f"{year}-01-01", f"{year}-12-31", "Tropical Perennial Cycle (Jan-Dec)"


def _s2_collection(aoi: ee.Geometry, start: str, end: str, max_cloud: int = 65) -> ee.ImageCollection:
    """Build Cloud Score+ linked Sentinel-2 SR collection with strict clear-sky mask and water proxies."""
    cs_plus = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED").filterBounds(aoi).filterDate(start, end)
    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloud))
        .linkCollection(cs_plus, ["cs_cdf"])
    )

    def mask_and_indices(img: ee.Image) -> ee.Image:
        scl = img.select("SCL")
        clear_scl = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11))
        qa = img.select("QA60")
        clear_qa = qa.bitwiseAnd(1 << 10).eq(0).And(qa.bitwiseAnd(1 << 11).eq(0))
        cs_mask = img.select("cs_cdf").gte(0.60)
        cloud_mask = clear_scl.And(clear_qa).And(cs_mask)
        scaled = img.select(["B2", "B3", "B4", "B5", "B8", "B11"]).multiply(0.0001)
        ndvi = scaled.normalizedDifference(["B8", "B4"]).rename("ndvi")
        evi = scaled.expression(
            "2.5 * ((NIR - RED) / (NIR + 6 * RED - 7.5 * BLUE + 1))",
            {"NIR": scaled.select("B8"), "RED": scaled.select("B4"), "BLUE": scaled.select("B2")},
        ).rename("evi")
        ndwi = scaled.normalizedDifference(["B3", "B8"]).rename("ndwi")
        mndwi = scaled.normalizedDifference(["B3", "B11"]).rename("mndwi")
        ndbi = scaled.normalizedDifference(["B11", "B8"]).rename("ndbi")
        ndci = scaled.normalizedDifference(["B5", "B4"]).rename("ndci")
        turb = scaled.select("B4").divide(scaled.select("B3").max(0.005)).rename("turbidity_raw")
        return img.addBands([ndvi, evi, ndwi, mndwi, ndbi, ndci, turb]).updateMask(cloud_mask)

    return s2.map(mask_and_indices)


def _s2_composite_range(aoi: ee.Geometry, start: str, end: str, max_cloud: int = 65) -> tuple[ee.Image, ee.ImageCollection]:
    col = _s2_collection(aoi, start, end, max_cloud=max_cloud)
    img = col.select(["ndvi", "evi", "ndwi", "mndwi", "ndbi", "ndci", "turbidity_raw"]).median()
    return img, col


CMIP6_ENSEMBLE_MODELS = [
    "ACCESS-CM2",
    "GFDL-ESM4",
    "EC-Earth3",
    "MRI-ESM2-0",
    "MPI-ESM1-2-HR",
    "CMCC-ESM2",
]


def scale_modis_ndvi(raw: float) -> float:
    """Convert raw MODIS MOD13Q1 NDVI integer value using USGS/NASA 0.0001 scale factor."""
    return round(float(raw) * 0.0001, 4)


def scale_modis_lst_c(raw: float) -> float:
    """Convert raw MODIS MOD11A2 LST_Day_1km Kelvin integer value (0.02 scale) to Celsius."""
    return round(float(raw) * 0.02 - 273.15, 2)


def convert_cmip6_pr_mm_yr(pr_kg_m2_s: float) -> float:
    """Convert CMIP6 precipitation flux (kg m-2 s-1) to annual precipitation (mm/year)."""
    return round(max(0.0, float(pr_kg_m2_s) * 86400.0 * 365.25), 1)


def compute_era5_water_balance_mm(total_precip_m: float, total_evap_m: float) -> tuple[float, float, float]:
    """
    Convert ECMWF ERA5-Land monthly precipitation and evaporation sums (in meters) to mm.
    In ERA5-Land, total_evaporation_sum is negative for outgoing evaporation flux, so
    ET_mm = max(0, -total_evap_m * 1000) and water_balance_mm = P_mm - ET_mm.
    """
    p_mm = max(0.0, float(total_precip_m) * 1000.0)
    et_mm = max(0.0, -float(total_evap_m) * 1000.0)
    return round(p_mm, 1), round(et_mm, 1), round(p_mm - et_mm, 1)


def _landsat_lst_collection(aoi: ee.Geometry, start: str, end: str) -> ee.ImageCollection:
    """Compute USGS Landsat 8/9 Collection 2 L2SP ST_B10 LST (C), skipping L2SR-only scenes."""
    def prep_lst(img: ee.Image) -> ee.Image:
        qa = img.select("QA_PIXEL")
        # Mask fill(0), dilated cloud(1), cirrus(2), cloud(3), cloud shadow(4) and absent ST_B10
        clear = qa.bitwiseAnd(31).eq(0).And(img.select("ST_B10").mask())
        lst_c = img.select("ST_B10").multiply(0.00341802).add(149.0).subtract(273.15).rename("lst_c")
        valid_temp = lst_c.gt(-45.0).And(lst_c.lt(75.0))
        return lst_c.updateMask(clear.And(valid_temp))

    l8 = (
        ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
        .filterBounds(aoi)
        .filterDate(start, end)
        .filter(ee.Filter.eq("PROCESSING_LEVEL", "L2SP"))
        .map(prep_lst)
    )
    l9 = (
        ee.ImageCollection("LANDSAT/LC09/C02/T1_L2")
        .filterBounds(aoi)
        .filterDate(start, end)
        .filter(ee.Filter.eq("PROCESSING_LEVEL", "L2SP"))
        .map(prep_lst)
    )
    return l8.merge(l9)


def _landsat_lst_range(aoi: ee.Geometry, start: str, end: str) -> tuple[ee.Image, ee.ImageCollection]:
    col = _landsat_lst_collection(aoi, start, end)
    return col.median(), col


def _s5p_range(aoi: ee.Geometry, start: str, end: str, use_nrti: bool = False) -> ee.Image:
    """Aggregate Sentinel-5P TROPOMI NO2 (HARP L2->L3 pre-filtered QA>=0.75 + cloud<0.30), SO2, CO, and AI."""
    tier = "NRTI" if use_nrti else "OFFL"

    def _mask_no2_cloud(img: ee.Image) -> ee.Image:
        cloud_ok = img.select("cloud_fraction").lt(0.30)
        qa_mask = ee.Image(
            ee.Algorithms.If(
                img.bandNames().contains("qa_value"),
                img.select("qa_value").gte(0.75).And(cloud_ok),
                cloud_ok,
            )
        )
        return img.updateMask(qa_mask)

    no2 = (
        ee.ImageCollection(f"COPERNICUS/S5P/{tier}/L3_NO2")
        .filterBounds(aoi)
        .filterDate(start, end)
        .map(_mask_no2_cloud)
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


def _fused_landcover_and_hydrology(
    aoi: ee.Geometry,
    start: str,
    end: str,
    s2_img: ee.Image,
    use_meta_canopy: bool = False,
) -> ee.Image:
    """
    Fuse Dynamic World V1 (10m) with ESA WorldCover v200, JRC Global Surface Water v1.4, and DEM
    elevation. When use_meta_canopy=True (target year only, never 2020-2025 history), cross-validates
    against Meta Global Canopy Height (.mosaic()) to recover urban tree pockets and suppress
    building/canopy shadows misclassified as water.
    """
    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    dw = ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1").filterBounds(aoi).filterDate(start, end)
    dw_lbl = ee.Image(ee.Algorithms.If(dw.size().gt(0), dw.select("label").mode(), ee.Image.constant(-1)))

    jrc = ee.Image("JRC/GSW1_4/GlobalSurfaceWater")
    jrc_occ = jrc.select("occurrence").unmask(0).rename("jrc_water_occurrence_pct")
    jrc_chg = jrc.select("change_abs").unmask(0).rename("jrc_water_change_pct")
    dem = ee.Image("USGS/GTOPO30").select("elevation").unmask(10)

    ndvi = s2_img.select("ndvi").unmask(0.0)
    mndwi = s2_img.select("mndwi").unmask(-0.3)
    ndbi = s2_img.select("ndbi").unmask(0.0)

    # Ocean / coastal seawater mask: sea-level persistent deep water (>90% occurrence at <=1m elevation)
    ocean_mask = dem.lte(1).And(wc.eq(80).Or(dw_lbl.eq(0))).And(jrc_occ.gte(90))
    ocean_pct = ocean_mask.multiply(100).rename("ocean_fraction_pct")

    meta_h = (
        ee.ImageCollection("projects/meta-forest-monitoring-okw37/assets/CanopyHeight")
        .mosaic()
        .select("cover_code")
        .unmask(0)
        if use_meta_canopy
        else ee.Image.constant(0)
    )
    meta_canopy_mask = meta_h.gte(2) if use_meta_canopy else ee.Image.constant(0)
    meta_pct = meta_canopy_mask.And(ocean_mask.Not()).multiply(100).rename("meta_canopy_pct")

    # Suppress shadow-as-water false positives: require optical MNDWI > 0 or JRC persistence >= 15%,
    # and reject pixels where static Meta canopy indicates vertical tree/shadow obstruction without JRC persistence.
    water_raw = dw_lbl.eq(0).Or(wc.eq(80)).And(ocean_mask.Not())
    shadow_block = meta_h.gte(3).And(jrc_occ.lt(25)) if use_meta_canopy else ee.Image.constant(0)
    inland_water_mask = water_raw.And(mndwi.gt(0.0).Or(jrc_occ.gte(15))).And(shadow_block.Not())
    water_pct = inland_water_mask.multiply(100).rename("water_ratio_pct")

    # Recover missed urban green pockets using WorldCover + S2 NDVI/NDBI (+ target-year Meta Canopy Height >= 2m)
    dw_tree = dw_lbl.eq(1)
    wc_green = wc.eq(10).Or(wc.eq(95))
    urban_pocket_green = (dw_lbl.eq(6).Or(dw_lbl.eq(7)).Or(wc.eq(30)).Or(wc.eq(50))).And(ndvi.gte(0.32)).And(ndbi.lt(0.05))
    meta_tree = meta_canopy_mask.And(ndvi.gte(0.20)).And(ndbi.lt(0.15)) if use_meta_canopy else ee.Image.constant(0)
    tree_mask = dw_tree.Or(wc_green).Or(urban_pocket_green).Or(meta_tree).And(inland_water_mask.Not()).And(ocean_mask.Not())
    tree_pct = tree_mask.multiply(100).rename("tree_ratio_pct")

    built_mask = dw_lbl.eq(6).Or(wc.eq(50)).And(tree_mask.Not()).And(inland_water_mask.Not()).And(ocean_mask.Not())
    built_pct = built_mask.multiply(100).rename("built_ratio_pct")

    inland_ndci = s2_img.select("ndci").updateMask(inland_water_mask).rename("inland_water_ndci")
    inland_turb = s2_img.select("turbidity_raw").updateMask(inland_water_mask).rename("inland_water_turbidity")

    return ee.Image.cat([
        tree_pct,
        water_pct,
        built_pct,
        ocean_pct,
        meta_pct,
        jrc_occ,
        jrc_chg,
        inland_ndci,
        inland_turb,
    ]).toFloat()


def _combined_stack_range(
    aoi: ee.Geometry,
    start: str,
    end: str,
    use_nrti: bool = False,
    max_cloud: int = 55,
    s5p_start: str | None = None,
    s5p_end: str | None = None,
    use_meta_canopy: bool = False,
) -> ee.Image:
    s2_img, _ = _s2_composite_range(aoi, start, end, max_cloud=max_cloud)
    lst_img, _ = _landsat_lst_range(aoi, start, end)
    s5p_img = _s5p_range(aoi, s5p_start or start, s5p_end or end, use_nrti=use_nrti)
    lc_img = _fused_landcover_and_hydrology(aoi, start, end, s2_img, use_meta_canopy=use_meta_canopy)
    return ee.Image.cat([s2_img, lst_img, s5p_img, lc_img])


def _props_to_metrics(props: dict[str, Any], rural_lst_c: float | None = None) -> SpectralMetrics:
    def f(key: str, default: float) -> float:
        val = props.get(key)
        return float(val) if val is not None else default

    def f_opt(key: str) -> float | None:
        val = props.get(key)
        return round(float(val), 3) if val is not None else None

    ndbi = f("ndbi", 0.0)
    raw_built = max(0.0, min(100.0, f("built_ratio_pct", max(2.0, min(98.0, (ndbi + 0.35) / 0.70 * 100.0)))))
    raw_tree = max(0.0, min(100.0, f("tree_ratio_pct", 0.0)))
    raw_water = max(0.0, min(100.0, f("water_ratio_pct", 0.0)))
    ocean_pct = round(max(0.0, min(100.0, f("ocean_fraction_pct", 0.0))), 1)
    tree_r, water_r, built_r, other_r = reconcile_land_cover_ratios(raw_tree, raw_water, raw_built)
    urban_fraction = max(0.02, min(0.98, built_r / 100.0 if built_r > 0 else (ndbi + 0.35) / 0.70))
    lst_val = round(f("lst_c", 29.0), 2)
    lst_anom = round(lst_val - rural_lst_c, 2) if rural_lst_c is not None else 0.0
    return SpectralMetrics(
        ndvi=round(f("ndvi", 0.25), 4),
        evi=round(f("evi", 0.20), 4),
        ndwi=round(f("ndwi", -0.10), 4),
        mndwi=round(f("mndwi", -0.12), 4),
        lst_c=lst_val,
        rural_lst_c=round(rural_lst_c, 2) if rural_lst_c is not None else None,
        lst_anomaly_c=lst_anom,
        no2_umol_m2=round(max(0.0, f("no2_umol_m2", 45.0)), 2),
        so2_umol_m2=round(max(0.0, f("so2_umol_m2", 60.0)), 2),
        co_mmol_m2=round(max(0.0, f("co_mmol_m2", 26.0)), 2),
        aerosol_index=round(f("aerosol_index", 0.2), 3),
        urban_fraction=round(urban_fraction, 3),
        tree_ratio_pct=tree_r,
        water_ratio_pct=water_r,
        built_ratio_pct=built_r,
        other_ratio_pct=other_r,
        jrc_water_occurrence_pct=round(f("jrc_water_occurrence_pct", 0.0), 1),
        jrc_water_change_pct=round(f("jrc_water_change_pct", 0.0), 1),
        inland_water_ndci=f_opt("inland_water_ndci"),
        inland_water_turbidity=f_opt("inland_water_turbidity"),
        coastal_ocean_masked=ocean_pct >= 15.0,
        ocean_fraction_pct=ocean_pct,
        meta_canopy_pct=f_opt("meta_canopy_pct"),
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

    def avg_opt(attr: str) -> float | None:
        vals = [getattr(m, attr) for m in zone_metrics if getattr(m, attr) is not None]
        return round(sum(float(v) for v in vals) / len(vals), 3) if vals else None

    tree_r, water_r, built_r, other_r = reconcile_land_cover_ratios(
        avg("tree_ratio_pct"), avg("water_ratio_pct"), avg("built_ratio_pct")
    )
    first = zone_metrics[0] if zone_metrics else None
    ocean_pct = round(avg("ocean_fraction_pct"), 1)
    return SpectralMetrics(
        ndvi=round(avg("ndvi"), 4),
        evi=round(avg("evi"), 4),
        ndwi=round(avg("ndwi"), 4),
        mndwi=round(avg("mndwi"), 4),
        lst_c=round(avg("lst_c"), 2),
        rural_lst_c=avg_opt("rural_lst_c"),
        lst_anomaly_c=round(avg("lst_anomaly_c"), 2),
        no2_umol_m2=round(avg("no2_umol_m2"), 2),
        so2_umol_m2=round(avg("so2_umol_m2"), 2),
        co_mmol_m2=round(avg("co_mmol_m2"), 2),
        aerosol_index=round(avg("aerosol_index"), 3),
        urban_fraction=round(max(0.02, min(0.98, avg("urban_fraction"))), 3),
        tree_ratio_pct=tree_r,
        water_ratio_pct=water_r,
        built_ratio_pct=built_r,
        other_ratio_pct=other_r,
        jrc_water_occurrence_pct=round(avg("jrc_water_occurrence_pct"), 1),
        jrc_water_change_pct=round(avg("jrc_water_change_pct"), 1),
        inland_water_ndci=avg_opt("inland_water_ndci"),
        inland_water_turbidity=avg_opt("inland_water_turbidity"),
        coastal_ocean_masked=ocean_pct >= 15.0,
        ocean_fraction_pct=ocean_pct,
        meta_canopy_pct=avg_opt("meta_canopy_pct"),
        era5_precip_mm=first.era5_precip_mm if first else None,
        era5_evap_mm=first.era5_evap_mm if first else None,
        era5_water_balance_mm=first.era5_water_balance_mm if first else None,
        biome_num=first.biome_num if first else 0,
        ecoregion_name=first.ecoregion_name if first else "",
        koppen_class=first.koppen_class if first else "",
        koppen_group=first.koppen_group if first else "",
    )


def fetch_location_satellite_data(
    lat: float,
    lon: float,
    radius_km: float = 1.0,
    target_year: int = 2026,
) -> tuple[Any, list[SpectralMetrics], list[HistoricalPoint], str, dict[str, Any]]:
    """
    Query GEE concurrently for sub-zone metrics (Cloud Score+ growing-season Sentinel-2,
    WorldCover+DynamicWorld fusion, Landsat C2 LST + rural baseline buffer, Sentinel-5P OFFL
    NO2 qa>=0.75, JRC GSW1_4, RESOLVE 2017) and consistent multi-year history.
    """
    ok, msg = initialize_gee()
    if not ok:
        raise GEEUnavailableError(msg)

    grid_gdf = build_zone_grid(lat, lon, radius_km=radius_km, grid_size=5)
    fc = _grid_to_ee_fc(grid_gdf)
    study_geom = fc.geometry().dissolve()

    gs_start, gs_end, gs_label = _growing_season_range(target_year, lat)
    full_start, full_end = f"{target_year}-01-01", f"{target_year}-12-31"
    prior_years = [yr for yr in sorted({2020, 2021, 2022, 2023, 2024, 2025, target_year}) if yr != target_year]

    # Server-side fallback to full-year if growing-season has 0 clear S2 scenes.
    # Meta Canopy Height (.mosaic(), static 2018-2020 baseline) applies ONLY to target_year, never 2020-2025 history.
    _, gs_s2_col = _s2_composite_range(study_geom, gs_start, gs_end, max_cloud=65)
    _, ls_col = _landsat_lst_range(study_geom, gs_start, gs_end)
    stack = _combined_stack_range(
        study_geom, gs_start, gs_end, use_nrti=False, max_cloud=65, s5p_start=full_start, s5p_end=full_end, use_meta_canopy=True
    )
    fallback_stack = _combined_stack_range(
        study_geom, full_start, full_end, use_nrti=False, max_cloud=75, s5p_start=full_start, s5p_end=full_end, use_meta_canopy=True
    )
    eff_stack = ee.Image(ee.Algorithms.If(gs_s2_col.size().gt(0), stack, fallback_stack))

    def _get_counts() -> dict[str, int]:
        try:
            res = ee.Dictionary({"s2": gs_s2_col.size(), "ls": ls_col.size()}).getInfo() or {}
            return {"s2": int(res.get("s2") or 0), "ls": int(res.get("ls") or 0)}
        except Exception:  # noqa: BLE001
            return {"s2": 0, "ls": 0}

    def _get_era5_hydrology() -> dict[str, Any]:
        """Query ECMWF/ERA5_LAND/MONTHLY_AGGR (target year or latest complete year) for P - ET & monthly T/P."""
        try:
            era_col = (
                ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR")
                .filterBounds(study_geom)
                .filterDate(full_start, full_end)
                .select(["temperature_2m", "total_precipitation_sum", "total_evaporation_sum"])
            )
            if int(era_col.size().getInfo() or 0) == 0:
                era_col = (
                    ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR")
                    .filterBounds(study_geom)
                    .filterDate("2024-01-01", "2024-12-31")
                    .select(["temperature_2m", "total_precipitation_sum", "total_evaporation_sum"])
                )
            feats = era_col.map(
                lambda img: ee.Feature(
                    None,
                    img.reduceRegion(reducer=ee.Reducer.mean(), geometry=study_geom, scale=11132, bestEffort=True),
                ).set("month", ee.Date(img.get("system:time_start")).get("month"))
            ).getInfo() or {}
            monthly_t: dict[int, float] = {}
            monthly_p: dict[int, float] = {}
            p_sum_m, e_sum_m = 0.0, 0.0
            for ft in feats.get("features") or []:
                pr = ft.get("properties") or {}
                mo = int(pr.get("month") or 0)
                if pr.get("temperature_2m") is not None:
                    monthly_t[mo] = round(float(pr["temperature_2m"]) - 273.15, 2)
                if pr.get("total_precipitation_sum") is not None:
                    pv = float(pr["total_precipitation_sum"])
                    p_sum_m += pv
                    monthly_p[mo] = round(max(0.0, pv * 1000.0), 1)
                if pr.get("total_evaporation_sum") is not None:
                    e_sum_m += float(pr["total_evaporation_sum"])
            if not monthly_p:
                return {}
            # Scale partial years proportionally if fewer than 12 months were retrieved
            scale = 12.0 / max(1, len(monthly_p))
            p_mm, et_mm, wb_mm = compute_era5_water_balance_mm(p_sum_m * scale, e_sum_m * scale)
            return {
                "era5_precip_mm": p_mm,
                "era5_evap_mm": et_mm,
                "era5_water_balance_mm": wb_mm,
                "era5_monthly_temp_c": monthly_t,
                "era5_monthly_precip_mm": monthly_p,
                "era5_months": len(monthly_p),
            }
        except Exception:  # noqa: BLE001
            return {}

    def _get_20y_modis_backbone() -> dict[int, dict[str, float]]:
        """Fetch 20-year MODIS MOD13Q1 (NDVI/EVI, 0.0001) & MOD11A2 (LST Day, 0.02 - 273.15) growing-season series."""
        start_20y = target_year - 20
        years_list = list(range(start_20y, target_year + 1))
        m_start, m_end = (5, 9) if lat >= 52.0 else ((4, 10) if lat >= 15.0 else ((1, 12) if lat > -15.0 else (1, 4)))
        mod_geom = study_geom.buffer(500)
        mod13 = (
            ee.ImageCollection("MODIS/061/MOD13Q1")
            .filterBounds(mod_geom)
            .filterDate(f"{start_20y}-01-01", full_end)
            .map(lambda img: img.select(["NDVI", "EVI"]).updateMask(img.select("SummaryQA").lte(1)))
        )
        mod11 = (
            ee.ImageCollection("MODIS/061/MOD11A2")
            .filterBounds(mod_geom)
            .filterDate(f"{start_20y}-01-01", full_end)
            .map(lambda img: img.select(["LST_Day_1km"]).updateMask(img.select("QC_Day").bitwiseAnd(3).lte(1)))
        )

        def _yr_modis(yr_num: ee.Number) -> ee.Feature:
            y = ee.Number(yr_num)
            m13_y = mod13.filter(ee.Filter.calendarRange(y, y, "year")).filter(ee.Filter.calendarRange(m_start, m_end, "month"))
            m11_y = mod11.filter(ee.Filter.calendarRange(y, y, "year")).filter(ee.Filter.calendarRange(m_start, m_end, "month"))
            nd_img = ee.Image(
                ee.Algorithms.If(
                    m13_y.size().gt(0),
                    m13_y.mean().multiply(0.0001),
                    ee.Image.constant([0, 0]).rename(["NDVI", "EVI"]).updateMask(ee.Image.constant(0)),
                )
            )
            ls_img = ee.Image(
                ee.Algorithms.If(
                    m11_y.size().gt(0),
                    m11_y.mean().multiply(0.02).subtract(273.15),
                    ee.Image.constant(0).rename(["LST_Day_1km"]).updateMask(ee.Image.constant(0)),
                )
            )
            d13 = nd_img.reduceRegion(reducer=ee.Reducer.mean(), geometry=mod_geom, scale=250, bestEffort=True)
            d11 = ls_img.reduceRegion(reducer=ee.Reducer.mean(), geometry=mod_geom, scale=1000, bestEffort=True)
            return ee.Feature(None, d13.combine(d11)).set("year", y)

        try:
            feats = ee.FeatureCollection(ee.List(years_list).map(_yr_modis)).getInfo() or {}
            out: dict[int, dict[str, float]] = {}
            for ft in feats.get("features") or []:
                pr = ft.get("properties") or {}
                yr_i = int(pr.get("year") or 0)
                if yr_i <= 0:
                    continue
                row: dict[str, float] = {}
                if pr.get("NDVI") is not None:
                    row["modis_ndvi"] = round(float(pr["NDVI"]), 4)
                if pr.get("EVI") is not None:
                    row["modis_evi"] = round(float(pr["EVI"]), 4)
                if pr.get("LST_Day_1km") is not None:
                    row["modis_lst_c"] = round(float(pr["LST_Day_1km"]), 2)
                if row:
                    out[yr_i] = row
            return out
        except Exception:  # noqa: BLE001
            return {}

    def _get_20y_era5_backbone() -> dict[int, dict[str, float]]:
        """Fetch 20-year ECMWF/ERA5_LAND/MONTHLY_AGGR moisture balance (P - ET) & air temperature."""
        start_20y = target_year - 20
        years_list = list(range(start_20y, target_year + 1))
        era_col = (
            ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR")
            .filterBounds(study_geom)
            .filterDate(f"{start_20y}-01-01", full_end)
            .select(["temperature_2m", "total_precipitation_sum", "total_evaporation_sum"])
        )

        def _yr_era5(yr_num: ee.Number) -> ee.Feature:
            y = ee.Number(yr_num)
            sub = era_col.filter(ee.Filter.calendarRange(y, y, "year"))
            cnt = sub.size()
            t_img = ee.Image(
                ee.Algorithms.If(
                    cnt.gt(0),
                    sub.select("temperature_2m").mean().subtract(273.15),
                    ee.Image.constant(0).rename("temperature_2m").updateMask(ee.Image.constant(0)),
                )
            )
            pe_img = ee.Image(
                ee.Algorithms.If(
                    cnt.gt(0),
                    sub.select(["total_precipitation_sum", "total_evaporation_sum"]).sum(),
                    ee.Image.constant([0, 0]).rename(["total_precipitation_sum", "total_evaporation_sum"]).updateMask(ee.Image.constant(0)),
                )
            )
            stats = ee.Image.cat([t_img, pe_img]).reduceRegion(
                reducer=ee.Reducer.mean(), geometry=study_geom, scale=11132, bestEffort=True
            )
            return ee.Feature(None, stats).set("year", y).set("months", cnt)

        try:
            feats = ee.FeatureCollection(ee.List(years_list).map(_yr_era5)).getInfo() or {}
            out: dict[int, dict[str, float]] = {}
            for ft in feats.get("features") or []:
                pr = ft.get("properties") or {}
                yr_i = int(pr.get("year") or 0)
                mos = int(pr.get("months") or 0)
                if yr_i <= 0 or mos <= 0:
                    continue
                if pr.get("total_precipitation_sum") is None or pr.get("total_evaporation_sum") is None:
                    continue
                scale = 12.0 / max(1, mos)
                p_mm, et_mm, wb_mm = compute_era5_water_balance_mm(
                    float(pr["total_precipitation_sum"]) * scale,
                    float(pr["total_evaporation_sum"]) * scale,
                )
                row = {"era5_precip_mm": p_mm, "era5_evap_mm": et_mm, "era5_water_balance_mm": wb_mm}
                if pr.get("temperature_2m") is not None:
                    row["era5_temp_c"] = round(float(pr["temperature_2m"]), 2)
                out[yr_i] = row
            return out
        except Exception:  # noqa: BLE001
            return {}

    def _get_cmip6_forcing() -> list[dict[str, Any]]:
        """Query NASA/GDDP-CMIP6 (historical vs ssp245 & ssp585) across 6-model ensemble for +2y, +5y, +10y."""
        cmip_geom = ee.Geometry.Point([lon, lat]).buffer(28000)
        cmip = ee.ImageCollection("NASA/GDDP-CMIP6").filterBounds(cmip_geom).filter(
            ee.Filter.inList("model", CMIP6_ENSEMBLE_MODELS)
        )
        req_specs: list[tuple[int, str, str, str]] = []
        for h in (2, 5, 10):
            c_yr = target_year + h
            w_s = f"{max(2015, c_yr - 3)}-01-01"
            w_e = f"{min(2100, c_yr + 3)}-12-31"
            req_specs.append((h, "ssp245", w_s, w_e))
            req_specs.append((h, "ssp585", w_s, w_e))

        feat_list: list[ee.Feature] = []
        for model_name in CMIP6_ENSEMBLE_MODELS:
            m_col = cmip.filter(ee.Filter.eq("model", model_name))
            hist_img = (
                m_col.filter(ee.Filter.eq("scenario", "historical"))
                .filterDate("1995-01-01", "2014-12-31")
                .select(["tas", "tasmax", "pr"])
                .mean()
            )
            hist_d = hist_img.reduceRegion(reducer=ee.Reducer.mean(), geometry=cmip_geom, scale=27830, bestEffort=True)
            feat_list.append(ee.Feature(None, hist_d).set("model", model_name).set("scenario", "historical").set("horizon", 0))
            for h, scen, w_s, w_e in req_specs:
                fut_img = (
                    m_col.filter(ee.Filter.eq("scenario", scen))
                    .filterDate(w_s, w_e)
                    .select(["tas", "tasmax", "pr"])
                    .mean()
                )
                fut_d = fut_img.reduceRegion(reducer=ee.Reducer.mean(), geometry=cmip_geom, scale=27830, bestEffort=True)
                feat_list.append(ee.Feature(None, fut_d).set("model", model_name).set("scenario", scen).set("horizon", h))

        try:
            feats = ee.FeatureCollection(feat_list).getInfo() or {}
            hist_by_model: dict[str, dict[str, float]] = {}
            fut_rows: dict[tuple[int, str], list[dict[str, float]]] = {}
            for ft in feats.get("features") or []:
                pr = ft.get("properties") or {}
                mod = str(pr.get("model") or "")
                scen = str(pr.get("scenario") or "")
                h = int(pr.get("horizon") or 0)
                if not mod or pr.get("tas") is None or pr.get("pr") is None:
                    continue
                rec = {
                    "tas": float(pr["tas"]),
                    "tasmax": float(pr.get("tasmax") if pr.get("tasmax") is not None else pr["tas"]),
                    "pr": float(pr["pr"]),
                }
                if scen == "historical":
                    hist_by_model[mod] = rec
                else:
                    fut_rows.setdefault((h, scen), []).append({"model": mod, **rec})

            ensemble_out: list[dict[str, Any]] = []
            for h in (2, 5, 10):
                for scen in ("ssp245", "ssp585"):
                    tas_d, tmax_d, pr_d = [], [], []
                    for r in fut_rows.get((h, scen), []):
                        hm = hist_by_model.get(str(r["model"]))
                        if not hm:
                            continue
                        tas_d.append(r["tas"] - hm["tas"])
                        tmax_d.append(r["tasmax"] - hm["tasmax"])
                        h_pr_mm = max(1.0, convert_cmip6_pr_mm_yr(hm["pr"]))
                        f_pr_mm = convert_cmip6_pr_mm_yr(r["pr"])
                        pr_d.append(((f_pr_mm - h_pr_mm) / h_pr_mm) * 100.0)
                    if tas_d:
                        n_m = len(tas_d)
                        m_tas = sum(tas_d) / n_m
                        m_tmax = sum(tmax_d) / n_m
                        m_pr = sum(pr_d) / n_m
                        s_tas = math.sqrt(sum((x - m_tas) ** 2 for x in tas_d) / n_m) if n_m > 1 else 0.35
                        s_pr = math.sqrt(sum((x - m_pr) ** 2 for x in pr_d) / n_m) if n_m > 1 else 4.0
                        ensemble_out.append({
                            "horizon_years": h,
                            "scenario": scen,
                            "model_count": n_m,
                            "tas_delta_c": round(m_tas, 2),
                            "tasmax_delta_c": round(m_tmax, 2),
                            "pr_delta_pct": round(m_pr, 1),
                            "tas_spread_c": round(s_tas, 2),
                            "pr_spread_pct": round(s_pr, 1),
                        })
            return ensemble_out
        except Exception:  # noqa: BLE001
            return []

    def _get_rural_lst() -> float | None:
        try:
            wc_map = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
            rural_ring = study_geom.buffer(12000).difference(study_geom.buffer(3000))
            rural_img = _landsat_lst_range(rural_ring, gs_start, gs_end)[0].updateMask(wc_map.neq(50).And(wc_map.neq(80)))
            rural_stat = rural_img.reduceRegion(
                reducer=ee.Reducer.mean(), geometry=rural_ring, scale=180, maxPixels=1e6, bestEffort=True
            ).getInfo()
            if rural_stat and rural_stat.get("lst_c") is not None:
                return float(rural_stat["lst_c"])
        except Exception:  # noqa: BLE001
            return None
        return None

    def _get_ecoregion() -> tuple[int, str]:
        try:
            eco_feat = ee.FeatureCollection("RESOLVE/ECOREGIONS/2017").filterBounds(ee.Geometry.Point([lon, lat])).first()
            eco_props = eco_feat.getInfo() or {}
            props_e = eco_props.get("properties") or {}
            return int(float(props_e.get("BIOME_NUM") or 0)), str(props_e.get("ECO_NAME") or "Global Terrestrial")
        except Exception:  # noqa: BLE001
            return 0, "Global Terrestrial"

    def _get_tile_url() -> str:
        s2_rgb = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(study_geom)
            .filterDate(gs_start, gs_end)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 45))
            .median()
        )
        try:
            map_id = s2_rgb.getMapId({"bands": ["B4", "B3", "B2"], "min": 200, "max": 2800, "gamma": 1.3})
            return str(map_id["tile_fetcher"].url_format)
        except Exception:  # noqa: BLE001
            return ""

    def _get_target_reduced() -> dict[str, Any]:
        return eff_stack.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=30).getInfo() or {}

    def _get_year_raw(yr: int) -> tuple[int, dict[str, Any]]:
        y_opt_s, y_opt_e, _ = _growing_season_range(yr, lat)
        y_full_s, y_full_e = f"{yr}-01-01", f"{yr}-12-31"
        yr_stats = _combined_stack_range(
            study_geom, y_opt_s, y_opt_e, use_nrti=False, max_cloud=70, s5p_start=y_full_s, s5p_end=y_full_e
        ).reduceRegion(
            reducer=ee.Reducer.mean(), geometry=study_geom, scale=50, maxPixels=1e6, bestEffort=True
        ).getInfo()
        return yr, (yr_stats or {})

    # Execute all GEE requests simultaneously in a single thread pool
    with ThreadPoolExecutor(max_workers=14) as pool:
        f_counts = pool.submit(_get_counts)
        f_era5 = pool.submit(_get_era5_hydrology)
        f_mod20 = pool.submit(_get_20y_modis_backbone)
        f_era20 = pool.submit(_get_20y_era5_backbone)
        f_cmip6 = pool.submit(_get_cmip6_forcing)
        f_rural = pool.submit(_get_rural_lst)
        f_eco = pool.submit(_get_ecoregion)
        f_tile = pool.submit(_get_tile_url)
        f_target = pool.submit(_get_target_reduced)
        f_hist = {yr: pool.submit(_get_year_raw, yr) for yr in prior_years}

        counts = f_counts.result()
        era5_hydro = f_era5.result()
        mod20 = f_mod20.result()
        era20 = f_era20.result()
        cmip6_forcing = f_cmip6.result()
        rural_lst_c = f_rural.result()
        biome_num, eco_name = f_eco.result()
        satellite_tile_url = f_tile.result()
        reduced = f_target.result()
        raw_hist = {yr: fut.result()[1] for yr, fut in f_hist.items()}

    climate_backbone_20y: list[dict[str, Any]] = []
    for yr_i in range(target_year - 20, target_year + 1):
        mr = mod20.get(yr_i) or {}
        er = era20.get(yr_i) or {}
        if mr or er:
            climate_backbone_20y.append({"year": yr_i, **mr, **er})

    s2_clear_scenes = counts["s2"]
    landsat_clear_scenes = counts["ls"]
    opt_window = f"{gs_start} to {gs_end}" if s2_clear_scenes > 0 else f"{full_start} to {full_end}"
    eff_gs_label = gs_label if s2_clear_scenes > 0 else f"{gs_label} -> Full-year fallback"

    zone_metrics_by_idx: dict[int, SpectralMetrics] = {}
    for feat in reduced.get("features", []):
        props = feat.get("properties") or {}
        idx = int(props["zone_index"])
        m_cell = _props_to_metrics(props, rural_lst_c=rural_lst_c)
        m_cell.biome_num = biome_num
        m_cell.ecoregion_name = eco_name
        m_cell.era5_precip_mm = era5_hydro.get("era5_precip_mm")
        m_cell.era5_evap_mm = era5_hydro.get("era5_evap_mm")
        m_cell.era5_water_balance_mm = era5_hydro.get("era5_water_balance_mm")
        zone_metrics_by_idx[idx] = m_cell

    zone_metrics = [zone_metrics_by_idx[i] for i in range(len(grid_gdf))]

    history: list[HistoricalPoint] = []
    for yr in prior_years:
        m = _props_to_metrics(raw_hist.get(yr) or {}, rural_lst_c=rural_lst_c)
        m.biome_num = biome_num
        m.ecoregion_name = eco_name
        scores, _ = model_suite.evaluate(m, lat=lat, include_surface_aq=False)
        history.append(
            HistoricalPoint(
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
                is_covid_anomaly=(yr == 2020),
                methodology_track="consistent_satellite_2020_2026",
            )
        )

    aoi_sat = compute_aoi_mean_metrics(zone_metrics)
    sat_scores, _ = model_suite.evaluate(aoi_sat, lat=lat, include_surface_aq=False)
    history.append(
        HistoricalPoint(
            year=target_year,
            ndvi=aoi_sat.ndvi,
            evi=aoi_sat.evi,
            ndwi=aoi_sat.ndwi,
            mndwi=aoi_sat.mndwi,
            lst_c=aoi_sat.lst_c,
            no2_umol_m2=aoi_sat.no2_umol_m2,
            so2_umol_m2=aoi_sat.so2_umol_m2,
            co_mmol_m2=aoi_sat.co_mmol_m2,
            aerosol_index=aoi_sat.aerosol_index,
            urban_fraction=aoi_sat.urban_fraction,
            tree_ratio_pct=aoi_sat.tree_ratio_pct,
            water_ratio_pct=aoi_sat.water_ratio_pct,
            built_ratio_pct=aoi_sat.built_ratio_pct,
            other_ratio_pct=aoi_sat.other_ratio_pct,
            water_score=sat_scores.water_score,
            vegetation_score=sat_scores.vegetation_score,
            pollution_score=sat_scores.pollution_score,
            health_score=sat_scores.health_score,
            is_covid_anomaly=(target_year == 2020),
            methodology_track="consistent_satellite_2020_2025",
        )
    )
    history.sort(key=lambda pt: pt.year)

    eo_provenance = {
        "growing_season_window": opt_window,
        "growing_season_label": eff_gs_label,
        "s2_clear_scenes": s2_clear_scenes,
        "landsat_clear_scenes": landsat_clear_scenes,
        "landsat_thermal_filter": "LANDSAT/LC08+LC09/C02/T1_L2 (PROCESSING_LEVEL=L2SP, ST_B10 unmasked, QA_PIXEL clear)",
        "rural_lst_baseline_c": round(rural_lst_c, 2) if rural_lst_c is not None else None,
        "resolve_biome_num": biome_num,
        "resolve_ecoregion": eco_name,
        "era5_precip_mm": era5_hydro.get("era5_precip_mm"),
        "era5_evap_mm": era5_hydro.get("era5_evap_mm"),
        "era5_water_balance_mm": era5_hydro.get("era5_water_balance_mm"),
        "era5_monthly_temp_c": era5_hydro.get("era5_monthly_temp_c") or {},
        "era5_monthly_precip_mm": era5_hydro.get("era5_monthly_precip_mm") or {},
        "s2_cloud_mask": "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED (cs_cdf >= 0.60) + SCL/QA60",
        "landcover_fusion": "Dynamic World V1 + ESA WorldCover v200 + target-year Meta CanopyHeight (.mosaic(), excluded from history)",
        "s5p_quality_filter": "COPERNICUS/S5P/OFFL/L3_NO2 (HARP L2->L3 pre-filtered QA >= 0.75 + cloud_fraction < 0.30)",
        "water_hydrology_source": "JRC/GSW1_4/GlobalSurfaceWater + ECMWF/ERA5_LAND/MONTHLY_AGGR (P - ET) + S2 NDCI/turbidity",
        "climate_backbone_20y": climate_backbone_20y,
        "cmip6_forcing": cmip6_forcing,
        "cmip6_models": CMIP6_ENSEMBLE_MODELS,
    }
    return grid_gdf, zone_metrics, history, satellite_tile_url, eo_provenance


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
