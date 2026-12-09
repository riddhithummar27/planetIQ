"""FastAPI endpoints for PlanetIQ environmental intelligence."""
import asyncio
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import PlainTextResponse
from sqlalchemy.orm import Session
from app.db.database import check_db_health, get_db, init_postgis_schema
from app.db.repository import (
    build_analysis_response,
    find_location_near,
    get_location_by_name,
    list_all_zones_geojson,
    list_priority_rankings,
    list_recent_alerts,
    record_live_alerts,
    save_location_analysis,
)
from app.schemas import (
    AlertItem,
    AnalysisResponse,
    AnalyzeRequest,
    CompareResponse,
    GeoJSONFeatureCollection,
    HealthResponse,
    LiveDetectionRequest,
    LiveDetectionResponse,
    PredictionsResponse,
    RankingItem,
    SearchResult,
    ServiceStatus,
)
from app.services.air_quality_service import (
    _epa_category,
    compute_eu_eaqi,
    compute_india_cpcb_naqi,
    compute_us_epa_aqi,
    fetch_ground_air_quality,
    fetch_historical_climate_archive,
    fetch_nasa_power_climatology,
)
from app.services.gee_service import (
    GEEUnavailableError,
    compute_aoi_mean_metrics,
    fetch_live_detection,
    fetch_location_satellite_data,
    initialize_gee,
)
from app.services.live_detection import build_live_detection_report
from app.services.ml_models import compute_pollution_burden_pct, model_suite
from app.services.osm_service import fetch_osm_context, reverse_geocode, search_locations
from app.services.policy_research_service import research_policies_and_blogs
from app.services.recommendations import detect_alerts, generate_recommendations

router = APIRouter(prefix="/api", tags=["planetiq"])


def _require_db() -> None:
    ok, detail = check_db_health()
    if not ok:
        raise HTTPException(status_code=503, detail=detail)


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Report readiness of PostgreSQL+PostGIS, Google Earth Engine, and ML models."""
    db_ok, db_detail = check_db_health()
    if db_ok:
        init_postgis_schema()
    gee_ok, gee_detail = initialize_gee()
    ml_ok = model_suite.is_ready()
    return HealthResponse(
        status="ready" if (db_ok and gee_ok and ml_ok) else "setup_required",
        database=ServiceStatus(ready=db_ok, detail=db_detail),
        earth_engine=ServiceStatus(ready=gee_ok, detail=gee_detail),
        ml_models=ServiceStatus(
            ready=ml_ok,
            detail="Random Forest classifier & XGBoost forecaster loaded" if ml_ok else "Models not initialized",
        ),
    )


@router.get("/search", response_model=list[SearchResult])
async def search_global_locations(
    q: str = Query(..., min_length=2, description="City, locality, street, or area"),
    limit: int = Query(default=8, ge=1, le=15),
) -> list[SearchResult]:
    """Search any location globally via OpenStreetMap Nominatim."""
    try:
        return await search_locations(q, limit=limit)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"OpenStreetMap Nominatim error: {exc}") from exc


@router.get("/reverse", response_model=SearchResult)
async def reverse_lookup(lat: float = Query(..., ge=-90, le=90), lon: float = Query(..., ge=-180, le=180)) -> SearchResult:
    """Resolve clicked map coordinates to an OpenStreetMap place name."""
    return await reverse_geocode(lat, lon)


@router.post("/analyze", response_model=AnalysisResponse)
async def analyze_location(req: AnalyzeRequest, db: Session = Depends(get_db)) -> AnalysisResponse:
    """Analyze any global location with Google Earth Engine, GeoPandas/Rasterio, and RF/XGBoost, and persist to PostGIS."""
    _require_db()
    init_postgis_schema()

    existing = find_location_near(db, req.lat, req.lon)
    if existing is not None and not req.force_refresh:
        meta = (existing.osm_context or {}).get("analysis_meta") or {}
        if (
            meta.get("schema_version") == 3
            and abs(float(meta.get("radius_km", -1.0)) - req.radius_km) < 0.05
            and int(meta.get("target_year", 0)) == req.year
        ):
            cached = build_analysis_response(db, existing)
            if len(cached.history) >= 6 and any((pt.rainfall_mm or 0.0) > 0 for pt in cached.history):
                return cached

    try:
        grid_gdf, zone_metrics, history, satellite_tile_url = await asyncio.to_thread(
            fetch_location_satellite_data, req.lat, req.lon, req.radius_km, req.year
        )
    except GEEUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Google Earth Engine query failed: {exc}") from exc

    osm_ctx, aq, climate_archive, power_clim = await asyncio.gather(
        fetch_osm_context(req.lat, req.lon),
        fetch_ground_air_quality(req.lat, req.lon),
        fetch_historical_climate_archive(req.lat, req.lon, 2020, max(2025, req.year)),
        fetch_nasa_power_climatology(req.lat, req.lon),
    )
    for pt in history:
        if pt.year in climate_archive:
            mean_t, rain_mm, _ = climate_archive[pt.year]
            pt.air_temp_c = mean_t
            pt.rainfall_mm = rain_mm

    is_coord_placeholder = (
        not req.display_name
        or req.display_name.startswith(("Coordinates ", "Area ", "Unresolved coordinate"))
        or req.name.startswith(("Area ", "Coordinates ", "My Location "))
    )
    resolved = await reverse_geocode(req.lat, req.lon) if is_coord_placeholder else None
    if resolved and not resolved.name.startswith("Location "):
        place_name = resolved.name if req.name.startswith(("Area ", "Coordinates ", "My Location ")) else req.name
        display_name = resolved.display_name
        country = resolved.country
    else:
        place_name = req.name
        display_name = req.display_name or req.name
        country = resolved.country if resolved else ""

    soil_wet = power_clim.get("soil_wetness_index")
    zone_records: list[dict] = []
    for idx, row in grid_gdf.iterrows():
        metrics = zone_metrics[int(idx)]
        # Modulate local ground PM2.5 slightly by local built-up vs tree canopy ratio
        local_factor = 1.0 + (metrics.built_ratio_pct - metrics.tree_ratio_pct) * 0.002
        local_factor = max(0.75, min(1.25, local_factor))
        metrics.pm25 = round(aq.pm2_5 * local_factor, 1)
        metrics.pm10 = round(aq.pm10 * local_factor, 1)
        metrics.us_epa_aqi = compute_us_epa_aqi(
            metrics.pm25, metrics.pm10, aq.nitrogen_dioxide, aq.sulphur_dioxide, aq.carbon_monoxide
        )
        metrics.india_cpcb_naqi = compute_india_cpcb_naqi(
            metrics.pm25, metrics.pm10, aq.nitrogen_dioxide, aq.sulphur_dioxide, aq.carbon_monoxide
        )
        metrics.european_aqi = compute_eu_eaqi(
            metrics.pm25, metrics.pm10, aq.nitrogen_dioxide, aq.sulphur_dioxide
        )
        metrics.aqi = metrics.us_epa_aqi
        metrics.aqi_category = _epa_category(metrics.us_epa_aqi)
        metrics.aqi_source = aq.source_label
        metrics.soil_wetness_index = soil_wet
        metrics.air_pollution_ratio_pct = compute_pollution_burden_pct(metrics)

        scores, reasons = model_suite.evaluate(metrics)
        zone_records.append(
            {
                "zone_name": str(row["zone_name"]),
                "geometry": row.geometry,
                "area_sq_km": float(row["area_sq_km"]),
                "metrics": metrics,
                "scores": scores,
                "reasons": reasons,
            }
        )

    # Compute true AOI spatial mean across all 25 equal cells so Top Summary == History target year
    aoi_metrics = compute_aoi_mean_metrics([z["metrics"] for z in zone_records])
    aoi_metrics.pm25 = round(aq.pm2_5, 1)
    aoi_metrics.pm10 = round(aq.pm10, 1)
    aoi_metrics.us_epa_aqi = aq.us_epa_aqi
    aoi_metrics.india_cpcb_naqi = aq.india_cpcb_naqi
    aoi_metrics.european_aqi = aq.european_aqi
    aoi_metrics.aqi = aq.us_epa_aqi
    aoi_metrics.aqi_category = aq.aqi_category
    aoi_metrics.aqi_source = aq.source_label
    aoi_metrics.soil_wetness_index = soil_wet
    aoi_metrics.air_pollution_ratio_pct = compute_pollution_burden_pct(aoi_metrics)
    aoi_scores, aoi_reasons = model_suite.evaluate(aoi_metrics)

    # Guarantee zero internal contradiction between Top AOI Summary and History[target_year]
    for pt in history:
        if pt.year == req.year:
            pt.ndvi = aoi_metrics.ndvi
            pt.evi = aoi_metrics.evi
            pt.ndwi = aoi_metrics.ndwi
            pt.mndwi = aoi_metrics.mndwi
            pt.lst_c = aoi_metrics.lst_c
            pt.no2_umol_m2 = aoi_metrics.no2_umol_m2
            pt.so2_umol_m2 = aoi_metrics.so2_umol_m2
            pt.co_mmol_m2 = aoi_metrics.co_mmol_m2
            pt.aerosol_index = aoi_metrics.aerosol_index
            pt.urban_fraction = aoi_metrics.urban_fraction
            pt.tree_ratio_pct = aoi_metrics.tree_ratio_pct
            pt.water_ratio_pct = aoi_metrics.water_ratio_pct
            pt.built_ratio_pct = aoi_metrics.built_ratio_pct
            pt.water_score = aoi_scores.water_score
            pt.vegetation_score = aoi_scores.vegetation_score
            pt.pollution_score = aoi_scores.pollution_score
            pt.health_score = aoi_scores.health_score

    recs = generate_recommendations(place_name, aoi_metrics, aoi_scores)
    alerts = detect_alerts(place_name, aoi_metrics, aoi_scores, history)

    analysis_meta = {
        "schema_version": 3,
        "radius_km": req.radius_km,
        "target_year": req.year,
        "european_aqi": aoi_metrics.european_aqi,
        "aqi_source": aq.source_label,
        "soil_wetness_index": soil_wet,
        "aoi_metrics": aoi_metrics.model_dump(),
        "aoi_scores": aoi_scores.model_dump(),
        "aoi_reasons": aoi_reasons,
    }

    saved = save_location_analysis(
        db,
        name=place_name,
        display_name=display_name,
        country=country,
        lat=req.lat,
        lon=req.lon,
        osm_context=osm_ctx,
        analysis_meta=analysis_meta,
        satellite_tile_url=satellite_tile_url,
        zone_records=zone_records,
        history=history,
        recommendations=recs,
        alerts=alerts,
        existing=existing,
    )
    return build_analysis_response(db, saved)


@router.get("/zones", response_model=GeoJSONFeatureCollection)
def get_zones(
    stress_level: str | None = Query(default=None, pattern="^(red|yellow|green)$"),
    db: Session = Depends(get_db),
) -> GeoJSONFeatureCollection:
    """Fetch stored Red/Yellow/Green GeoJSON environmental stress polygons from PostGIS."""
    _require_db()
    return list_all_zones_geojson(db, stress_level=stress_level)


@router.get("/rankings", response_model=list[RankingItem])
def get_rankings(db: Session = Depends(get_db)) -> list[RankingItem]:
    """Return environmental priority rankings across all locations stored in PostGIS."""
    _require_db()
    return list_priority_rankings(db)


@router.get("/predictions", response_model=PredictionsResponse)
async def get_predictions(
    location_name: str = Query(..., min_length=1),
    db: Session = Depends(get_db),
) -> PredictionsResponse:
    """Run XGBoost 2, 5, and 10-year scenario forecasts enriched with live web government schemes & blogs."""
    _require_db()
    loc = get_location_by_name(db, location_name)
    if loc is None:
        raise HTTPException(status_code=404, detail=f"Location '{location_name}' has not been analyzed yet.")
    analysis = build_analysis_response(db, loc)
    policy_summary = await research_policies_and_blogs(
        location_name=analysis.name,
        display_name=analysis.display_name,
        country=analysis.country,
        water_score=analysis.scores.water_score,
        vegetation_score=analysis.scores.vegetation_score,
        pollution_score=analysis.scores.pollution_score,
    )
    forecasts = model_suite.forecast(
        analysis.metrics,
        analysis.history,
        analysis.scores,
        policy_momentum_score=policy_summary.policy_momentum_score,
    )
    return PredictionsResponse(
        location_name=analysis.name,
        baseline_year=analysis.observed_year,
        baseline_scores=analysis.scores,
        forecasts=forecasts,
        policy_research=policy_summary,
    )


@router.get("/compare", response_model=CompareResponse)
def compare_locations(
    location_a: str = Query(..., min_length=1),
    location_b: str = Query(..., min_length=1),
    db: Session = Depends(get_db),
) -> CompareResponse:
    """Compare two previously analyzed global locations stored in PostGIS."""
    _require_db()
    a = get_location_by_name(db, location_a)
    b = get_location_by_name(db, location_b)
    if a is None or b is None:
        missing = location_a if a is None else location_b
        raise HTTPException(status_code=404, detail=f"Analyze '{missing}' first before comparing.")
    return CompareResponse(
        location_a=build_analysis_response(db, a),
        location_b=build_analysis_response(db, b),
    )


@router.get("/reports/export", response_class=PlainTextResponse)
def export_report(
    location_name: str = Query(..., min_length=1),
    db: Session = Depends(get_db),
) -> PlainTextResponse:
    """Export a downloadable environmental intelligence report for a persisted location."""
    _require_db()
    loc = get_location_by_name(db, location_name)
    if loc is None:
        raise HTTPException(status_code=404, detail=f"Location '{location_name}' has not been analyzed yet.")
    a = build_analysis_response(db, loc)
    forecasts = model_suite.forecast(a.metrics, a.history, a.scores)

    other_pct = round(max(0.0, 100.0 - a.metrics.tree_ratio_pct - a.metrics.water_ratio_pct - a.metrics.built_ratio_pct), 1)
    if a.metrics.water_ratio_pct >= 65.0:
        formula_line = (
            f"0.55 x Water ({a.scores.water_score}) + 0.45 x Pollution ({a.scores.pollution_score}) "
            f"= {a.scores.health_score}/100"
        )
    else:
        raw_mean = (a.scores.water_score + a.scores.vegetation_score + a.scores.pollution_score) / 3.0
        formula_line = (
            f"Equal-weighted mean of Water ({a.scores.water_score}), Vegetation ({a.scores.vegetation_score}), "
            f"and Pollution ({a.scores.pollution_score}) = {raw_mean:.1f} -> {a.scores.health_score}/100"
        )

    lines = [
        "PlanetIQ — Global Environmental Intelligence Report (Research Prototype)",
        "======================================================================",
        f"Location: {a.display_name} ({a.lat:.4f}, {a.lon:.4f}) | AOI Extent: +/-{a.radius_km:.1f} km",
        f"Observed Year: {a.observed_year} (AOI Spatial Mean across 25 equal sub-cells)",
        f"Land Cover Source: {a.landcover_source}",
        f"Air Quality Source: {a.metrics.aqi_source}",
        f"Full Data Stack: {a.data_source}",
        "",
        f"Overall Environmental Health Score: {a.scores.health_score}/100 ({a.scores.stress_label} [{a.scores.stress_level.upper()}])",
        f"  - 10m Dynamic World Land Ratios: Tree={a.metrics.tree_ratio_pct:.1f}% | Water={a.metrics.water_ratio_pct:.1f}% | Built-up={a.metrics.built_ratio_pct:.1f}% | Other (Crops/Bare/Grass)={other_pct:.1f}%",
        f"  - Water Analysis Score:      {a.scores.water_score}/100 (NDWI={a.metrics.ndwi:.3f}, MNDWI={a.metrics.mndwi:.3f})",
        f"  - Vegetation Analysis Score: {a.scores.vegetation_score}/100 (NDVI={a.metrics.ndvi:.3f}, EVI={a.metrics.evi:.3f}, LST={a.metrics.lst_c:.1f} C)",
        f"  - Pollution Analysis Score:  {a.scores.pollution_score}/100 (PM2.5={a.metrics.pm25:.1f} ug/m3, US EPA AQI={a.metrics.us_epa_aqi:.0f}, India CPCB NAQI={a.metrics.india_cpcb_naqi:.0f}, EU EAQI={a.metrics.european_aqi:.0f}, S5P NO2={a.metrics.no2_umol_m2:.1f} umol/m2)",
        f"  - Composite Score Formula:   {formula_line}",
        "",
        "Key Classification Reasons:",
        *[f"  * {r}" for r in a.reasons],
        "",
        "Historical Observations (Consistent AOI Spatial Extent & Annual Dynamic World 10m):",
        f"  * Note: 2020-2024 pollution sub-scores use Sentinel-5P TROPOMI columns only; {a.observed_year} incorporates ground-level CAMS PM2.5/PM10.",
        *[
            f"  * {h.year}: Health={h.health_score}/100, NDVI={h.ndvi:.3f}, MNDWI={h.mndwi:.3f}, Tree={h.tree_ratio_pct:.1f}%, Water={h.water_ratio_pct:.1f}%, LST={h.lst_c:.1f} C, NO2={h.no2_umol_m2:.1f} umol/m2"
            for h in a.history
        ],
        "",
        "Future Scenario Projections (Annualized Trend & Intervention Sensitivity Model):",
        *[
            f"  * {f.horizon_years}y ({f.scenario}): Health={f.projected_health_score}/100, Veg={f.vegetation_change_pct:+.1f}%, Water={f.water_change_pct:+.1f}%, Air={f.pollution_change_pct:+.1f}%"
            for f in forecasts
        ],
        "",
        "AI Environmental Recommendations:",
        *[f"  * [{r.priority} - {r.category}] {r.title}: {r.action}" for r in a.recommendations],
        "",
        "Methodology & Prototype Disclaimer:",
        "  * PlanetIQ is a citizen/research environmental intelligence platform (not an official regulatory agency or commercial PlanetiQ GNSS-RO).",
        "  * Satellite indices & 10m Dynamic World ratios represent spatial averages over the selected AOI; CAMS modeled air quality covers ~0.4 deg grids unless a physical WAQI/OpenAQ ground station is configured.",
    ]
    return PlainTextResponse(
        content="\n".join(lines),
        headers={"Content-Disposition": f'attachment; filename="planetiq-{a.name.lower().replace(" ", "-")}.txt"'},
    )


@router.post("/live-detection/scan", response_model=LiveDetectionResponse)
async def run_live_detection_scan(req: LiveDetectionRequest, db: Session = Depends(get_db)) -> LiveDetectionResponse:
    """Scan latest Google Earth Engine Sentinel-2, Sentinel-5P NRTI, and Landsat passes for live anomalies."""
    _require_db()
    init_postgis_schema()
    try:
        grid_gdf, recent_zones, baseline_zones, passes = await asyncio.to_thread(
            fetch_live_detection, req.lat, req.lon, req.radius_km, req.window_days
        )
    except GEEUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Live Earth Engine scan failed: {exc}") from exc

    report = build_live_detection_report(
        location_name=req.name,
        lat=req.lat,
        lon=req.lon,
        window_days=req.window_days,
        grid_gdf=grid_gdf,
        recent_zones=recent_zones,
        baseline_zones=baseline_zones,
        passes=passes,
    )
    record_live_alerts(db, req.lat, req.lon, report.alerts)
    return report


@router.get("/live-detection/feed", response_model=list[AlertItem])
def get_live_detection_feed(
    limit: int = Query(default=25, ge=1, le=100),
    db: Session = Depends(get_db),
) -> list[AlertItem]:
    """Return latest environmental alerts stored across all monitored PostGIS locations."""
    _require_db()
    return list_recent_alerts(db, limit=limit)
