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
from app.services.air_quality_service import fetch_ground_air_quality, fetch_historical_climate_archive
from app.services.gee_service import (
    GEEUnavailableError,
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

    osm_ctx, aq, climate_archive = await asyncio.gather(
        fetch_osm_context(req.lat, req.lon),
        fetch_ground_air_quality(req.lat, req.lon),
        fetch_historical_climate_archive(req.lat, req.lon, 2020, max(2025, req.year)),
    )
    for pt in history:
        if pt.year in climate_archive:
            mean_t, rain_mm, _ = climate_archive[pt.year]
            pt.air_temp_c = mean_t
            pt.rainfall_mm = rain_mm
    resolved = await reverse_geocode(req.lat, req.lon) if not req.display_name else None
    display_name = req.display_name or (resolved.display_name if resolved else req.name)
    country = resolved.country if resolved else ""

    zone_records: list[dict] = []
    for idx, row in grid_gdf.iterrows():
        metrics = zone_metrics[int(idx)]
        # Modulate local ground PM2.5/AQI slightly by local built-up vs tree canopy ratio
        local_factor = 1.0 + (metrics.built_ratio_pct - metrics.tree_ratio_pct) * 0.002
        local_factor = max(0.75, min(1.25, local_factor))
        metrics.pm25 = round(aq.pm2_5 * local_factor, 1)
        metrics.pm10 = round(aq.pm10 * local_factor, 1)
        metrics.aqi = round(aq.european_aqi * local_factor, 0)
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

    central_record = next((z for z in zone_records if "Central" in z["zone_name"]), zone_records[0])
    central_scores = central_record["scores"]
    central_metrics = central_record["metrics"]

    recs = generate_recommendations(req.name, central_metrics, central_scores)
    alerts = detect_alerts(req.name, central_metrics, central_scores, history)

    saved = save_location_analysis(
        db,
        name=req.name,
        display_name=display_name,
        country=country,
        lat=req.lat,
        lon=req.lon,
        osm_context=osm_ctx,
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

    lines = [
        "PlanetIQ — Global Environmental Intelligence Report",
        "====================================================",
        f"Location: {a.display_name} ({a.lat:.4f}, {a.lon:.4f})",
        f"Observed Year: {a.observed_year}",
        f"Data Source: {a.data_source}",
        "",
        f"Overall Environmental Health Score: {a.scores.health_score}/100 ({a.scores.stress_label} [{a.scores.stress_level.upper()}])",
        f"  - Water Analysis Score:      {a.scores.water_score}/100 (NDWI={a.metrics.ndwi:.3f}, MNDWI={a.metrics.mndwi:.3f})",
        f"  - Vegetation Analysis Score: {a.scores.vegetation_score}/100 (NDVI={a.metrics.ndvi:.3f}, EVI={a.metrics.evi:.3f}, LST={a.metrics.lst_c:.1f} C)",
        f"  - Pollution Analysis Score:  {a.scores.pollution_score}/100 (NO2={a.metrics.no2_umol_m2:.1f}, SO2={a.metrics.so2_umol_m2:.1f}, CO={a.metrics.co_mmol_m2:.1f}, Aerosol={a.metrics.aerosol_index:.2f})",
        "",
        "Key Classification Reasons:",
        *[f"  * {r}" for r in a.reasons],
        "",
        "Historical Observations:",
        *[
            f"  * {h.year}: Health={h.health_score}/100, NDVI={h.ndvi:.3f}, MNDWI={h.mndwi:.3f}, LST={h.lst_c:.1f} C, NO2={h.no2_umol_m2:.1f}"
            for h in a.history
        ],
        "",
        "Future Scenario Predictions (XGBoost + Random Forest):",
        *[
            f"  * {f.horizon_years}y ({f.scenario}): Health={f.projected_health_score}/100, Veg={f.vegetation_change_pct:+.1f}%, Water={f.water_change_pct:+.1f}%, Air={f.pollution_change_pct:+.1f}%"
            for f in forecasts
        ],
        "",
        "AI Environmental Recommendations:",
        *[f"  * [{r.priority} - {r.category}] {r.title}: {r.action}" for r in a.recommendations],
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
