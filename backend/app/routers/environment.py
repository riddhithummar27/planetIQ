"""FastAPI endpoints for PlanetIQ environmental intelligence."""
import asyncio
import re
from typing import Literal
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import PlainTextResponse, Response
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
    SpectralMetrics,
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
from app.services.scoring_engine import (
    HistoricalYearRecord,
    LandRatios,
    PlanetIQReportData,
    ScenarioProjection,
    calc_chronic_pm25_compliance,
)
from app.services.gee_service import (
    GEEUnavailableError,
    compute_aoi_mean_metrics,
    fetch_live_detection,
    fetch_location_satellite_data,
    initialize_gee,
)
from app.services.live_detection import build_live_detection_report
from app.services.ml_models import (
    compute_overall_health_score,
    compute_pollution_burden_pct,
    model_suite,
    reconcile_land_cover_ratios,
)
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

    existing = find_location_near(db, req.lat, req.lon, radius_deg=0.0015)
    if existing is not None and not req.force_refresh:
        meta = (existing.osm_context or {}).get("analysis_meta") or {}
        if (
            meta.get("schema_version") == 10
            and abs(existing.latitude - req.lat) < 0.0015
            and abs(existing.longitude - req.lon) < 0.0015
            and abs(float(meta.get("radius_km", -1.0)) - req.radius_km) < 0.05
            and int(meta.get("target_year", 0)) == req.year
        ):
            cached = build_analysis_response(db, existing)
            if len(cached.history) >= 7 and cached.provenance:
                return cached

    try:
        (
            (grid_gdf, zone_metrics, history, satellite_tile_url, eo_provenance),
            osm_ctx,
            aq,
            climate_archive,
            power_clim,
        ) = await asyncio.gather(
            asyncio.to_thread(fetch_location_satellite_data, req.lat, req.lon, req.radius_km, req.year),
            fetch_osm_context(req.lat, req.lon),
            fetch_ground_air_quality(req.lat, req.lon, target_year=req.year),
            fetch_historical_climate_archive(req.lat, req.lon, 2020, max(2026, req.year)),
            fetch_nasa_power_climatology(req.lat, req.lon),
        )
    except GEEUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Google Earth Engine query failed: {exc}") from exc
    annual_rain_mm = float(power_clim.get("baseline_rain_mm") or 0.0) or None
    mean_air_temp_c = float(power_clim.get("baseline_temp_c") or 0.0) or None
    era5_mt = eo_provenance.get("era5_monthly_temp_c") or None
    era5_mp = eo_provenance.get("era5_monthly_precip_mm") or None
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

    chronic = calc_chronic_pm25_compliance(aq.pm2_5, country=country)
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
        metrics.eu_eaqi_category = aq.eu_eaqi_category
        metrics.aqi = metrics.us_epa_aqi
        metrics.aqi_category = _epa_category(metrics.us_epa_aqi)
        metrics.aqi_basis = aq.aqi_basis
        metrics.aqi_source = aq.source_label
        metrics.soil_wetness_index = soil_wet
        metrics.who_2021_annual_ratio = round(metrics.pm25 / 5.0, 2)
        metrics.national_annual_limit_ug_m3 = float(chronic["national_annual_limit_ug_m3"])
        metrics.national_annual_ratio = round(metrics.pm25 / float(chronic["national_annual_limit_ug_m3"]), 2)
        metrics.air_pollution_ratio_pct = compute_pollution_burden_pct(metrics, include_surface_aq=True)

        scores, reasons = model_suite.evaluate(
            metrics,
            lat=req.lat,
            annual_rain_mm=annual_rain_mm,
            mean_air_temp_c=mean_air_temp_c,
            monthly_temp_c=era5_mt,
            monthly_precip_mm=era5_mp,
            include_surface_aq=True,
        )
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

    # Compute true AOI spatial mean across all 25 equal cells
    aoi_metrics = compute_aoi_mean_metrics([z["metrics"] for z in zone_records])
    aoi_metrics.pm25 = round(aq.pm2_5, 1)
    aoi_metrics.pm10 = round(aq.pm10, 1)
    aoi_metrics.us_epa_aqi = aq.us_epa_aqi
    aoi_metrics.india_cpcb_naqi = aq.india_cpcb_naqi
    aoi_metrics.european_aqi = aq.european_aqi
    aoi_metrics.eu_eaqi_category = aq.eu_eaqi_category
    aoi_metrics.aqi = aq.us_epa_aqi
    aoi_metrics.aqi_category = aq.aqi_category
    aoi_metrics.aqi_basis = aq.aqi_basis
    aoi_metrics.aqi_source = aq.source_label
    aoi_metrics.soil_wetness_index = soil_wet
    aoi_metrics.who_2021_annual_ratio = float(chronic["who_2021_annual_ratio"])
    aoi_metrics.national_annual_limit_ug_m3 = float(chronic["national_annual_limit_ug_m3"])
    aoi_metrics.national_annual_ratio = float(chronic["national_annual_ratio"])
    aoi_metrics.air_pollution_ratio_pct = compute_pollution_burden_pct(aoi_metrics, include_surface_aq=True)
    aoi_scores, aoi_reasons = model_suite.evaluate(
        aoi_metrics,
        lat=req.lat,
        annual_rain_mm=annual_rain_mm,
        mean_air_temp_c=mean_air_temp_c,
        monthly_temp_c=era5_mt,
        monthly_precip_mm=era5_mp,
        include_surface_aq=True,
    )
    overall_health_score = compute_overall_health_score(
        aoi_scores.water_score, aoi_scores.vegetation_score, aoi_scores.pollution_score
    )
    aoi_scores.health_score = overall_health_score

    # Strict Historical Time-Series Consistency:
    # Evaluate ALL years (2020..target_year) on the SAME satellite-only track (exclude CAMS PM2.5 step-change)
    for pt in history:
        pt_m = SpectralMetrics(
            ndvi=pt.ndvi, evi=pt.evi, ndwi=pt.ndwi, mndwi=pt.mndwi, lst_c=pt.lst_c,
            rural_lst_c=aoi_metrics.rural_lst_c, lst_anomaly_c=round(pt.lst_c - (aoi_metrics.rural_lst_c or pt.lst_c), 2),
            no2_umol_m2=pt.no2_umol_m2, so2_umol_m2=pt.so2_umol_m2, co_mmol_m2=pt.co_mmol_m2,
            aerosol_index=pt.aerosol_index, urban_fraction=pt.urban_fraction,
            tree_ratio_pct=pt.tree_ratio_pct, water_ratio_pct=pt.water_ratio_pct,
            built_ratio_pct=pt.built_ratio_pct, other_ratio_pct=pt.other_ratio_pct,
            soil_wetness_index=soil_wet, biome_num=aoi_metrics.biome_num,
            koppen_class=aoi_metrics.koppen_class, koppen_group=aoi_metrics.koppen_group,
            jrc_water_change_pct=aoi_metrics.jrc_water_change_pct,
            coastal_ocean_masked=aoi_metrics.coastal_ocean_masked,
            ocean_fraction_pct=aoi_metrics.ocean_fraction_pct,
        )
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
            pt.other_ratio_pct = aoi_metrics.other_ratio_pct
            pt_m = aoi_metrics
        pt_scores, _ = model_suite.evaluate(
            pt_m,
            lat=req.lat,
            annual_rain_mm=annual_rain_mm,
            mean_air_temp_c=mean_air_temp_c,
            monthly_temp_c=era5_mt,
            monthly_precip_mm=era5_mp,
            include_surface_aq=False,
        )
        pt.water_score = pt_scores.water_score
        pt.vegetation_score = pt_scores.vegetation_score
        pt.pollution_score = pt_scores.pollution_score
        pt.health_score = pt_scores.health_score
        pt.is_covid_anomaly = pt.year == 2020
        pt.methodology_track = f"consistent_satellite_2020_{req.year}"

    recs = generate_recommendations(place_name, aoi_metrics, aoi_scores)
    alerts = detect_alerts(place_name, aoi_metrics, aoi_scores, history)

    s2_cnt = int(eo_provenance.get("s2_clear_scenes") or 0)
    ls_cnt = int(eo_provenance.get("landsat_clear_scenes") or 0)
    provenance_block = {
        **eo_provenance,
        "koppen_class": aoi_metrics.koppen_class,
        "koppen_group": aoi_metrics.koppen_group,
        "meta_canopy_pct": aoi_metrics.meta_canopy_pct,
        "eu_eaqi_category": aoi_metrics.eu_eaqi_category,
        "cams_domain": aq.cams_domain,
        "cams_resolution_km": aq.cams_resolution_km,
        "cams_snapped_lat": aq.cams_snapped_lat,
        "cams_snapped_lon": aq.cams_snapped_lon,
        "aq_averaging_period": aq.averaging_period,
        "aqi_basis": aq.aqi_basis,
        "openaq_station_name": aq.openaq_station_name,
        "openaq_distance_km": aq.openaq_distance_km,
        "openaq_coverage_pct": aq.openaq_coverage_pct,
        "openaq_status": aq.openaq_status,
        "who_2021_annual_ratio": chronic["who_2021_annual_ratio"],
        "national_annual_limit_label": chronic["national_annual_limit_label"],
        "national_annual_ratio": chronic["national_annual_ratio"],
        "attribution": aq.attribution,
        "pillar_confidence": {
            "vegetation": "High" if s2_cnt >= 6 else ("Medium" if s2_cnt >= 2 else "Low"),
            "water_hydrology": "High" if s2_cnt >= 4 else "Medium",
            "thermal_uhi": "High" if ls_cnt >= 4 and aoi_metrics.rural_lst_c is not None else "Medium",
            "air_quality": aq.aq_confidence_tier,
        },
    }

    analysis_meta = {
        "schema_version": 10,
        "radius_km": req.radius_km,
        "target_year": req.year,
        "european_aqi": aoi_metrics.european_aqi,
        "aqi_source": aq.source_label,
        "soil_wetness_index": soil_wet,
        "aoi_metrics": aoi_metrics.model_dump(),
        "aoi_scores": aoi_scores.model_dump(),
        "aoi_reasons": aoi_reasons,
        "provenance": provenance_block,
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
    tree_effort: float = Query(default=1.0, ge=0.2, le=1.5),
    water_effort: float = Query(default=1.0, ge=0.2, le=1.5),
    air_effort: float = Query(default=1.0, ge=0.2, le=1.5),
    db: Session = Depends(get_db),
) -> PredictionsResponse:
    """Run CMIP6 + damped 20y Theil-Sen, rolling hindcast conformal CI & additive 3-track 2/5/10y forecasts."""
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
    prov = analysis.provenance or {}
    forecasts, trajectory, diagnostics, backtest, cmip6_out, headroom = model_suite.forecast_bundle(
        analysis.metrics,
        analysis.history,
        analysis.scores,
        policy_momentum_score=policy_summary.policy_momentum_score,
        domain_coverage=policy_summary.domain_coverage,
        tree_effort=tree_effort,
        water_effort=water_effort,
        air_effort=air_effort,
        climate_backbone_20y=prov.get("climate_backbone_20y"),
        cmip6_forcing=prov.get("cmip6_forcing"),
    )
    return PredictionsResponse(
        location_name=analysis.name,
        baseline_year=analysis.observed_year,
        baseline_scores=analysis.scores,
        forecasts=forecasts,
        trajectory_series=trajectory,
        trend_diagnostics=diagnostics,
        backtest=backtest,
        cmip6_forcing=cmip6_out,
        plantable_headroom_pct=headroom,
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


@router.get("/reports/export")
async def export_report(
    location_name: str = Query(..., min_length=1),
    format: Literal["pdf", "txt"] = Query(default="pdf"),
    db: Session = Depends(get_db),
) -> Response:
    """Export a downloadable PDF dossier (or plain text brief) with charts, maps, and web research."""
    _require_db()
    loc = get_location_by_name(db, location_name)
    if loc is None:
        raise HTTPException(status_code=404, detail=f"Location '{location_name}' has not been analyzed yet.")
    a = build_analysis_response(db, loc)
    prov = a.provenance or {}
    forecasts, _, _, backtest, _, _ = model_suite.forecast_bundle(
        a.metrics,
        a.history,
        a.scores,
        climate_backbone_20y=prov.get("climate_backbone_20y"),
        cmip6_forcing=prov.get("cmip6_forcing"),
    )

    tree_pct, water_pct, built_pct, other_pct = reconcile_land_cover_ratios(
        a.metrics.tree_ratio_pct, a.metrics.water_ratio_pct, a.metrics.built_ratio_pct
    )
    sat_hist_score = next((h.health_score for h in a.history if h.year == a.observed_year), None)
    validated_report = PlanetIQReportData(
        location_name=a.display_name,
        latitude=a.lat,
        longitude=a.lon,
        aoi_radius_km=a.radius_km,
        observed_year=a.observed_year,
        land_ratios=LandRatios(
            tree_pct=tree_pct,
            water_pct=water_pct,
            built_up_pct=built_pct,
            other_pct=other_pct,
        ),
        ndwi=a.metrics.ndwi,
        mndwi=a.metrics.mndwi,
        ndvi=a.metrics.ndvi,
        evi=a.metrics.evi,
        lst_c=a.metrics.lst_c,
        pm25_ug_m3=a.metrics.pm25,
        no2_umol_m2=a.metrics.no2_umol_m2,
        water_score=a.scores.water_score,
        vegetation_score=a.scores.vegetation_score,
        pollution_score=a.scores.pollution_score,
        sat_baseline_health_score=sat_hist_score,
        history=[
            HistoricalYearRecord(
                year=h.year,
                health_score=h.health_score,
                ndvi=h.ndvi,
                mndwi=h.mndwi,
                tree_pct=h.tree_ratio_pct,
                water_pct=h.water_ratio_pct,
                lst_c=h.lst_c,
                no2_umol_m2=h.no2_umol_m2,
            )
            for h in a.history
        ],
        projections=[
            ScenarioProjection(
                horizon_years=f.horizon_years,  # type: ignore[arg-type]
                scenario=f.scenario,
                health_score=f.projected_health_score,
                veg_delta_pct=f.vegetation_change_pct,
                water_delta_pct=f.water_change_pct,
                air_delta_pct=f.pollution_change_pct,
            )
            for f in forecasts
            if f.horizon_years in (2, 5, 10)
        ],
        provenance=a.provenance,
    )
    safe_slug = re.sub(r"[^a-z0-9-]+", "-", a.name.lower()).strip("-") or "report"
    if format == "txt":
        rec_lines = [f"[{r.priority} - {r.category}] {r.title}: {r.action}" for r in a.recommendations]
        return PlainTextResponse(
            content=validated_report.render_report(recommendations=rec_lines),
            headers={"Content-Disposition": f'attachment; filename="planetiq-{safe_slug}.txt"'},
        )

    policy_research = None
    try:
        policy_research = await asyncio.wait_for(
            research_policies_and_blogs(
                location_name=a.name,
                display_name=a.display_name,
                country=a.country,
                water_score=a.scores.water_score,
                vegetation_score=a.scores.vegetation_score,
                pollution_score=a.scores.pollution_score,
            ),
            timeout=10.0,
        )
    except Exception:  # noqa: BLE001
        policy_research = None

    from app.services.pdf_report_service import build_environmental_pdf

    pdf_bytes = await asyncio.to_thread(
        build_environmental_pdf,
        analysis=a,
        report=validated_report,
        forecasts=forecasts,
        policy_research=policy_research,
        backtest=backtest,
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="planetiq-{safe_slug}.pdf"'},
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
