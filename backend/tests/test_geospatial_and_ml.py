"""Unit tests for PlanetIQ geospatial indices, Random Forest/XGBoost models, and FastAPI health."""
import asyncio
import httpx
import numpy as np
from app.main import app
from app.schemas import HistoricalPoint, SatellitePassInfo, SpectralMetrics
from app.services.geospatial import build_zone_grid, compute_spectral_indices_from_arrays
from app.services.live_detection import build_live_detection_report
from app.services.ml_models import model_suite
from app.services.recommendations import detect_alerts, generate_recommendations


def test_spectral_indices_and_zone_grid():
    grid = build_zone_grid(19.0544, 72.8258, radius_km=3.0)
    assert len(grid) == 25
    assert (grid["area_sq_km"] > 0).all()

    red = np.full((8, 8), 0.08)
    green = np.full((8, 8), 0.12)
    blue = np.full((8, 8), 0.06)
    nir = np.full((8, 8), 0.42)
    swir1 = np.full((8, 8), 0.14)
    idx = compute_spectral_indices_from_arrays(red, green, blue, nir, swir1)
    assert idx["ndvi"] > 0.6
    assert idx["evi"] > 0.3
    assert idx["ndwi"] < 0
    assert idx["mndwi"] < 0


def test_random_forest_and_xgboost_pipeline():
    stressed = SpectralMetrics(
        ndvi=0.08, evi=0.06, ndwi=-0.22, mndwi=-0.25, lst_c=38.5,
        no2_umol_m2=155.0, so2_umol_m2=210.0, co_mmol_m2=42.0, aerosol_index=1.8, urban_fraction=0.88,
        tree_ratio_pct=4.5, water_ratio_pct=1.0, built_ratio_pct=88.0, pm25=72.0, aqi=165.0,
    )
    scores, reasons = model_suite.evaluate(stressed)
    assert scores.stress_level == "red"
    assert scores.health_score < 45
    assert len(reasons) >= 2

    healthy = SpectralMetrics(
        ndvi=0.68, evi=0.55, ndwi=0.18, mndwi=0.22, lst_c=24.0,
        no2_umol_m2=20.0, so2_umol_m2=25.0, co_mmol_m2=19.0, aerosol_index=-0.2, urban_fraction=0.08,
        tree_ratio_pct=74.0, water_ratio_pct=12.0, built_ratio_pct=8.0, pm25=9.5, aqi=25.0,
    )
    h_scores, _ = model_suite.evaluate(healthy)
    assert h_scores.stress_level == "green"
    assert h_scores.health_score >= 68

    aquatic = SpectralMetrics(
        ndvi=-0.22, evi=-0.06, ndwi=0.35, mndwi=0.55, lst_c=26.5,
        no2_umol_m2=40.0, so2_umol_m2=45.0, co_mmol_m2=22.0, aerosol_index=-0.1, urban_fraction=0.02,
        tree_ratio_pct=0.0, water_ratio_pct=96.0, built_ratio_pct=1.0, pm25=14.0, aqi=35.0,
    )
    aq_scores, _ = model_suite.evaluate(aquatic)
    assert aq_scores.stress_level == "green"

    history = [
        HistoricalPoint(
            year=2020, ndvi=0.20, evi=0.16, ndwi=-0.15, mndwi=-0.18, lst_c=35.0,
            no2_umol_m2=110.0, so2_umol_m2=160.0, co_mmol_m2=36.0, aerosol_index=1.2, urban_fraction=0.75,
            water_score=48, vegetation_score=45, pollution_score=55, health_score=49,
        ),
        HistoricalPoint(
            year=2025, ndvi=0.11, evi=0.09, ndwi=-0.22, mndwi=-0.25, lst_c=38.5,
            no2_umol_m2=150.0, so2_umol_m2=210.0, co_mmol_m2=42.0, aerosol_index=1.8, urban_fraction=0.84,
            water_score=42, vegetation_score=34, pollution_score=40, health_score=38,
        ),
    ]
    forecasts = model_suite.forecast(stressed, history, scores)
    assert len(forecasts) == 9
    for h in (2, 5, 10):
        by_s = {f.scenario: f for f in forecasts if f.horizon_years == h}
        assert by_s["high_stress"].projected_health_score <= by_s["baseline_drift"].projected_health_score <= by_s["sustainable_intervention"].projected_health_score
    recs = generate_recommendations("Bandra West", stressed, scores)
    alerts = detect_alerts("Bandra West", stressed, scores, history)
    assert len(recs) == 3
    assert any(a.severity == "High" for a in alerts)


def test_health_endpoint_responds_cleanly():
    async def _call():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.get("/api/health")

    resp = asyncio.run(_call())
    assert resp.status_code == 200
    body = resp.json()
    assert body["ml_models"]["ready"] is True
    assert "database" in body and "earth_engine" in body


def test_live_detection_anomaly_report():
    grid = build_zone_grid(19.0544, 72.8258, radius_km=3.0)
    baseline = [
        SpectralMetrics(
            ndvi=0.35, evi=0.28, ndwi=0.05, mndwi=0.10, lst_c=29.0,
            no2_umol_m2=75.0, so2_umol_m2=80.0, co_mmol_m2=28.0, aerosol_index=0.1, urban_fraction=0.45,
        )
        for _ in range(25)
    ]
    recent = [
        SpectralMetrics(
            ndvi=0.22, evi=0.18, ndwi=-0.05, mndwi=0.02, lst_c=33.2,
            no2_umol_m2=135.0, so2_umol_m2=120.0, co_mmol_m2=35.0, aerosol_index=0.9, urban_fraction=0.52,
        )
        for _ in range(25)
    ]
    passes = [
        SatellitePassInfo(sensor="Sentinel-2 SR", latest_acquisition="2026-12-07 05:53 UTC", scenes_found=3),
        SatellitePassInfo(sensor="Sentinel-5P NRTI", latest_acquisition="2026-12-09 04:55 UTC", scenes_found=14),
        SatellitePassInfo(sensor="Landsat 9 C2", latest_acquisition="2026-12-01 05:34 UTC", scenes_found=1),
    ]
    report = build_live_detection_report(
        location_name="Bandra West",
        lat=19.0544,
        lon=72.8258,
        window_days=30,
        grid_gdf=grid,
        recent_zones=recent,
        baseline_zones=baseline,
        passes=passes,
    )
    assert report.overall_status == "red"
    assert len(report.hotspots.features) == 25
    assert report.deltas.ndvi_delta_pct < -15.0
    assert report.deltas.lst_delta_c >= 4.0
    assert any(a.severity == "High" for a in report.alerts)
