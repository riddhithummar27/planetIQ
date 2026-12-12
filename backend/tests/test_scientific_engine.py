"""Unit tests for all PlanetIQ scientific formulas, missing-data EHI rules, ML modules, and /environment/* endpoints."""
import asyncio
import json
import httpx
import numpy as np
import pandas as pd
import pytest
from app.engine.config_science import select_regional_reference
from app.engine.indicators import analyze_air_pollution, analyze_climate_and_temperature
from app.engine.ml_pipeline import ScientificClassifier, forecast_future_scenarios
from app.engine.normalisation import (
    compute_pollution_stress_and_score,
    normalise_higher_better,
    normalise_higher_worse,
)
from app.engine.preprocessing import (
    build_aoi_grid,
    compute_built_up_ratio_pct,
    compute_mndwi_array,
    compute_ndvi_array,
    compute_ndwi_array,
    compute_percentage_loss,
    compute_urban_expansion_pct,
    compute_vegetation_coverage_pct,
    compute_water_coverage_pct,
    parse_polygon_input,
)
from app.engine.scoring import classify_ehi, compute_ehi, compute_priority_index
from app.main import app
from app.schemas import SpectralMetrics
from app.services.air_quality_service import compute_eu_eaqi, compute_india_cpcb_naqi, compute_us_epa_aqi
from app.services.gee_service import compute_aoi_mean_metrics
from app.services.ml_models import model_suite


def test_ndvi_ndwi_mndwi_exact_formulas():
    nir = np.array([[0.50, 0.10]], dtype=np.float64)
    red = np.array([[0.10, 0.30]], dtype=np.float64)
    green = np.array([[0.20, 0.25]], dtype=np.float64)
    swir = np.array([[0.05, 0.40]], dtype=np.float64)

    ndvi = compute_ndvi_array(nir, red)
    ndwi = compute_ndwi_array(green, nir)
    mndwi = compute_mndwi_array(green, swir)

    assert ndvi[0, 0] == pytest.approx((0.50 - 0.10) / (0.50 + 0.10), abs=1e-6)
    assert ndvi[0, 1] == pytest.approx((0.10 - 0.30) / (0.10 + 0.30), abs=1e-6)
    assert ndwi[0, 0] == pytest.approx((0.20 - 0.50) / (0.20 + 0.50), abs=1e-6)
    assert mndwi[0, 0] == pytest.approx((0.20 - 0.05) / (0.20 + 0.05), abs=1e-6)
    assert mndwi[0, 1] == pytest.approx((0.25 - 0.40) / (0.25 + 0.40), abs=1e-6)


def test_vegetation_and_water_coverage_and_loss():
    # 4 valid pixels, 1 masked cloud/NaN pixel
    ndvi = np.array([[0.40, 0.30], [0.10, np.nan]])
    valid = np.array([[True, True], [True, False]])
    veg_cov = compute_vegetation_coverage_pct(ndvi, valid_land_mask=valid, ndvi_threshold=0.25)
    assert veg_cov == pytest.approx(66.67, abs=0.01)  # 2 of 3 valid pixels

    ndwi = np.array([[0.20, -0.10], [-0.20, np.nan]])
    mndwi = np.array([[0.30, 0.05], [-0.15, np.nan]])
    water_cov = compute_water_coverage_pct(ndwi, mndwi, valid_mask=valid, ndwi_threshold=0.05, mndwi_threshold=0.02)
    assert water_cov == pytest.approx(66.67, abs=0.01)

    built_mask = np.array([[False, False], [True, True]])
    built_pct = compute_built_up_ratio_pct(built_mask, valid_land_mask=valid)
    assert built_pct == pytest.approx(33.33, abs=0.01)

    assert compute_percentage_loss(50.0, 40.0) == pytest.approx(20.0, abs=0.01)
    assert compute_urban_expansion_pct(40.0, 50.0) == pytest.approx(25.0, abs=0.01)


def test_normalisation_and_pollution_ratio():
    # Higher = better
    assert normalise_higher_better(50.0, 10.0, 90.0) == pytest.approx(50.0, abs=1e-6)
    assert normalise_higher_better(120.0, 10.0, 90.0) == 100.0
    assert normalise_higher_better(None, 10.0, 90.0) is None

    # Higher = worse
    assert normalise_higher_worse(30.0, 10.0, 90.0) == pytest.approx(75.0, abs=1e-6)
    assert normalise_higher_worse(120.0, 10.0, 90.0) == 0.0

    # Air pollution R = Measured / Guideline, P = 100 * min(1, R / R_critical), Score = 100 - P
    r, p, score = compute_pollution_stress_and_score(measured=30.0, guideline=15.0, r_critical=5.0)
    assert r == pytest.approx(2.0, abs=1e-3)
    assert p == pytest.approx(40.0, abs=1e-2)
    assert score == pytest.approx(60.0, abs=1e-2)

    air = analyze_air_pollution({"pm25": 30.0, "s5p_no2": 120.0})
    assert air.ground_available is True
    assert air.satellite_column_available is True
    assert "pm10" in air.missing_pollutants
    assert air.confidence_pct < 100.0
    assert air.score is not None and 0.0 <= air.score <= 100.0


def test_temperature_anomaly_and_z_score_xarray():
    ref = select_regional_reference(21.2, 1200.0)
    hist_years = [2020, 2021, 2022, 2023, 2024]
    hist_lst = [30.0, 31.0, 30.0, 31.0, 30.5]  # mean = 30.5
    hist_air = [26.0, 26.2, 26.4, 26.6, 26.8]
    hist_rain = [1000.0, 1000.0, 1000.0, 1000.0, 1000.0]

    clim = analyze_climate_and_temperature(
        observed_lst_c=33.5,
        observed_air_temp_c=27.2,
        observed_rainfall_mm=800.0,
        historical_years=hist_years,
        historical_lst_series=hist_lst,
        historical_air_temp_series=hist_air,
        historical_rain_series=hist_rain,
        ref=ref,
    )
    assert clim.temp_anomaly_c == pytest.approx(3.0, abs=0.01)
    assert clim.temp_z_score is not None and clim.temp_z_score > 2.0
    assert clim.rainfall_anomaly_pct == pytest.approx(-20.0, abs=0.01)
    assert clim.spei_proxy_index is not None and clim.spei_proxy_index < 0.0
    assert clim.long_term_slope_c_per_yr == pytest.approx(0.2, abs=0.01)


def test_ehi_weights_missing_data_and_classification_thresholds():
    # Exact weighted formula: 0.25*80 + 0.20*60 + 0.25*70 + 0.20*50 + 0.10*90 = 20 + 12 + 17.5 + 10 + 9 = 68.5
    full = compute_ehi(
        vegetation_score=80.0,
        water_score=60.0,
        air_score=70.0,
        climate_score=50.0,
        landuse_score=90.0,
    )
    assert full.ehi == pytest.approx(68.5, abs=0.01)
    assert full.classification == "YELLOW"
    assert full.missing_indicators == []
    assert full.confidence_pct == pytest.approx(100.0, abs=0.1)

    # Prototype thresholds: RED 0-39, YELLOW 40-69, GREEN 70-100
    assert classify_ehi(39.0)[0] == "RED"
    assert classify_ehi(40.0)[0] == "YELLOW"
    assert classify_ehi(69.0)[0] == "YELLOW"
    assert classify_ehi(70.0)[0] == "GREEN"

    # Missing indicators: air & climate missing (0.45 weight missing -> remaining 0.55 weight renormalized!)
    # Does NOT treat missing data as 100 or 0:
    # Weighted sum = (0.25*80 + 0.20*60 + 0.10*90) / 0.55 = 41.0 / 0.55 = 74.55
    partial = compute_ehi(
        vegetation_score=80.0,
        water_score=60.0,
        air_score=None,
        climate_score=None,
        landuse_score=90.0,
    )
    assert partial.ehi == pytest.approx(74.55, abs=0.05)
    assert set(partial.missing_indicators) == {"air", "climate"}
    assert partial.confidence_pct == pytest.approx(55.0, abs=0.1)
    assert sum(partial.effective_weights.values()) == pytest.approx(1.0, abs=1e-3)

    # All missing -> INSUFFICIENT_DATA
    empty = compute_ehi(vegetation_score=None, water_score=None, air_score=None, climate_score=None, landuse_score=None)
    assert empty.ehi is None
    assert empty.classification == "INSUFFICIENT_DATA"


def test_priority_index_flags_local_hotspot_inside_green_ehi():
    ehi_green_with_local_air_spike = compute_ehi(
        vegetation_score=92.0,
        water_score=90.0,
        air_score=22.0,  # severe local pollution hotspot despite high EHI=72.1
        climate_score=80.0,
        landuse_score=80.0,
    )
    assert ehi_green_with_local_air_spike.classification == "GREEN"
    epi = compute_priority_index(
        ehi_result=ehi_green_with_local_air_spike,
        historical_ehi_change=-6.0,
        built_up_ratio_pct=65.0,
    )
    assert epi.sensitivity_hotspot_component > 70.0
    assert epi.priority_tier in {"HIGH", "CRITICAL"}


def test_ml_transparency_and_xgboost_scenarios():
    clf = ScientificClassifier()
    res = clf.predict(feature_row={"ndvi": 0.3}, rule_ehi=55.0, rule_confidence_pct=88.0)
    assert res.model_status == "FALLBACK_RULE_BASED_UNLABELED"
    assert res.predicted_category == "YELLOW"

    train_info = clf.load_and_train_from_verified_file()
    if train_info is not None:
        assert train_info["trained"] is True
        assert train_info["samples"] >= 20
        assert (train_info["cv_accuracy"] or 0.0) >= 0.70
        pred_real = clf.predict(
            feature_row={
                "ndvi": 0.78, "vegetation_coverage_pct": 88.0, "ndwi": -0.2, "mndwi": -0.2,
                "water_coverage_pct": 4.0, "s5p_no2_umol_m2": 32.0, "temp_anomaly_c": -0.5,
                "rainfall_anomaly_pct": 5.0, "built_up_ratio_pct": 2.0, "historical_ehi_change": 0.0,
            },
            rule_ehi=75.0,
            rule_confidence_pct=95.0,
        )
        assert pred_real.model_status == "TRAINED_ON_VERIFIED_LABELS"
        assert pred_real.predicted_category == "GREEN"
        assert len(pred_real.feature_importance) == 10

    hist_df = pd.DataFrame(
        {
            "year": [2020, 2021, 2022, 2023, 2024, 2025],
            "ehi": [64.0, 62.0, 59.0, 56.5, 54.0, 52.0],
            "vegetation_coverage_pct": [42.0, 40.0, 38.5, 37.0, 35.5, 34.0],
            "water_coverage_pct": [9.0, 8.6, 8.2, 7.9, 7.6, 7.2],
            "s5p_no2_umol_m2": [72.0, 78.0, 84.0, 90.0, 95.0, 102.0],
            "temp_anomaly_c": [0.2, 0.4, 0.6, 0.9, 1.1, 1.3],
        }
    )
    status, projections, _ = forecast_future_scenarios(hist_df)
    assert status == "XGBOOST_HISTORICAL_FIT"
    assert len(projections) == 6  # (2, 5, 10) x (Scenario A, Scenario B)
    for horizon in (2, 5, 10):
        a = next(p for p in projections if p.horizon_years == horizon and p.scenario == "scenario_a_current_trend")
        b = next(p for p in projections if p.horizon_years == horizon and p.scenario == "scenario_b_intervention")
        assert b.projected_ehi > a.projected_ehi
        assert a.uncertainty_low_ehi <= a.projected_ehi <= a.uncertainty_high_ehi


def test_polygon_grid_and_all_scientific_endpoints():
    poly_geojson = json.dumps(
        {
            "type": "Polygon",
            "coordinates": [[[72.88, 21.22], [72.92, 21.22], [72.92, 21.26], [72.88, 21.26], [72.88, 21.22]]],
        }
    )
    geom = parse_polygon_input(poly_geojson)
    grid = build_aoi_grid(geom, grid_size=4)
    assert len(grid) == 16
    assert (grid["area_sq_km"] > 0).all()

    endpoints = [
        "/environment/analyze",
        "/environment/vegetation",
        "/environment/water",
        "/environment/air",
        "/environment/climate",
        "/environment/landuse",
        "/environment/history",
        "/environment/predictions",
        "/environment/priority",
        "/environment/map-cells",
    ]

    async def _call_all():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            for ep in endpoints:
                r = await client.get(
                    ep,
                    params={"bbox": "72.88,21.22,72.92,21.26", "mode": "demo", "grid_size": 3},
                )
                assert r.status_code == 200, f"{ep} returned {r.status_code}: {r.text}"
                body = r.json()
                assert body["data_origin"] == "DEMO"
                assert "ehi" in body and "classification" in body
                assert "data_sources" in body and "data_confidence_pct" in body
                assert "missing_indicators" in body and "calculation_explanations" in body

    asyncio.run(_call_all())


def test_us_epa_and_india_cpcb_aqi_breakpoints():
    # Audit benchmarks: PM2.5 = 61.3 and 37.0 ug/m3
    assert compute_us_epa_aqi(pm2_5=61.3) == 155.0
    assert compute_india_cpcb_naqi(pm2_5=61.3) == 104.0
    assert compute_eu_eaqi(pm2_5=61.3) == 66.0

    assert compute_us_epa_aqi(pm2_5=37.0) == 105.0
    assert compute_india_cpcb_naqi(pm2_5=37.0) == 62.0
    assert compute_eu_eaqi(pm2_5=37.0) == 53.0

    # Good baseline check
    assert compute_us_epa_aqi(pm2_5=6.0) < 50.0
    assert compute_india_cpcb_naqi(pm2_5=15.0) < 50.0
    assert compute_eu_eaqi(pm2_5=4.0) < 20.0


def test_reconciled_composite_score_and_nonlinear_forecast():
    m = SpectralMetrics(
        ndvi=0.297, evi=0.167, ndwi=-0.351, mndwi=-0.358, lst_c=36.1,
        no2_umol_m2=61.7, so2_umol_m2=40.0, co_mmol_m2=26.0, aerosol_index=0.2,
        urban_fraction=0.613, tree_ratio_pct=12.1, water_ratio_pct=0.1, built_ratio_pct=61.3,
        pm25=59.7, pm10=92.0, aqi=154.0, us_epa_aqi=154.0, india_cpcb_naqi=100.0, european_aqi=88.0,
    )
    scores, _ = model_suite.evaluate(m)
    expected_mean = round((scores.water_score + scores.vegetation_score + scores.pollution_score) / 3.0)
    assert scores.health_score == expected_mean

    forecasts = model_suite.forecast(m, [], scores)
    assert len(forecasts) == 9
    assert all("CMIP6" in f.model_used or "Damped" in f.model_used or "Additive" in f.model_used for f in forecasts)
    si_10 = next(f for f in forecasts if f.horizon_years == 10 and f.scenario == "sustainable_intervention")
    # Local canopy sensitivity decouples local planting from regional airshed PM2.5 (< 5%)
    assert abs(si_10.pollution_change_pct) <= 5.0
    assert si_10.health_ci_low is not None and si_10.health_ci_high is not None


def test_aoi_mean_preserves_zero_water_and_consistency():
    cells = [
        SpectralMetrics(
            ndvi=0.18, evi=0.14, ndwi=-0.16, mndwi=-0.24, lst_c=33.5,
            no2_umol_m2=65.0, so2_umol_m2=40.0, co_mmol_m2=28.0, aerosol_index=0.3,
            urban_fraction=0.88, tree_ratio_pct=0.0, water_ratio_pct=0.0, built_ratio_pct=96.0,
        ),
        SpectralMetrics(
            ndvi=0.22, evi=0.18, ndwi=-0.14, mndwi=-0.20, lst_c=32.5,
            no2_umol_m2=61.0, so2_umol_m2=36.0, co_mmol_m2=26.0, aerosol_index=0.2,
            urban_fraction=0.82, tree_ratio_pct=4.0, water_ratio_pct=0.0, built_ratio_pct=90.0,
        ),
    ]
    mean_m = compute_aoi_mean_metrics(cells)
    assert mean_m.ndvi == pytest.approx(0.20, abs=1e-4)
    assert mean_m.mndwi == pytest.approx(-0.22, abs=1e-4)
    assert mean_m.water_ratio_pct == 0.0
    assert mean_m.tree_ratio_pct == pytest.approx(2.0, abs=0.1)
    assert mean_m.built_ratio_pct == pytest.approx(93.0, abs=0.1)
