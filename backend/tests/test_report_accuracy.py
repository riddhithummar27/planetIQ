"""Comprehensive pytest suite verifying mathematical, scientific, and geographical accuracy of PlanetIQ reports."""
import pytest
from app.schemas import HistoricalPoint, SpectralMetrics
from app.services.air_quality_service import (
    compute_eu_eaqi,
    compute_india_cpcb_naqi,
    compute_us_epa_aqi,
)
from app.services.gee_service import compute_aoi_mean_metrics
from app.services.geospatial import build_zone_grid
from app.services.ml_models import (
    compute_overall_health_score,
    model_suite,
    reconcile_land_cover_ratios,
)
from app.services.scoring_engine import (
    HistoricalYearRecord,
    LandRatios,
    PlanetIQReportData,
    calc_eu_eaqi_pm25,
    calc_india_cpcb_pm25,
    calc_us_epa_pm25,
)


def test_exact_aoi_grid_centering_around_input_coordinates():
    target_lat, target_lon = 21.2147, 72.8887
    gdf = build_zone_grid(target_lat, target_lon, radius_km=1.0, grid_size=5)
    assert len(gdf) == 25
    bounds = gdf.total_bounds  # minx, miny, maxx, maxy
    center_lon = (bounds[0] + bounds[2]) / 2.0
    center_lat = (bounds[1] + bounds[3]) / 2.0
    assert center_lat == pytest.approx(target_lat, abs=1e-6)
    assert center_lon == pytest.approx(target_lon, abs=1e-6)


def test_deterministic_aqi_piecewise_linear_functions():
    # Audit benchmarks: PM2.5 = 61.3 ug/m3 and 37.0 ug/m3 under May 2024 US EPA, continuous CPCB, revised 2024 EU EAQI
    assert compute_us_epa_aqi(pm2_5=61.3) == 155.0
    assert compute_india_cpcb_naqi(pm2_5=61.3) == 104.0
    assert compute_eu_eaqi(pm2_5=61.3) == 66.0

    assert compute_us_epa_aqi(pm2_5=37.0) == 105.0
    assert compute_india_cpcb_naqi(pm2_5=37.0) == 62.0
    assert compute_eu_eaqi(pm2_5=37.0) == 53.0

    # Boundary & chronic compliance checks
    assert compute_us_epa_aqi(pm2_5=9.0) == 50.0
    assert compute_us_epa_aqi(pm2_5=55.5) == 151.0
    assert compute_india_cpcb_naqi(pm2_5=30.0) == 50.0
    assert compute_eu_eaqi(pm2_5=5.0) == 20.0
    assert compute_eu_eaqi(pm2_5=15.0) == 40.0


@pytest.mark.parametrize(
    "tree_in,water_in,built_in",
    [
        (12.1, 0.1, 61.3),
        (0.3, 0.0, 95.1),
        (33.34, 33.34, 33.34),
        (60.0, 30.0, 20.0),
        (0.0, 0.0, 0.0),
        (99.96, 0.06, 0.06),
    ],
)
def test_dynamic_world_land_ratios_sum_to_100_percent(tree_in: float, water_in: float, built_in: float):
    tree_r, water_r, built_r, other_r = reconcile_land_cover_ratios(tree_in, water_in, built_in)
    assert tree_r >= 0.0 and water_r >= 0.0 and built_r >= 0.0 and other_r >= 0.0
    assert round(tree_r + water_r + built_r + other_r, 1) == 100.0


def test_single_source_composite_scoring_and_summary_history_equality():
    cells = [
        SpectralMetrics(
            ndvi=0.297, evi=0.167, ndwi=-0.351, mndwi=-0.358, lst_c=36.1,
            no2_umol_m2=61.7, so2_umol_m2=40.0, co_mmol_m2=26.0, aerosol_index=0.2,
            urban_fraction=0.613, tree_ratio_pct=12.1, water_ratio_pct=0.1, built_ratio_pct=61.3,
            other_ratio_pct=26.5, pm25=59.7, pm10=92.0, aqi=154.0,
            us_epa_aqi=154.0, india_cpcb_naqi=100.0, european_aqi=88.0,
        ),
        SpectralMetrics(
            ndvi=0.297, evi=0.167, ndwi=-0.351, mndwi=-0.358, lst_c=36.1,
            no2_umol_m2=61.7, so2_umol_m2=40.0, co_mmol_m2=26.0, aerosol_index=0.2,
            urban_fraction=0.613, tree_ratio_pct=12.1, water_ratio_pct=0.1, built_ratio_pct=61.3,
            other_ratio_pct=26.5, pm25=59.7, pm10=92.0, aqi=154.0,
            us_epa_aqi=154.0, india_cpcb_naqi=100.0, european_aqi=88.0,
        ),
    ]
    aoi_m = compute_aoi_mean_metrics(cells)
    aoi_m.pm25 = 59.7
    aoi_m.pm10 = 92.0
    aoi_m.us_epa_aqi = compute_us_epa_aqi(59.7, 92.0)
    aoi_m.india_cpcb_naqi = compute_india_cpcb_naqi(59.7, 92.0)
    aoi_m.european_aqi = compute_eu_eaqi(59.7, 92.0)
    aoi_m.aqi = aoi_m.us_epa_aqi

    scores, _ = model_suite.evaluate(aoi_m)
    overall_health = compute_overall_health_score(
        scores.water_score, scores.vegetation_score, scores.pollution_score
    )
    assert scores.health_score == overall_health
    assert overall_health == round((scores.water_score + scores.vegetation_score + scores.pollution_score) / 3.0)

    # Simulate 2025 HistoricalPoint synchronized from single source of truth
    hist_2025 = HistoricalPoint(
        year=2025,
        ndvi=aoi_m.ndvi,
        evi=aoi_m.evi,
        ndwi=aoi_m.ndwi,
        mndwi=aoi_m.mndwi,
        lst_c=aoi_m.lst_c,
        no2_umol_m2=aoi_m.no2_umol_m2,
        so2_umol_m2=aoi_m.so2_umol_m2,
        co_mmol_m2=aoi_m.co_mmol_m2,
        aerosol_index=aoi_m.aerosol_index,
        urban_fraction=aoi_m.urban_fraction,
        tree_ratio_pct=aoi_m.tree_ratio_pct,
        water_ratio_pct=aoi_m.water_ratio_pct,
        built_ratio_pct=aoi_m.built_ratio_pct,
        other_ratio_pct=aoi_m.other_ratio_pct,
        water_score=scores.water_score,
        vegetation_score=scores.vegetation_score,
        pollution_score=scores.pollution_score,
        health_score=overall_health,
    )
    assert hist_2025.health_score == scores.health_score
    assert round(hist_2025.tree_ratio_pct + hist_2025.water_ratio_pct + hist_2025.built_ratio_pct + hist_2025.other_ratio_pct, 1) == 100.0


@pytest.mark.parametrize("urban_frac,ndvi,pm25", [(0.85, 0.16, 62.0), (0.50, 0.35, 30.0), (0.15, 0.68, 10.0)])
def test_scenario_projections_anchored_and_monotonic(urban_frac: float, ndvi: float, pm25: float):
    m = SpectralMetrics(
        ndvi=ndvi, evi=ndvi * 0.7, ndwi=-0.2, mndwi=-0.25, lst_c=33.0,
        no2_umol_m2=55.0, so2_umol_m2=35.0, co_mmol_m2=25.0, aerosol_index=0.2,
        urban_fraction=urban_frac, tree_ratio_pct=20.0, water_ratio_pct=2.0, built_ratio_pct=urban_frac * 100,
        pm25=pm25, pm10=pm25 * 1.5, aqi=compute_us_epa_aqi(pm25),
        us_epa_aqi=compute_us_epa_aqi(pm25), india_cpcb_naqi=compute_india_cpcb_naqi(pm25),
        european_aqi=compute_eu_eaqi(pm25),
    )
    baseline, _ = model_suite.evaluate(m)
    history = [
        HistoricalPoint(
            year=2020, ndvi=0.35, evi=0.22, ndwi=-0.2, mndwi=-0.25, lst_c=32.0, no2_umol_m2=28.0,
            so2_umol_m2=25.0, co_mmol_m2=20.0, aerosol_index=0.1, urban_fraction=urban_frac,
            water_score=55, vegetation_score=55, pollution_score=75, health_score=62, is_covid_anomaly=True,
        ),
        HistoricalPoint(
            year=2021, ndvi=0.30, evi=0.20, ndwi=-0.2, mndwi=-0.25, lst_c=32.5, no2_umol_m2=50.0,
            so2_umol_m2=30.0, co_mmol_m2=24.0, aerosol_index=0.2, urban_fraction=urban_frac,
            water_score=55, vegetation_score=52, pollution_score=60, health_score=56,
        ),
        HistoricalPoint(
            year=2022, ndvi=0.28, evi=0.19, ndwi=-0.2, mndwi=-0.25, lst_c=33.0, no2_umol_m2=53.0,
            so2_umol_m2=32.0, co_mmol_m2=24.5, aerosol_index=0.2, urban_fraction=urban_frac,
            water_score=54, vegetation_score=50, pollution_score=58, health_score=54,
        ),
        HistoricalPoint(
            year=2023, ndvi=0.26, evi=0.18, ndwi=-0.2, mndwi=-0.25, lst_c=33.4, no2_umol_m2=56.0,
            so2_umol_m2=34.0, co_mmol_m2=25.0, aerosol_index=0.2, urban_fraction=urban_frac,
            water_score=53, vegetation_score=48, pollution_score=56, health_score=52,
        ),
        HistoricalPoint(
            year=2024, ndvi=0.24, evi=0.17, ndwi=-0.2, mndwi=-0.25, lst_c=33.8, no2_umol_m2=59.0,
            so2_umol_m2=35.0, co_mmol_m2=25.5, aerosol_index=0.2, urban_fraction=urban_frac,
            water_score=52, vegetation_score=46, pollution_score=54, health_score=51,
        ),
        HistoricalPoint(
            year=2025, ndvi=0.22, evi=0.16, ndwi=-0.2, mndwi=-0.25, lst_c=34.0, no2_umol_m2=61.0,
            so2_umol_m2=36.0, co_mmol_m2=26.0, aerosol_index=0.2, urban_fraction=urban_frac,
            water_score=51, vegetation_score=44, pollution_score=52, health_score=49,
        ),
    ]
    forecasts = model_suite.forecast(m, history, baseline)
    assert len(forecasts) == 9
    high_stress = {f.horizon_years: f for f in forecasts if f.scenario == "high_stress"}
    base_drift = {f.horizon_years: f for f in forecasts if f.scenario == "baseline_drift"}
    interv = {f.horizon_years: f for f in forecasts if f.scenario == "sustainable_intervention"}

    # High-Stress & Baseline Drift decline along declining trend with widening conformal 90% CIs
    assert high_stress[2].projected_health_score <= baseline.health_score
    assert high_stress[5].projected_health_score <= high_stress[2].projected_health_score
    assert high_stress[10].projected_health_score <= high_stress[5].projected_health_score
    for h in (2, 5, 10):
        assert "Damped" in base_drift[h].model_used or "CMIP6" in base_drift[h].model_used
        assert "Additive Local Intervention" in interv[h].model_used
        assert base_drift[h].health_ci_low is not None and base_drift[h].health_ci_high is not None
        assert base_drift[h].health_ci_low <= base_drift[h].projected_health_score <= base_drift[h].health_ci_high
        assert abs(interv[h].pollution_change_pct) <= 5.0
        # Strict additive ordering at every horizon (no scenario inversion)
        assert high_stress[h].projected_health_score <= base_drift[h].projected_health_score <= interv[h].projected_health_score


def test_dynamic_conditional_classification_reasons():
    # Case 1: Low water (< 5%) -> must say "Low surface water share"
    dry_m = SpectralMetrics(
        ndvi=0.20, evi=0.14, ndwi=-0.30, mndwi=-0.32, lst_c=35.0,
        no2_umol_m2=60.0, so2_umol_m2=40.0, co_mmol_m2=25.0, aerosol_index=0.2,
        urban_fraction=0.7, tree_ratio_pct=5.0, water_ratio_pct=1.2, built_ratio_pct=70.0,
        pm25=50.0, aqi=137.0, us_epa_aqi=137.0, india_cpcb_naqi=84.0, european_aqi=80.0,
    )
    _, dry_reasons = model_suite.evaluate(dry_m)
    assert any("Low surface water share" in r for r in dry_reasons)

    # Case 2: Riverfront / lakefront (>= 15% water, even with negative regional MNDWI) -> never "Low surface water"
    river_m = SpectralMetrics(
        ndvi=0.28, evi=0.20, ndwi=-0.10, mndwi=-0.14, lst_c=31.0,
        no2_umol_m2=55.0, so2_umol_m2=35.0, co_mmol_m2=24.0, aerosol_index=0.1,
        urban_fraction=0.45, tree_ratio_pct=14.0, water_ratio_pct=22.4, built_ratio_pct=45.0,
        pm25=40.0, aqi=112.0, us_epa_aqi=112.0, india_cpcb_naqi=67.0, european_aqi=72.0,
    )
    _, river_reasons = model_suite.evaluate(river_m)
    assert any("Significant surface water presence" in r for r in river_reasons)
    assert not any("Low surface water share" in r for r in river_reasons)


def test_aqi_formulas_for_37_0_and_61_3():
    from app.services.scoring_engine import calc_chronic_pm25_compliance

    assert calc_us_epa_pm25(61.3) == 155
    assert calc_india_cpcb_pm25(61.3) == 104
    assert calc_eu_eaqi_pm25(61.3) == 66

    assert calc_us_epa_pm25(37.0) == 105
    assert calc_india_cpcb_pm25(37.0) == 62
    assert calc_eu_eaqi_pm25(37.0) == 53

    comp = calc_chronic_pm25_compliance(37.0, country="India")
    assert comp["who_2021_annual_ratio"] == pytest.approx(7.4, abs=0.05)
    assert comp["national_annual_ratio"] == pytest.approx(0.93, abs=0.02)


def test_land_ratios_auto_sum_100():
    lr = LandRatios(tree_pct=9.6, water_pct=21.2, built_up_pct=65.5)
    assert lr.other_pct == 3.7
    assert round(lr.tree_pct + lr.water_pct + lr.built_up_pct + lr.other_pct, 1) == 100.0


def test_report_single_source_of_truth_and_monotonicity():
    report = PlanetIQReportData(
        location_name="Sarthana / Tapi Riverfront Corridor, Surat, Gujarat, India",
        latitude=21.2373,
        longitude=72.9012,
        observed_year=2025,
        land_ratios=LandRatios(tree_pct=9.6, water_pct=21.2, built_up_pct=65.5),
        ndwi=-0.212,
        mndwi=-0.196,
        ndvi=0.204,
        evi=0.127,
        lst_c=33.1,
        pm25_ug_m3=59.7,
        no2_umol_m2=68.2,
        water_score=47,
        vegetation_score=31,
        pollution_score=36,
        history=[
            HistoricalYearRecord(
                year=2024, health_score=40, ndvi=0.220, mndwi=-0.211, tree_pct=10.4, water_pct=21.1, lst_c=35.0, no2_umol_m2=64.7
            ),
            HistoricalYearRecord(
                year=2025, health_score=99, ndvi=0.204, mndwi=-0.196, tree_pct=9.6, water_pct=21.2, lst_c=33.1, no2_umol_m2=68.2
            ),
        ],
    )
    # Overall score matches rounded mean of (47, 31, 36) = 38
    assert report.overall_health_score == 38

    # 2025 history row automatically reconciled to 38
    row_2025 = next(r for r in report.history if r.year == 2025)
    assert row_2025.health_score == 38

    # Projections are strictly monotonic from baseline 38
    for p in report.projections:
        if p.scenario == "no_action":
            assert p.health_score < report.overall_health_score
        else:
            assert p.health_score > report.overall_health_score

    rendered = report.render_report()
    assert "High impervious built-up share (65.5%) offsets riverfront/surface water presence (21.2%, composite MNDWI -0.20)" in rendered
    assert "Composite Score Formula:   Equal-weighted mean of Water (47), Vegetation (31), and Pollution (36) = 38.0 -> 38/100" in rendered


def test_global_multi_biome_calibration_ordering():
    # 1. Surat Urban Riverfront (21.2373, 72.9011): wide river (21.3%) must NOT yield inflated 80/100 Water Health under 65.3% built-up runoff
    surat = SpectralMetrics(
        ndvi=0.203, evi=0.126, ndwi=-0.211, mndwi=-0.195, lst_c=33.1, rural_lst_c=30.0, lst_anomaly_c=3.1,
        no2_umol_m2=68.2, so2_umol_m2=55.0, co_mmol_m2=30.0, aerosol_index=0.6,
        urban_fraction=0.653, tree_ratio_pct=9.6, water_ratio_pct=21.3, built_ratio_pct=65.3, other_ratio_pct=3.8,
        pm25=37.0, pm10=65.0, us_epa_aqi=105.0, india_cpcb_naqi=62.0, european_aqi=53.0, aqi=105.0,
        jrc_water_change_pct=0.5, inland_water_turbidity=1.25,
    )
    su_scores, _ = model_suite.evaluate(surat, lat=21.2373, annual_rain_mm=1150.0, mean_air_temp_c=27.5)
    assert su_scores.water_score < 65
    assert surat.koppen_class.startswith("Aw")

    # 2. Phoenix Arid Desert Oasis (33.4484, -112.0740): naturally sparse NDVI=0.23 with cooling buffer must score well above desert-blind threshold
    phoenix = SpectralMetrics(
        ndvi=0.23, evi=0.15, ndwi=-0.18, mndwi=-0.22, lst_c=38.5, rural_lst_c=40.2, lst_anomaly_c=-1.7,
        no2_umol_m2=52.0, so2_umol_m2=20.0, co_mmol_m2=22.0, aerosol_index=0.1,
        urban_fraction=0.45, tree_ratio_pct=11.5, water_ratio_pct=0.5, built_ratio_pct=45.0, other_ratio_pct=43.0,
        pm25=11.0, pm10=28.0, us_epa_aqi=55.0, india_cpcb_naqi=18.0, european_aqi=32.0, aqi=55.0,
        soil_wetness_index=0.28,
    )
    phx_scores, _ = model_suite.evaluate(phoenix, lat=33.4484, annual_rain_mm=205.0, mean_air_temp_c=23.8)
    assert phx_scores.vegetation_score >= 60
    assert phoenix.koppen_class.startswith("BWh")

    # 3. Reykjavik Sub-Arctic Coastal (64.1466, -21.9426): marine ocean masked + clean air + sub-arctic baseline -> GREEN
    reykjavik = SpectralMetrics(
        ndvi=0.36, evi=0.24, ndwi=-0.10, mndwi=-0.12, lst_c=13.5, rural_lst_c=12.8, lst_anomaly_c=0.7,
        no2_umol_m2=14.0, so2_umol_m2=12.0, co_mmol_m2=18.0, aerosol_index=-0.2,
        urban_fraction=0.28, tree_ratio_pct=14.0, water_ratio_pct=3.0, built_ratio_pct=28.0, other_ratio_pct=55.0,
        coastal_ocean_masked=True, ocean_fraction_pct=42.0,
        pm25=3.1, pm10=8.0, us_epa_aqi=17.0, india_cpcb_naqi=5.0, european_aqi=12.0, aqi=17.0,
        soil_wetness_index=0.74,
    )
    rk_scores, rk_reasons = model_suite.evaluate(reykjavik, lat=64.1466, annual_rain_mm=840.0, mean_air_temp_c=4.8)
    assert rk_scores.health_score >= 70
    assert any("Coastal ocean masked" in r for r in rk_reasons)

    # 4. Manaus Tropical Rainforest (-3.1190, -60.0217): intact Af rainforest -> GREEN
    manaus = SpectralMetrics(
        ndvi=0.76, evi=0.52, ndwi=-0.42, mndwi=-0.38, lst_c=28.5, rural_lst_c=28.0, lst_anomaly_c=0.5,
        no2_umol_m2=18.0, so2_umol_m2=15.0, co_mmol_m2=21.0, aerosol_index=0.0,
        urban_fraction=0.05, tree_ratio_pct=86.0, water_ratio_pct=4.0, built_ratio_pct=5.0, other_ratio_pct=5.0,
        pm25=8.5, pm10=16.0, us_epa_aqi=47.0, india_cpcb_naqi=14.0, european_aqi=27.0, aqi=47.0,
        soil_wetness_index=0.82,
    )
    mn_scores, _ = model_suite.evaluate(manaus, lat=-3.1190, annual_rain_mm=2300.0, mean_air_temp_c=27.0)
    assert mn_scores.stress_level == "green"
    assert mn_scores.health_score >= 75

    # 5. Singapore Dense Coastal Island (1.3521, 103.8198): dense urban greening + marine ocean masked outperforms Surat hotspot
    singapore = SpectralMetrics(
        ndvi=0.45, evi=0.31, ndwi=-0.16, mndwi=-0.18, lst_c=31.0, rural_lst_c=29.2, lst_anomaly_c=1.8,
        no2_umol_m2=42.0, so2_umol_m2=35.0, co_mmol_m2=23.0, aerosol_index=0.2,
        urban_fraction=0.46, tree_ratio_pct=36.0, water_ratio_pct=4.0, built_ratio_pct=46.0, other_ratio_pct=14.0,
        coastal_ocean_masked=True, ocean_fraction_pct=28.0,
        pm25=14.5, pm10=26.0, us_epa_aqi=61.0, india_cpcb_naqi=24.0, european_aqi=39.0, aqi=61.0,
        soil_wetness_index=0.72,
    )
    sg_scores, _ = model_suite.evaluate(singapore, lat=1.3521, annual_rain_mm=2160.0, mean_air_temp_c=27.5)
    assert sg_scores.health_score > su_scores.health_score

    # 6. OpenAQ IDW Bias Correction & >=75% Temporal Completeness Guard + bbox 50km Tiers
    from app.services.air_quality_service import _bbox_around_km, fuse_openaq_with_cams

    bbox_str = _bbox_around_km(21.2373, 72.9011, 50.0)
    b_parts = [float(x) for x in bbox_str.split(",")]
    assert len(b_parts) == 4 and b_parts[0] < 72.9011 < b_parts[2] and b_parts[1] < 21.2373 < b_parts[3]

    cal_pm, st_name, dist_km, cov_pct, tier = fuse_openaq_with_cams(
        61.3,
        [
            {"name": "Katargam CPCB", "distance_km": 4.2, "coverage_pct": 82.0, "pm25_mean": 37.0},
            {"name": "Incomplete Monitor", "distance_km": 1.0, "coverage_pct": 40.0, "pm25_mean": 99.0},
        ],
    )
    assert st_name == "Katargam CPCB"
    assert tier == "High"
    assert dist_km == pytest.approx(4.2, abs=0.1)
    assert cov_pct == pytest.approx(82.0, abs=0.1)
    assert cal_pm < 45.0

    # 15-50 km qualified station -> Medium tier; no stations on cams_europe -> Medium; no stations on cams_global -> Low
    _, _, _, _, tier_med_station = fuse_openaq_with_cams(
        40.0, [{"name": "Regional Station", "distance_km": 32.0, "coverage_pct": 88.0, "pm25_mean": 28.0}], cams_domain="cams_global"
    )
    assert tier_med_station == "Medium"
    _, _, _, _, tier_med_eu = fuse_openaq_with_cams(12.0, [], cams_domain="cams_europe")
    assert tier_med_eu == "Medium"
    _, _, _, _, tier_low_gl = fuse_openaq_with_cams(40.0, [], cams_domain="cams_global")
    assert tier_low_gl == "Low"


def test_era5_land_evaporation_sign_convention():
    from app.services.gee_service import compute_era5_water_balance_mm
    from app.services.ml_models import compute_component_scores

    # ERA5-Land stores outgoing evaporation with a NEGATIVE sign in meters
    p_mm, et_mm, wb_mm = compute_era5_water_balance_mm(total_precip_m=1.150, total_evap_m=-0.850)
    assert p_mm == pytest.approx(1150.0, abs=0.1)
    assert et_mm == pytest.approx(850.0, abs=0.1)
    assert wb_mm == pytest.approx(300.0, abs=0.1)

    humid = SpectralMetrics(
        ndvi=0.35, evi=0.25, ndwi=-0.1, mndwi=-0.12, lst_c=29.0, no2_umol_m2=25.0,
        so2_umol_m2=15.0, co_mmol_m2=20.0, aerosol_index=0.1, urban_fraction=0.3,
        tree_ratio_pct=25.0, water_ratio_pct=5.0, built_ratio_pct=30.0, other_ratio_pct=40.0,
        era5_water_balance_mm=800.0, soil_wetness_index=0.65,
    )
    arid_deficit = humid.model_copy(update={"era5_water_balance_mm": -950.0})
    w_humid, _, _ = compute_component_scores(humid, lat=21.23)
    w_arid, _, _ = compute_component_scores(arid_deficit, lat=21.23)
    assert w_humid > w_arid


def test_pdf_dossier_generation_with_charts_and_research(monkeypatch):
    from app.schemas import (
        AnalysisResponse,
        ComponentScores,
        GeoJSONFeature,
        GeoJSONFeatureCollection,
        HistoricalPoint,
        OsmContext,
        RecommendationItem,
        ZoneProperties,
    )
    from app.services import pdf_report_service
    from app.services.policy_research_service import PolicyArticle, PolicyResearchSummary
    from app.services.scoring_engine import PlanetIQReportData

    # Avoid slow external tile downloads during unit tests
    monkeypatch.setattr(pdf_report_service, "_fetch_satellite_mosaic", lambda *a, **kw: None)

    metrics = SpectralMetrics(
        ndvi=0.204, evi=0.127, ndwi=-0.212, mndwi=-0.196, lst_c=33.1,
        no2_umol_m2=68.2, so2_umol_m2=12.4, co_mmol_m2=31.0, aerosol_index=0.65,
        urban_fraction=0.655, tree_ratio_pct=9.6, water_ratio_pct=21.2, built_ratio_pct=65.5,
        other_ratio_pct=3.7, pm25=59.7, pm10=92.0, aqi=154.0, us_epa_aqi=154.0,
        india_cpcb_naqi=100.0, european_aqi=88.0,
    )
    scores = ComponentScores(
        health_score=38, stress_level="red", stress_label="High environmental stress",
        water_score=47, vegetation_score=31, pollution_score=36,
    )
    grid = build_zone_grid(21.2147, 72.8887, radius_km=1.0, grid_size=5)
    features = []
    for idx, row in grid.iterrows():
        coords = list(row.geometry.exterior.coords)
        features.append(
            GeoJSONFeature(
                geometry={"type": "Polygon", "coordinates": [[[x, y] for x, y in coords]]},
                properties=ZoneProperties(
                    id=int(idx), zone_name=row["zone_name"], area_sq_km=0.16,
                    health_score=38, stress_level="red", stress_label="High environmental stress",
                    water_score=47, vegetation_score=31, pollution_score=36,
                    metrics=metrics, reasons=["High built-up share"],
                ),
            )
        )

    history = [
        HistoricalPoint(
            year=yr, ndvi=0.20 + 0.01 * (2025 - yr), evi=0.13, ndwi=-0.21, mndwi=-0.20,
            lst_c=33.1, no2_umol_m2=60.0 + (yr - 2020) * 1.6, so2_umol_m2=10.0, co_mmol_m2=30.0,
            aerosol_index=0.6, urban_fraction=0.65, tree_ratio_pct=9.6, water_ratio_pct=21.2,
            built_ratio_pct=65.5, other_ratio_pct=3.7, water_score=47, vegetation_score=31,
            pollution_score=36, health_score=38,
        )
        for yr in range(2020, 2026)
    ]
    analysis = AnalysisResponse(
        location_id=1, name="Yogi Chowk, Surat",
        display_name="Yogi Chowk, Surat, Gujarat, India", country="India",
        lat=21.2147, lon=72.8887, radius_km=1.0, observed_year=2025,
        scores=scores, metrics=metrics, reasons=["Sparse canopy"],
        osm_context=OsmContext(water_features=2, green_features=3, major_roads=14, buildings_sampled=210),
        zones=GeoJSONFeatureCollection(features=features),
        history=history,
        recommendations=[
            RecommendationItem(
                category="Vegetation", priority="HIGH", title="Expand urban shade canopy",
                reason="Low tree canopy 9.6%", action="Plant native Neem & Peepal trees",
                intended_benefit="Lower LST heat by 1.5 C",
            )
        ],
        alerts=[],
    )
    report = PlanetIQReportData(
        location_name=analysis.display_name, latitude=analysis.lat, longitude=analysis.lon,
        aoi_radius_km=1.0, observed_year=2025,
        land_ratios=LandRatios(tree_pct=9.6, water_pct=21.2, built_up_pct=65.5, other_pct=3.7),
        ndwi=-0.212, mndwi=-0.196, ndvi=0.204, evi=0.127, lst_c=33.1, pm25_ug_m3=59.7,
        no2_umol_m2=68.2, water_score=47, vegetation_score=31, pollution_score=36,
        history=[
            HistoricalYearRecord(
                year=h.year, health_score=h.health_score, ndvi=h.ndvi, mndwi=h.mndwi,
                tree_pct=h.tree_ratio_pct, water_pct=h.water_ratio_pct, lst_c=h.lst_c, no2_umol_m2=h.no2_umol_m2,
            )
            for h in history
        ],
    )
    forecasts = model_suite.forecast(metrics, history, scores)
    policy = PolicyResearchSummary(
        location_name="Yogi Chowk, Surat", region_query="Surat India", total_sources_analyzed=2,
        schemes_found=1, blogs_found=0, research_papers_found=1, risk_signals_found=0,
        policy_momentum_score=42.5, domain_coverage={"Air": 1, "Vegetation": 1},
        synthesis=["NCAP clean air monitoring active alongside urban forestry research."],
        articles=[
            PolicyArticle(
                title="National Clean Air Programme (NCAP) Surat Action Plan", source="MoEFCC India",
                url="https://example.org/ncap", published_date="2025", category="government_scheme",
                domain_tag="Air", signal_type="upcoming_scheme", summary_note="Clean air particulate mitigation",
            ),
            PolicyArticle(
                title="Urban Heat Island Mitigation via Native Canopy in Western India", source="OpenAlex (84 citations)",
                url="https://doi.org/10.1000/test", published_date="2024", category="scientific_research",
                domain_tag="Vegetation", signal_type="research_insight", summary_note="Peer-reviewed cooling evidence",
            ),
        ],
    )
    pdf_bytes = pdf_report_service.build_environmental_pdf(
        analysis=analysis, report=report, forecasts=forecasts, policy_research=policy
    )
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 50_000
    assert pdf_bytes.count(b"/Type /Page") >= 4


def test_powerful_forecast_bundle_ci_headroom_and_efforts():
    from app.schemas import ComponentScores, HistoricalPoint

    dense_city = SpectralMetrics(
        ndvi=0.18, evi=0.11, ndwi=-0.22, mndwi=-0.24, lst_c=38.5,
        no2_umol_m2=82.0, so2_umol_m2=65.0, co_mmol_m2=32.0, aerosol_index=0.7,
        urban_fraction=0.85, tree_ratio_pct=8.0, water_ratio_pct=2.0, built_ratio_pct=85.0, other_ratio_pct=5.0,
        pm25=52.0, pm10=88.0, us_epa_aqi=142.0, india_cpcb_naqi=87.0, european_aqi=61.0, aqi=142.0,
    )
    baseline = ComponentScores(
        health_score=44, stress_level="yellow", stress_label="Moderate environmental stress",
        water_score=41, vegetation_score=45, pollution_score=46,
    )
    history = [
        HistoricalPoint(
            year=yr, ndvi=0.22 - (yr - 2020) * 0.007, evi=0.14, ndwi=-0.20, mndwi=-0.22,
            lst_c=36.5 + (yr - 2020) * 0.35, no2_umol_m2=70.0 + (yr - 2020) * 2.1,
            so2_umol_m2=55.0, co_mmol_m2=28.0, aerosol_index=0.5, urban_fraction=0.80,
            tree_ratio_pct=10.5 - (yr - 2020) * 0.4, water_ratio_pct=2.2, built_ratio_pct=82.0, other_ratio_pct=5.3,
            water_score=44 - (yr - 2020), vegetation_score=50 - (yr - 2020), pollution_score=52 - (yr - 2020),
            health_score=49 - (yr - 2020), is_covid_anomaly=(yr == 2020),
        )
        for yr in range(2020, 2027)
    ]

    forecasts, traj, diags, backtest, cmip6_deltas, headroom = model_suite.forecast_bundle(
        dense_city,
        history,
        baseline,
        policy_momentum_score=90.0,
        domain_coverage={"Vegetation": 4, "Water": 3, "Air": 4, "Climate": 2},
        tree_effort=1.5,
        water_effort=1.5,
        air_effort=1.5,
    )
    assert len(forecasts) == 9
    assert len(diags) == 5
    # Observed 2021..2026 (6 non-COVID years) + 3 future horizons (2028, 2031, 2036)
    assert len(traj) == 9
    assert traj[0].year == 2021  # 2020 COVID anomaly excluded
    assert traj[-1].year == 2036
    assert backtest.history_span_years >= 6
    assert backtest.reliability_badge in ("High", "Medium", "Low")
    assert cmip6_deltas == []

    for f in forecasts:
        assert f.health_ci_low is not None and f.health_ci_high is not None
        assert f.health_ci80_low is not None and f.health_ci80_high is not None
        assert f.health_ci_low <= f.health_ci80_low <= f.projected_health_score <= f.health_ci80_high <= f.health_ci_high
        if f.scenario == "sustainable_intervention":
            # Must respect physical plantable headroom and airshed PM2.5 decoupling cap
            assert f.vegetation_change_pct <= min(16.0, headroom) + 1e-6
            assert f.pollution_change_pct >= -4.2 - 1e-6
    for h in (2, 5, 10):
        by_scen = {f.scenario: f for f in forecasts if f.horizon_years == h}
        assert by_scen["high_stress"].projected_health_score <= by_scen["baseline_drift"].projected_health_score
        assert by_scen["baseline_drift"].projected_health_score <= by_scen["sustainable_intervention"].projected_health_score


def test_modis_and_cmip6_unit_conversions():
    from app.services.gee_service import (
        CMIP6_ENSEMBLE_MODELS,
        convert_cmip6_pr_mm_yr,
        scale_modis_lst_c,
        scale_modis_ndvi,
    )

    assert len(CMIP6_ENSEMBLE_MODELS) >= 5
    assert scale_modis_ndvi(4500.0) == pytest.approx(0.45, abs=1e-6)
    assert scale_modis_lst_c(15000.0) == pytest.approx(26.85, abs=1e-4)
    assert convert_cmip6_pr_mm_yr(2.5e-5) == pytest.approx(round(2.5e-5 * 86400.0 * 365.25, 1), abs=1e-3)


def _sample_20y_backbone(ndvi_slope: float = -0.002, lst_slope: float = 0.04, start_year: int = 2006) -> list[dict]:
    return [
        {
            "year": yr,
            "modis_ndvi": round(0.32 + (yr - start_year) * ndvi_slope + (0.01 if yr % 2 == 0 else -0.01), 4),
            "modis_lst_c": round(24.0 + (yr - start_year) * lst_slope + (0.4 if yr % 3 == 0 else -0.2), 2),
            "era5_precip_mm": 850.0 + (yr % 4) * 35.0,
            "era5_evap_mm": 540.0 + (yr - start_year) * 1.5,
            "era5_water_balance_mm": 310.0 + (yr % 4) * 20.0,
        }
        for yr in range(start_year, start_year + 21)
    ]


def _sample_cmip6_forcing() -> list[dict]:
    return [
        {"horizon_years": 2, "scenario": "ssp245", "model_count": 6, "tas_delta_c": 0.45, "tasmax_delta_c": 0.52, "pr_delta_pct": -1.5, "tas_spread_c": 0.25, "pr_spread_pct": 3.0},
        {"horizon_years": 2, "scenario": "ssp585", "model_count": 6, "tas_delta_c": 0.72, "tasmax_delta_c": 0.88, "pr_delta_pct": -3.2, "tas_spread_c": 0.35, "pr_spread_pct": 4.5},
        {"horizon_years": 5, "scenario": "ssp245", "model_count": 6, "tas_delta_c": 0.78, "tasmax_delta_c": 0.90, "pr_delta_pct": -2.8, "tas_spread_c": 0.42, "pr_spread_pct": 5.0},
        {"horizon_years": 5, "scenario": "ssp585", "model_count": 6, "tas_delta_c": 1.25, "tasmax_delta_c": 1.50, "pr_delta_pct": -6.1, "tas_spread_c": 0.58, "pr_spread_pct": 7.0},
        {"horizon_years": 10, "scenario": "ssp245", "model_count": 6, "tas_delta_c": 1.15, "tasmax_delta_c": 1.35, "pr_delta_pct": -4.5, "tas_spread_c": 0.65, "pr_spread_pct": 8.0},
        {"horizon_years": 10, "scenario": "ssp585", "model_count": 6, "tas_delta_c": 1.95, "tasmax_delta_c": 2.30, "pr_delta_pct": -9.8, "tas_spread_c": 0.92, "pr_spread_pct": 11.0},
    ]


def test_improving_city_monotonic_no_inversion_london_bridge():
    from app.schemas import ComponentScores, HistoricalPoint

    london = SpectralMetrics(
        ndvi=0.34, evi=0.22, ndwi=-0.04, mndwi=-0.06, lst_c=23.2,
        no2_umol_m2=48.0, so2_umol_m2=18.0, co_mmol_m2=21.0, aerosol_index=0.1,
        urban_fraction=0.58, tree_ratio_pct=24.0, water_ratio_pct=12.0, built_ratio_pct=58.0, other_ratio_pct=6.0,
        pm25=11.4, pm10=18.2, us_epa_aqi=55.0, india_cpcb_naqi=19.0, european_aqi=24.0, aqi=55.0,
    )
    baseline = ComponentScores(
        health_score=68, stress_level="yellow", stress_label="Moderate environmental stress",
        water_score=74, vegetation_score=64, pollution_score=66,
    )
    # Improving recent history (2021..2026) + improving 20y MODIS backbone
    history = [
        HistoricalPoint(
            year=yr, ndvi=0.28 + (yr - 2020) * 0.01, evi=0.19, ndwi=-0.05, mndwi=-0.07,
            lst_c=24.2 - (yr - 2020) * 0.12, no2_umol_m2=58.0 - (yr - 2020) * 1.6,
            so2_umol_m2=20.0, co_mmol_m2=22.0, aerosol_index=0.12, urban_fraction=0.58,
            tree_ratio_pct=20.5 + (yr - 2020) * 0.55, water_ratio_pct=12.0, built_ratio_pct=58.0, other_ratio_pct=9.5,
            water_score=72, vegetation_score=58 + (yr - 2020), pollution_score=60 + (yr - 2020),
            health_score=63 + (yr - 2020), is_covid_anomaly=(yr == 2020),
        )
        for yr in range(2020, 2027)
    ]
    forecasts, _, _, backtest, cmip6_deltas, _ = model_suite.forecast_bundle(
        london,
        history,
        baseline,
        climate_backbone_20y=_sample_20y_backbone(ndvi_slope=0.0025, lst_slope=-0.01),
        cmip6_forcing=_sample_cmip6_forcing(),
        policy_momentum_score=60.0,
        domain_coverage={"Vegetation": 3, "Water": 2, "Air": 3, "Climate": 2},
    )
    assert len(cmip6_deltas) == 6
    assert backtest.history_span_years == 21
    assert backtest.cmip6_model_count == 6
    for h in (2, 5, 10):
        by_scen = {f.scenario: f for f in forecasts if f.horizon_years == h}
        assert by_scen["high_stress"].projected_health_score <= by_scen["baseline_drift"].projected_health_score
        assert by_scen["baseline_drift"].projected_health_score <= by_scen["sustainable_intervention"].projected_health_score


def test_damped_extrapolation_resists_single_anomaly_spike():
    from app.schemas import ComponentScores, HistoricalPoint
    from app.services.ml_models import damped_horizon_factor

    factor_10 = damped_horizon_factor(10, phi=0.86)
    assert 4.5 <= factor_10 <= 5.5  # strictly sub-linear vs raw 10.0

    normal_city = SpectralMetrics(
        ndvi=0.29, evi=0.17, ndwi=-0.18, mndwi=-0.20, lst_c=31.0,
        no2_umol_m2=52.0, so2_umol_m2=28.0, co_mmol_m2=24.0, aerosol_index=0.3,
        urban_fraction=0.60, tree_ratio_pct=15.0, water_ratio_pct=5.0, built_ratio_pct=60.0, other_ratio_pct=20.0,
        pm25=24.0, pm10=42.0, us_epa_aqi=76.0, india_cpcb_naqi=40.0, european_aqi=48.0, aqi=76.0,
    )
    baseline = ComponentScores(
        health_score=58, stress_level="yellow", stress_label="Moderate environmental stress",
        water_score=55, vegetation_score=57, pollution_score=62,
    )
    history = [
        HistoricalPoint(
            year=yr, ndvi=0.29 - (0.14 if yr == 2022 else 0.0), evi=0.17, ndwi=-0.18, mndwi=-0.20,
            lst_c=31.0 + (11.5 if yr == 2022 else 0.0), no2_umol_m2=52.0,
            so2_umol_m2=28.0, co_mmol_m2=24.0, aerosol_index=0.3, urban_fraction=0.60,
            tree_ratio_pct=15.0, water_ratio_pct=5.0, built_ratio_pct=60.0, other_ratio_pct=20.0,
            water_score=55, vegetation_score=57 - (18 if yr == 2022 else 0), pollution_score=62,
            health_score=58 - (8 if yr == 2022 else 0), is_covid_anomaly=(yr == 2020),
        )
        for yr in range(2020, 2027)
    ]
    backbone = _sample_20y_backbone(ndvi_slope=-0.0005, lst_slope=0.02)
    backbone[16]["modis_lst_c"] += 9.5  # Inject extreme 2022 single-year heatwave anomaly
    forecasts, _, _, _, _, _ = model_suite.forecast_bundle(
        normal_city, history, baseline,
        climate_backbone_20y=backbone, cmip6_forcing=_sample_cmip6_forcing(),
    )
    b10 = next(f for f in forecasts if f.horizon_years == 10 and f.scenario == "baseline_drift")
    # Runaway linear spike would add >5 C; damped 20y Theil-Sen stays bounded
    assert abs(b10.lst_change_c) <= 4.5


def test_rolling_hindcast_backtest_no_leakage_and_widening_ci():
    from app.schemas import ComponentScores, HistoricalPoint
    from app.services.ml_models import run_rolling_hindcast_backtest

    years = list(range(2006, 2027))
    health_series = [62.0 - 0.35 * i + (1.4 if i % 2 == 0 else -1.1) for i in range(len(years))]
    backtest, r2, r5 = run_rolling_hindcast_backtest(years, health_series, phi=0.86, cmip6_model_count=6)
    assert backtest.mae_health_pts > 0.0
    assert backtest.rmse_health_pts >= backtest.mae_health_pts
    assert backtest.folds_evaluated >= 10
    assert "80%" in backtest.empirical_coverage_80
    assert "90%" in backtest.empirical_coverage_90
    assert r2 > 0.0 and r5 > 0.0

    # End-to-end monotonically widening 90% CI across 2y -> 5y -> 10y
    m = SpectralMetrics(
        ndvi=0.22, evi=0.14, ndwi=-0.19, mndwi=-0.21, lst_c=33.0,
        no2_umol_m2=60.0, so2_umol_m2=35.0, co_mmol_m2=26.0, aerosol_index=0.4,
        urban_fraction=0.65, tree_ratio_pct=12.0, water_ratio_pct=4.0, built_ratio_pct=65.0, other_ratio_pct=19.0,
        pm25=36.0, pm10=64.0, us_epa_aqi=102.0, india_cpcb_naqi=60.0, european_aqi=52.0, aqi=102.0,
    )
    b = ComponentScores(health_score=48, stress_level="yellow", stress_label="Moderate environmental stress", water_score=44, vegetation_score=49, pollution_score=51)
    hist = [
        HistoricalPoint(
            year=yr, ndvi=0.25 - (yr - 2020) * 0.005, evi=0.14, ndwi=-0.19, mndwi=-0.21,
            lst_c=32.0 + (yr - 2020) * 0.2, no2_umol_m2=58.0, so2_umol_m2=35.0, co_mmol_m2=26.0,
            aerosol_index=0.4, urban_fraction=0.65, tree_ratio_pct=12.0, water_ratio_pct=4.0,
            built_ratio_pct=65.0, other_ratio_pct=19.0, water_score=44, vegetation_score=49,
            pollution_score=51, health_score=48, is_covid_anomaly=(yr == 2020),
        )
        for yr in range(2020, 2027)
    ]
    forecasts, _, _, _, _, _ = model_suite.forecast_bundle(
        m, hist, b, climate_backbone_20y=_sample_20y_backbone(), cmip6_forcing=_sample_cmip6_forcing(),
    )
    widths = {}
    for h in (2, 5, 10):
        row = next(f for f in forecasts if f.horizon_years == h and f.scenario == "baseline_drift")
        widths[h] = (row.health_ci_high or 0) - (row.health_ci_low or 0)
    assert widths[10] >= widths[5] >= widths[2] > 0


@pytest.mark.parametrize(
    ("city", "lat", "lon", "ndvi", "tree_pct", "water_pct", "built_pct", "pm25"),
    [
        ("Surat", 21.2373, 72.9011, 0.203, 9.6, 21.3, 65.3, 37.0),
        ("London Bridge", 51.5079, -0.0877, 0.310, 21.5, 13.0, 59.0, 11.4),
        ("Phoenix", 33.4484, -112.0740, 0.135, 4.2, 0.4, 71.0, 14.5),
        ("Reykjavik", 64.1466, -21.9426, 0.280, 14.0, 9.0, 42.0, 5.2),
        ("Manaus", -3.1190, -60.0217, 0.580, 54.0, 18.0, 21.0, 9.8),
    ],
)
def test_cross_biome_five_cities_3track_valid(city, lat, lon, ndvi, tree_pct, water_pct, built_pct, pm25):
    from app.schemas import ComponentScores, HistoricalPoint

    other_pct = round(max(0.0, 100.0 - tree_pct - water_pct - built_pct), 1)
    metrics = SpectralMetrics(
        ndvi=ndvi, evi=round(ndvi * 0.65, 3), ndwi=-0.12, mndwi=-0.14, lst_c=28.0 if abs(lat) < 40 else 14.0,
        no2_umol_m2=45.0, so2_umol_m2=22.0, co_mmol_m2=23.0, aerosol_index=0.25,
        urban_fraction=built_pct / 100.0, tree_ratio_pct=tree_pct, water_ratio_pct=water_pct,
        built_ratio_pct=built_pct, other_ratio_pct=other_pct,
        pm25=pm25, pm10=pm25 * 1.8, us_epa_aqi=float(calc_us_epa_pm25(pm25)),
        india_cpcb_naqi=float(calc_india_cpcb_pm25(pm25)), european_aqi=float(calc_eu_eaqi_pm25(pm25)),
        aqi=float(calc_us_epa_pm25(pm25)),
    )
    veg_sc = max(25, min(88, int(round(ndvi * 130))))
    wat_sc = max(30, min(85, int(round(45 + water_pct))))
    pol_sc = max(30, min(90, int(round(92 - pm25))))
    overall = round((veg_sc + wat_sc + pol_sc) / 3.0)
    stress = "green" if overall >= 70 else ("yellow" if overall >= 40 else "red")
    scores = ComponentScores(
        health_score=overall, stress_level=stress, stress_label=f"{city} test",
        water_score=wat_sc, vegetation_score=veg_sc, pollution_score=pol_sc,
    )
    hist = [
        HistoricalPoint(
            year=yr, ndvi=ndvi, evi=metrics.evi, ndwi=-0.12, mndwi=-0.14,
            lst_c=metrics.lst_c, no2_umol_m2=45.0, so2_umol_m2=22.0, co_mmol_m2=23.0,
            aerosol_index=0.25, urban_fraction=metrics.urban_fraction, tree_ratio_pct=tree_pct,
            water_ratio_pct=water_pct, built_ratio_pct=built_pct, other_ratio_pct=other_pct,
            water_score=wat_sc, vegetation_score=veg_sc, pollution_score=pol_sc,
            health_score=overall, is_covid_anomaly=(yr == 2020),
        )
        for yr in range(2020, 2027)
    ]
    forecasts, _, diags, backtest, cmip6_deltas, _ = model_suite.forecast_bundle(
        metrics, hist, scores, climate_backbone_20y=_sample_20y_backbone(), cmip6_forcing=_sample_cmip6_forcing(),
    )
    assert len(forecasts) == 9
    assert len(diags) == 5
    assert len(cmip6_deltas) == 6
    assert backtest.history_span_years == 21
    for h in (2, 5, 10):
        by_scen = {f.scenario: f for f in forecasts if f.horizon_years == h}
        assert by_scen["high_stress"].projected_health_score <= by_scen["baseline_drift"].projected_health_score
        assert by_scen["baseline_drift"].projected_health_score <= by_scen["sustainable_intervention"].projected_health_score
