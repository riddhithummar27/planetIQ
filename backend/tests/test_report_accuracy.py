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
    # Exact PM2.5 = 59.7 ug/m3 verification
    assert compute_us_epa_aqi(pm2_5=59.7) == 154.0
    assert compute_india_cpcb_naqi(pm2_5=59.7) == 100.0
    eu_val = compute_eu_eaqi(pm2_5=59.7)
    assert 85.0 <= eu_val <= 88.0
    assert eu_val == 88.0

    # Additional boundary verifications
    assert compute_us_epa_aqi(pm2_5=9.0) == 50.0
    assert compute_us_epa_aqi(pm2_5=55.5) == 151.0
    assert compute_india_cpcb_naqi(pm2_5=30.0) == 50.0
    assert compute_india_cpcb_naqi(pm2_5=62.4) == pytest.approx(109.0, abs=3.0)
    assert compute_eu_eaqi(pm2_5=10.0) == 20.0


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
    forecasts = model_suite.forecast(m, [], baseline)
    assert len(forecasts) == 6
    assert all(f.model_used == "Annualized Trend & Intervention Sensitivity Model" for f in forecasts)

    no_action = {f.horizon_years: f for f in forecasts if f.scenario == "no_action"}
    interv = {f.horizon_years: f for f in forecasts if f.scenario == "sustainable_intervention"}

    # Strict monotonic decline under no_action (when above floor 5)
    assert no_action[2].projected_health_score < baseline.health_score
    assert no_action[5].projected_health_score <= no_action[2].projected_health_score
    assert no_action[10].projected_health_score <= no_action[5].projected_health_score
    for h in (2, 5, 10):
        assert no_action[h].vegetation_change_pct < 0
        assert no_action[h].water_change_pct < 0
        assert no_action[h].pollution_change_pct > 0

    # Strict monotonic non-decreasing improvement under sustainable_intervention
    assert interv[2].projected_health_score >= baseline.health_score
    assert interv[5].projected_health_score >= interv[2].projected_health_score
    assert interv[10].projected_health_score >= interv[5].projected_health_score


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


def test_aqi_formulas_for_59_7():
    assert calc_us_epa_pm25(59.7) == 154
    assert calc_india_cpcb_pm25(59.7) == 100
    assert calc_eu_eaqi_pm25(59.7) == 88


def test_land_ratios_auto_sum_100():
    lr = LandRatios(tree_pct=9.6, water_pct=21.2, built_up_pct=65.5)
    assert lr.other_pct == 3.7
    assert round(lr.tree_pct + lr.water_pct + lr.built_up_pct + lr.other_pct, 1) == 100.0


def test_report_single_source_of_truth_and_monotonicity():
    report = PlanetIQReportData(
        location_name="Sarthana / Tapi Riverfront Corridor, Surat, Gujarat, India",
        latitude=21.2373,
        longitude=72.9012,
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
    # Vancouver Stanley Park real-world satellite profile must classify GREEN (>= 70)
    stanley_park = SpectralMetrics(
        ndvi=0.5672, evi=0.38, ndwi=-0.269, mndwi=-0.269, lst_c=16.29,
        no2_umol_m2=35.0, so2_umol_m2=25.0, co_mmol_m2=20.0, aerosol_index=0.0,
        urban_fraction=0.042, tree_ratio_pct=71.1, water_ratio_pct=24.5, built_ratio_pct=4.2,
        other_ratio_pct=0.2, pm25=11.2, pm10=18.0, aqi=55.0, us_epa_aqi=55.0, india_cpcb_naqi=25.0, european_aqi=22.0,
    )
    sp_scores, _ = model_suite.evaluate(stanley_park)
    assert sp_scores.stress_level == "green"
    assert sp_scores.health_score >= 70
    assert sp_scores.water_score >= 70

    # Delhi Anand Vihar real-world pollution hotspot must classify RED (< 40)
    delhi = SpectralMetrics(
        ndvi=0.2355, evi=0.14, ndwi=-0.25, mndwi=-0.2739, lst_c=32.61,
        no2_umol_m2=130.0, so2_umol_m2=95.0, co_mmol_m2=40.0, aerosol_index=1.2,
        urban_fraction=0.966, tree_ratio_pct=3.4, water_ratio_pct=0.0, built_ratio_pct=96.6,
        other_ratio_pct=0.0, pm25=120.5, pm10=180.0, aqi=197.0, us_epa_aqi=197.0, india_cpcb_naqi=301.0, european_aqi=125.0,
    )
    dl_scores, _ = model_suite.evaluate(delhi)
    assert dl_scores.stress_level == "red"
    assert dl_scores.health_score < 40
    assert sp_scores.health_score > dl_scores.health_score + 40

    # Intact closed-canopy rainforest (e.g. Amazon Ducke Reserve: Tree=100%, NDWI=-0.55) must classify GREEN (>= 75)
    rainforest = SpectralMetrics(
        ndvi=0.84, evi=0.58, ndwi=-0.58, mndwi=-0.52, lst_c=27.0,
        no2_umol_m2=18.0, so2_umol_m2=20.0, co_mmol_m2=22.0, aerosol_index=-0.1,
        urban_fraction=0.02, tree_ratio_pct=100.0, water_ratio_pct=0.0, built_ratio_pct=0.0,
        other_ratio_pct=0.0, pm25=25.0, pm10=32.0, aqi=80.0, us_epa_aqi=80.0, india_cpcb_naqi=42.0, european_aqi=60.0,
    )
    rf_scores, _ = model_suite.evaluate(rainforest)
    assert rf_scores.stress_level == "green"
    assert rf_scores.health_score >= 75
    assert rf_scores.water_score >= 70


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
