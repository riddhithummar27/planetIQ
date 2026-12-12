"""Pydantic schemas for PlanetIQ API requests and responses."""
from typing import Any, Literal
from pydantic import BaseModel, Field
from app.services.policy_research_service import PolicyResearchSummary

StressLevel = Literal["green", "yellow", "red"]


class ServiceStatus(BaseModel):
    """Health status of a backend dependency."""

    ready: bool
    detail: str


class HealthResponse(BaseModel):
    """Overall system health including PostgreSQL+PostGIS and Google Earth Engine."""

    status: str
    database: ServiceStatus
    earth_engine: ServiceStatus
    ml_models: ServiceStatus


class SearchResult(BaseModel):
    """Global OpenStreetMap Nominatim location result."""

    name: str
    display_name: str
    lat: float
    lon: float
    country: str = ""
    category: str = ""
    boundingbox: list[float] = Field(default_factory=list)


class AnalyzeRequest(BaseModel):
    """Request payload to analyze any location on Earth."""

    name: str = Field(..., min_length=1, max_length=200)
    display_name: str | None = None
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    radius_km: float = Field(default=1.0, ge=0.5, le=25.0)
    year: int = Field(default=2026, ge=2015, le=2026)
    force_refresh: bool = False


class SpectralMetrics(BaseModel):
    """Satellite spectral, 10m Dynamic World land-cover ratios, and atmospheric measurements."""

    ndvi: float
    evi: float
    ndwi: float
    mndwi: float
    lst_c: float
    no2_umol_m2: float
    so2_umol_m2: float
    co_mmol_m2: float
    aerosol_index: float
    urban_fraction: float
    tree_ratio_pct: float = 0.0
    water_ratio_pct: float = 0.0
    built_ratio_pct: float = 0.0
    other_ratio_pct: float = 0.0
    air_pollution_ratio_pct: float = 0.0
    pm25: float = 0.0
    pm10: float = 0.0
    aqi: float = 0.0
    us_epa_aqi: float = 0.0
    india_cpcb_naqi: float = 0.0
    european_aqi: float = 0.0
    eu_eaqi_category: str = ""
    aqi_category: str = ""
    aqi_basis: str = "24h-equivalent from full-year mean"
    aqi_source: str = "Open-Meteo Copernicus CAMS (CC BY 4.0)"
    soil_wetness_index: float | None = None
    era5_precip_mm: float | None = None
    era5_evap_mm: float | None = None
    era5_water_balance_mm: float | None = None
    meta_canopy_pct: float | None = None
    # Harmonized EO & hydrological context
    rural_lst_c: float | None = None
    lst_anomaly_c: float = 0.0
    jrc_water_occurrence_pct: float = 0.0
    jrc_water_change_pct: float = 0.0
    inland_water_ndci: float | None = None
    inland_water_turbidity: float | None = None
    coastal_ocean_masked: bool = False
    ocean_fraction_pct: float = 0.0
    who_2021_annual_ratio: float = 0.0
    national_annual_limit_ug_m3: float = 10.0
    national_annual_ratio: float = 0.0
    koppen_class: str = ""
    koppen_group: str = ""
    ecoregion_name: str = ""
    biome_num: int = 0


class ComponentScores(BaseModel):
    """Normalized 0-100 environmental sub-scores and composite health score."""

    health_score: int
    stress_level: StressLevel
    stress_label: str
    water_score: int
    vegetation_score: int
    pollution_score: int


class ZoneProperties(BaseModel):
    """Attributes attached to each GeoJSON environmental zone polygon."""

    id: int | None = None
    zone_name: str
    area_sq_km: float
    health_score: int
    stress_level: StressLevel
    stress_label: str
    water_score: int
    vegetation_score: int
    pollution_score: int
    metrics: SpectralMetrics
    reasons: list[str]


class GeoJSONFeature(BaseModel):
    """GeoJSON Polygon feature for MapLibre GL JS rendering."""

    type: Literal["Feature"] = "Feature"
    geometry: dict[str, Any]
    properties: ZoneProperties


class GeoJSONFeatureCollection(BaseModel):
    """GeoJSON FeatureCollection of environmental stress zones."""

    type: Literal["FeatureCollection"] = "FeatureCollection"
    features: list[GeoJSONFeature]


class OsmContext(BaseModel):
    """OpenStreetMap nearby roads, water bodies, and green spaces."""

    water_features: int
    green_features: int
    major_roads: int
    buildings_sampled: int


class HistoricalPoint(BaseModel):
    """Single annual observation from Sentinel-2 / Landsat / Sentinel-5P."""

    year: int
    ndvi: float
    evi: float
    ndwi: float
    mndwi: float
    lst_c: float
    no2_umol_m2: float
    so2_umol_m2: float
    co_mmol_m2: float
    aerosol_index: float
    urban_fraction: float
    tree_ratio_pct: float = 0.0
    water_ratio_pct: float = 0.0
    built_ratio_pct: float = 0.0
    other_ratio_pct: float = 0.0
    air_temp_c: float = 0.0
    rainfall_mm: float = 0.0
    water_score: int
    vegetation_score: int
    pollution_score: int
    health_score: int
    is_covid_anomaly: bool = False
    methodology_track: str = "consistent_satellite_2020_2026"


class RecommendationItem(BaseModel):
    """Actionable AI environmental recommendation."""

    category: Literal["Water", "Vegetation", "Air"]
    priority: Literal["HIGH", "MEDIUM", "LOW"]
    title: str
    reason: str
    action: str
    intended_benefit: str


class AlertItem(BaseModel):
    """Detected environmental change alert."""

    category: Literal["Water", "Vegetation", "Air"]
    severity: Literal["High", "Moderate", "Informational"]
    title: str
    place: str
    observed_date: str
    description: str
    delta_pct: float


class AnalysisResponse(BaseModel):
    """Complete environmental intelligence response for a selected location."""

    location_id: int
    name: str
    display_name: str
    country: str
    lat: float
    lon: float
    radius_km: float = 1.0
    observed_year: int
    scores: ComponentScores
    metrics: SpectralMetrics
    reasons: list[str]
    osm_context: OsmContext
    zones: GeoJSONFeatureCollection
    history: list[HistoricalPoint]
    recommendations: list[RecommendationItem]
    alerts: list[AlertItem]
    satellite_tile_url: str = ""
    landcover_source: str = "Google Dynamic World V1 + ESA WorldCover v200 (10m fused)"
    data_source: str = (
        "Google Earth Engine (Sentinel-2 Cloud Score+, Dynamic World V1 + ESA WorldCover, Landsat C2, "
        "Sentinel-5P OFFL, JRC GSW v1.4, RESOLVE 2017) + Open-Meteo CAMS/ERA5 (CC BY 4.0) + NASA POWER"
    )
    provenance: dict[str, Any] = Field(default_factory=dict)


ScenarioName = Literal["baseline_drift", "high_stress", "sustainable_intervention", "no_action"]


class ForecastMetricDelta(BaseModel):
    """Projected indicator delta for a future horizon and scenario."""

    horizon_years: int
    scenario: ScenarioName
    projected_health_score: int
    projected_water_score: int
    projected_vegetation_score: int
    projected_pollution_score: int
    projected_stress_level: StressLevel = "yellow"
    projected_ndvi: float | None = None
    projected_lst_c: float | None = None
    projected_tree_pct: float | None = None
    vegetation_change_pct: float
    water_change_pct: float
    pollution_change_pct: float
    lst_change_c: float
    cmip6_tas_delta_c: float | None = None
    cmip6_pr_delta_pct: float | None = None
    health_ci_low: int | None = None
    health_ci_high: int | None = None
    health_ci80_low: int | None = None
    health_ci80_high: int | None = None
    theil_sen_slope_yr: float | None = None
    mann_kendall_p: float | None = None
    trend_significance: str = "Moderate"
    model_used: str = "Damped 20y Theil-Sen + NASA/GDDP-CMIP6 + Conformal CI"


class ClimateYearPoint(BaseModel):
    """Single annual observation from 20-year MODIS + ERA5-Land backbone."""

    year: int
    modis_ndvi: float | None = None
    modis_evi: float | None = None
    modis_lst_c: float | None = None
    era5_precip_mm: float | None = None
    era5_evap_mm: float | None = None
    era5_water_balance_mm: float | None = None
    era5_temp_c: float | None = None


class CMIP6HorizonDelta(BaseModel):
    """Multi-model NASA/GDDP-CMIP6 delta anomaly relative to 1995-2014 historical baseline."""

    horizon_years: int
    scenario: Literal["ssp245", "ssp585"]
    model_count: int
    tas_delta_c: float
    tasmax_delta_c: float
    pr_delta_pct: float
    tas_spread_c: float = 0.0
    pr_spread_pct: float = 0.0


class BacktestSummary(BaseModel):
    """Leakage-free rolling-origin hindcast validation metrics over the 20-year local series."""

    history_span_years: int
    folds_evaluated: int
    mae_health_pts: float
    rmse_health_pts: float
    persistence_mae_pts: float
    skill_vs_persistence: float
    mae_ndvi: float | None = None
    mae_lst_c: float | None = None
    empirical_coverage_80: str = "80% conformal"
    empirical_coverage_90: str = "90% conformal"
    cmip6_model_count: int = 0
    reliability_badge: Literal["High", "Medium", "Low"] = "Medium"
    reliability_reason: str = ""


class TrendDiagnostic(BaseModel):
    """Per-pillar non-parametric historical trajectory summary."""

    pillar: str
    slope_per_year: float
    mann_kendall_p: float
    significance: str
    direction: Literal["improving", "stable", "declining"]
    consistent_years_used: int


class ForecastTrajectoryPoint(BaseModel):
    """Unified historical-to-2036 point for 3-track scenario plotting."""

    year: int
    label: str
    kind: Literal["observed", "projected"]
    baseline_health: int
    baseline_low: int
    baseline_high: int
    high_stress_health: int
    high_stress_low: int
    high_stress_high: int
    intervention_health: int
    intervention_low: int
    intervention_high: int
    # Backward-compatible aliases
    no_action_health: int = 0
    no_action_low: int = 0
    no_action_high: int = 0


class PredictionsResponse(BaseModel):
    """2, 5, and 10-year CMIP6-coupled scenario forecasts + rolling hindcast diagnostics + live policy research."""

    location_name: str
    baseline_year: int
    baseline_scores: ComponentScores
    forecasts: list[ForecastMetricDelta]
    trajectory_series: list[ForecastTrajectoryPoint] = Field(default_factory=list)
    trend_diagnostics: list[TrendDiagnostic] = Field(default_factory=list)
    backtest: BacktestSummary | None = None
    cmip6_forcing: list[CMIP6HorizonDelta] = Field(default_factory=list)
    plantable_headroom_pct: float = 0.0
    policy_research: PolicyResearchSummary | None = None


class RankingItem(BaseModel):
    """Priority-ranked location stored in PostgreSQL+PostGIS."""

    location_id: int
    name: str
    display_name: str
    country: str
    lat: float
    lon: float
    health_score: int
    stress_level: StressLevel
    stress_label: str
    water_score: int
    vegetation_score: int
    pollution_score: int
    priority_rank: int


class CompareResponse(BaseModel):
    """Side-by-side comparison between two global locations."""

    location_a: AnalysisResponse
    location_b: AnalysisResponse


class LiveDetectionRequest(BaseModel):
    """Request payload for near-real-time satellite change detection."""

    name: str = Field(..., min_length=1, max_length=200)
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    radius_km: float = Field(default=3.0, ge=0.5, le=25.0)
    window_days: int = Field(default=30, ge=7, le=90)


class SatellitePassInfo(BaseModel):
    """Latest available satellite scene metadata from Google Earth Engine."""

    sensor: str
    latest_acquisition: str
    scenes_found: int


class LiveDeltaSummary(BaseModel):
    """Recent window vs baseline window environmental delta."""

    ndvi_recent: float
    ndvi_baseline: float
    ndvi_delta_pct: float
    mndwi_recent: float
    mndwi_baseline: float
    mndwi_delta_pct: float
    lst_recent_c: float
    lst_baseline_c: float
    lst_delta_c: float
    no2_recent: float
    no2_baseline: float
    no2_delta_pct: float
    aerosol_recent: float
    aerosol_baseline: float


class LiveHotspotProperties(BaseModel):
    """Detected change attributes on a sub-zone polygon."""

    zone_name: str
    area_sq_km: float
    anomaly_level: StressLevel
    anomaly_label: str
    ndvi_delta_pct: float
    mndwi_delta_pct: float
    lst_delta_c: float
    no2_delta_pct: float
    signals: list[str]


class LiveHotspotFeature(BaseModel):
    """GeoJSON Polygon feature representing a live change-detection hotspot."""

    type: Literal["Feature"] = "Feature"
    geometry: dict[str, Any]
    properties: LiveHotspotProperties


class LiveHotspotCollection(BaseModel):
    """GeoJSON FeatureCollection of live change-detection hotspots."""

    type: Literal["FeatureCollection"] = "FeatureCollection"
    features: list[LiveHotspotFeature]


class LiveDetectionResponse(BaseModel):
    """Near-real-time satellite change detection report."""

    location_name: str
    lat: float
    lon: float
    scanned_at: str
    window_days: int
    overall_status: StressLevel
    overall_label: str
    passes: list[SatellitePassInfo]
    deltas: LiveDeltaSummary
    hotspots: LiveHotspotCollection
    alerts: list[AlertItem]

