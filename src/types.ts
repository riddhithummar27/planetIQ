export type Page =
  | 'Explore'
  | 'Overview'
  | 'Environmental map'
  | 'Live detection'
  | 'Water intelligence'
  | 'Vegetation intelligence'
  | 'Air intelligence'
  | 'Historical analysis'
  | 'Future predictions'
  | 'AI recommendations'
  | 'Alerts'
  | 'Priority rankings'
  | 'Compare locations'
  | 'Reports'

export type StressLevel = 'green' | 'yellow' | 'red'

export interface ServiceStatus {
  ready: boolean
  detail: string
}

export interface HealthResponse {
  status: string
  database: ServiceStatus
  earth_engine: ServiceStatus
  ml_models: ServiceStatus
}

export interface SearchResult {
  name: string
  display_name: string
  lat: number
  lon: number
  country: string
  category: string
  boundingbox: number[]
}

export interface SpectralMetrics {
  ndvi: number
  evi: number
  ndwi: number
  mndwi: number
  lst_c: number
  no2_umol_m2: number
  so2_umol_m2: number
  co_mmol_m2: number
  aerosol_index: number
  urban_fraction: number
  tree_ratio_pct: number
  water_ratio_pct: number
  built_ratio_pct: number
  other_ratio_pct?: number
  air_pollution_ratio_pct: number
  pm25: number
  pm10: number
  aqi: number
  us_epa_aqi?: number
  india_cpcb_naqi?: number
  european_aqi?: number
  eu_eaqi_category?: string
  aqi_category?: string
  aqi_basis?: string
  aqi_source?: string
  soil_wetness_index?: number | null
  era5_precip_mm?: number | null
  era5_evap_mm?: number | null
  era5_water_balance_mm?: number | null
  meta_canopy_pct?: number | null
  rural_lst_c?: number | null
  lst_anomaly_c?: number
  jrc_water_occurrence_pct?: number
  jrc_water_change_pct?: number
  coastal_ocean_masked?: boolean
  ocean_fraction_pct?: number
  who_2021_annual_ratio?: number
  national_annual_limit_ug_m3?: number
  national_annual_ratio?: number
  koppen_class?: string
  koppen_group?: string
  ecoregion_name?: string
}

export interface ComponentScores {
  health_score: number
  stress_level: StressLevel
  stress_label: string
  water_score: number
  vegetation_score: number
  pollution_score: number
}

export interface ZoneProperties {
  id?: number | null
  zone_name: string
  area_sq_km: number
  health_score: number
  stress_level: StressLevel
  stress_label: string
  water_score: number
  vegetation_score: number
  pollution_score: number
  metrics: SpectralMetrics
  reasons: string[]
}

export interface GeoJSONFeature {
  type: 'Feature'
  geometry: {
    type: 'Polygon'
    coordinates: number[][][]
  }
  properties: ZoneProperties
}

export interface GeoJSONFeatureCollection {
  type: 'FeatureCollection'
  features: GeoJSONFeature[]
}

export interface OsmContext {
  water_features: number
  green_features: number
  major_roads: number
  buildings_sampled: number
}

export interface HistoricalPoint {
  year: number
  ndvi: number
  evi: number
  ndwi: number
  mndwi: number
  lst_c: number
  no2_umol_m2: number
  so2_umol_m2: number
  co_mmol_m2: number
  aerosol_index: number
  urban_fraction: number
  tree_ratio_pct?: number
  water_ratio_pct?: number
  built_ratio_pct?: number
  other_ratio_pct?: number
  air_temp_c?: number
  rainfall_mm?: number
  water_score: number
  vegetation_score: number
  pollution_score: number
  health_score: number
  is_covid_anomaly?: boolean
  methodology_track?: string
}

export interface RecommendationItem {
  category: 'Water' | 'Vegetation' | 'Air'
  priority: 'HIGH' | 'MEDIUM' | 'LOW'
  title: string
  reason: string
  action: string
  intended_benefit: string
}

export interface AlertItem {
  category: 'Water' | 'Vegetation' | 'Air'
  severity: 'High' | 'Moderate' | 'Informational'
  title: string
  place: string
  observed_date: string
  description: string
  delta_pct: number
}

export interface AnalysisResponse {
  location_id: number
  name: string
  display_name: string
  country: string
  lat: number
  lon: number
  radius_km?: number
  observed_year: number
  scores: ComponentScores
  metrics: SpectralMetrics
  reasons: string[]
  osm_context: OsmContext
  zones: GeoJSONFeatureCollection
  history: HistoricalPoint[]
  recommendations: RecommendationItem[]
  alerts: AlertItem[]
  satellite_tile_url: string
  landcover_source?: string
  data_source: string
  provenance?: Record<string, unknown>
}

export type ForecastScenario = 'baseline_drift' | 'high_stress' | 'sustainable_intervention' | 'no_action'

export interface ForecastMetricDelta {
  horizon_years: number
  scenario: ForecastScenario
  projected_health_score: number
  projected_water_score: number
  projected_vegetation_score: number
  projected_pollution_score: number
  projected_stress_level?: StressLevel
  projected_ndvi?: number | null
  projected_lst_c?: number | null
  projected_tree_pct?: number | null
  vegetation_change_pct: number
  water_change_pct: number
  pollution_change_pct: number
  lst_change_c: number
  cmip6_tas_delta_c?: number | null
  cmip6_pr_delta_pct?: number | null
  health_ci_low?: number | null
  health_ci_high?: number | null
  health_ci80_low?: number | null
  health_ci80_high?: number | null
  theil_sen_slope_yr?: number | null
  mann_kendall_p?: number | null
  trend_significance?: string
  model_used: string
}

export interface BacktestSummary {
  history_span_years: number
  folds_evaluated: number
  mae_health_pts: number
  rmse_health_pts: number
  persistence_mae_pts: number
  skill_vs_persistence: number
  mae_ndvi?: number | null
  mae_lst_c?: number | null
  empirical_coverage_80: string
  empirical_coverage_90: string
  cmip6_model_count: number
  reliability_badge: 'High' | 'Medium' | 'Low'
  reliability_reason: string
}

export interface CMIP6HorizonDelta {
  horizon_years: number
  scenario: 'ssp245' | 'ssp585'
  model_count: number
  tas_delta_c: number
  tasmax_delta_c: number
  pr_delta_pct: number
  tas_spread_c: number
  pr_spread_pct: number
}

export interface TrendDiagnostic {
  pillar: string
  slope_per_year: number
  mann_kendall_p: number
  significance: string
  direction: 'improving' | 'stable' | 'declining'
  consistent_years_used: number
}

export interface ForecastTrajectoryPoint {
  year: number
  label: string
  kind: 'observed' | 'projected'
  baseline_health: number
  baseline_low: number
  baseline_high: number
  high_stress_health: number
  high_stress_low: number
  high_stress_high: number
  intervention_health: number
  intervention_low: number
  intervention_high: number
  no_action_health?: number
  no_action_low?: number
  no_action_high?: number
}

export interface PolicyArticle {
  title: string
  source: string
  url: string
  published_date: string
  category: 'government_scheme' | 'environmental_blog' | 'local_news' | 'scientific_research'
  domain_tag: 'Vegetation' | 'Water' | 'Air' | 'Climate' | 'Multi-Domain'
  signal_type: 'upcoming_scheme' | 'risk_alert' | 'research_insight'
  summary_note: string
}

export interface PolicyResearchSummary {
  location_name: string
  region_query: string
  total_sources_analyzed: number
  schemes_found: number
  blogs_found: number
  research_papers_found: number
  risk_signals_found: number
  policy_momentum_score: number
  domain_coverage: Record<string, number>
  synthesis: string[]
  articles: PolicyArticle[]
  fetched_from: string
  caveat: string
}

export interface PredictionsResponse {
  location_name: string
  baseline_year: number
  baseline_scores: ComponentScores
  forecasts: ForecastMetricDelta[]
  trajectory_series?: ForecastTrajectoryPoint[]
  trend_diagnostics?: TrendDiagnostic[]
  backtest?: BacktestSummary | null
  cmip6_forcing?: CMIP6HorizonDelta[]
  plantable_headroom_pct?: number
  policy_research?: PolicyResearchSummary | null
}

export interface RankingItem {
  location_id: number
  name: string
  display_name: string
  country: string
  lat: number
  lon: number
  health_score: number
  stress_level: StressLevel
  stress_label: string
  water_score: number
  vegetation_score: number
  pollution_score: number
  priority_rank: number
}

export interface CompareResponse {
  location_a: AnalysisResponse
  location_b: AnalysisResponse
}

export interface SatellitePassInfo {
  sensor: string
  latest_acquisition: string
  scenes_found: number
}

export interface LiveDeltaSummary {
  ndvi_recent: number
  ndvi_baseline: number
  ndvi_delta_pct: number
  mndwi_recent: number
  mndwi_baseline: number
  mndwi_delta_pct: number
  lst_recent_c: number
  lst_baseline_c: number
  lst_delta_c: number
  no2_recent: number
  no2_baseline: number
  no2_delta_pct: number
  aerosol_recent: number
  aerosol_baseline: number
}

export interface LiveHotspotProperties {
  zone_name: string
  area_sq_km: number
  anomaly_level: StressLevel
  anomaly_label: string
  ndvi_delta_pct: number
  mndwi_delta_pct: number
  lst_delta_c: number
  no2_delta_pct: number
  signals: string[]
}

export interface LiveHotspotFeature {
  type: 'Feature'
  geometry: {
    type: 'Polygon'
    coordinates: number[][][]
  }
  properties: LiveHotspotProperties
}

export interface LiveDetectionResponse {
  location_name: string
  lat: number
  lon: number
  scanned_at: string
  window_days: number
  overall_status: StressLevel
  overall_label: string
  passes: SatellitePassInfo[]
  deltas: LiveDeltaSummary
  hotspots: {
    type: 'FeatureCollection'
    features: LiveHotspotFeature[]
  }
  alerts: AlertItem[]
}
