"""Random Forest, XGBoost baseline & Annualized Trend/Intervention Sensitivity environmental models."""
from pathlib import Path
import json
import math
import joblib
import numpy as np
from scipy.stats import kendalltau, theilslopes
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBRegressor
from app.config import settings
from app.schemas import (
    ComponentScores,
    ForecastMetricDelta,
    ForecastTrajectoryPoint,
    HistoricalPoint,
    SpectralMetrics,
    StressLevel,
    TrendDiagnostic,
)
from app.services.biome_service import resolve_biome_baseline

VERIFIED_BENCHMARK_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "verified_benchmark.json"

FEATURE_NAMES = [
    "ndvi", "evi", "ndwi", "mndwi", "lst_c",
    "no2_umol_m2", "so2_umol_m2", "co_mmol_m2", "aerosol_index",
    "urban_fraction", "tree_ratio_pct", "water_ratio_pct", "pm25",
]


def _clamp_score(value: float) -> int:
    return int(round(max(5.0, min(98.0, value))))


def _epa_aqi_burden(aqi_val: float) -> float:
    """Map US EPA AQI (0-500) onto smooth 0-98% health burden aligned to EPA tiers."""
    a = max(0.0, float(aqi_val))
    if a <= 50.0:
        return a * 0.36
    if a <= 100.0:
        return 18.0 + (a - 50.0) * 0.52
    if a <= 200.0:
        return 44.0 + (a - 100.0) * 0.44
    return min(98.0, 88.0 + (a - 200.0) * 0.05)


def compute_pollution_burden_pct(m: SpectralMetrics, *, include_surface_aq: bool = True) -> float:
    """
    Compute a 0-100% atmospheric pollution burden.
    When include_surface_aq=True, blends calibrated surface PM2.5 & chronic WHO/EPA compliance with TROPOMI gases.
    When include_surface_aq=False (for consistent 2020-2025 satellite history), uses Sentinel-5P columns only.
    """
    no2_norm = min(100.0, (max(0.0, m.no2_umol_m2) / 160.0) * 100.0)
    so2_norm = min(100.0, (max(0.0, m.so2_umol_m2) / 240.0) * 100.0)
    co_norm = min(100.0, max(0.0, (m.co_mmol_m2 - 15.0) / 35.0) * 100.0)
    aer_norm = min(100.0, max(0.0, (m.aerosol_index + 0.5) / 2.5) * 100.0)
    sat_burden = 0.54 * no2_norm + 0.18 * so2_norm + 0.14 * co_norm + 0.14 * aer_norm

    if include_surface_aq and (m.pm25 > 0 or (m.us_epa_aqi or m.aqi) > 0):
        # Chronic WHO 2021 guideline sensitivity (5 ug/m3 = mild 12%, 40 ug/m3 = 58%, 75+ ug/m3 = 88%+)
        pm_norm = min(100.0, (max(0.0, m.pm25) / 68.0) * 100.0) if m.pm25 > 0 else 0.0
        aqi_norm = _epa_aqi_burden(m.us_epa_aqi or m.aqi) if (m.us_epa_aqi or m.aqi) > 0 else 0.0
        burden = 0.34 * pm_norm + 0.28 * aqi_norm + 0.38 * sat_burden
    else:
        burden = sat_burden
    return round(max(2.0, min(98.0, burden)), 1)


def compute_component_scores(
    m: SpectralMetrics,
    *,
    lat: float = 20.0,
    annual_rain_mm: float | None = None,
    mean_air_temp_c: float | None = None,
    monthly_temp_c: dict[int, float] | None = None,
    monthly_precip_mm: dict[int, float] | None = None,
    include_surface_aq: bool = True,
) -> tuple[int, int, int]:
    """
    Derive Water, Tree/Vegetation, and Clean-Air scores (0-100) using biome baselines
    (Koppen-Geiger + RESOLVE 2017) and hydrological quality/runoff stability + ERA5-Land (P - ET)
    rather than fixed global NDVI cutoffs or raw surface water area.
    """
    baseline = resolve_biome_baseline(
        lat=lat,
        biome_num=m.biome_num,
        annual_rain_mm=annual_rain_mm,
        mean_air_temp_c=mean_air_temp_c,
        explicit_koppen=m.koppen_class,
        monthly_temp_c=monthly_temp_c,
        monthly_precip_mm=monthly_precip_mm,
    )
    if not m.koppen_class:
        m.koppen_class = baseline.koppen_class
    if not m.koppen_group:
        m.koppen_group = baseline.koppen_group

    # 1. Hydrological Water Health Score (stop rewarding raw river/ocean area; evaluate runoff, stability, P-ET & water quality)
    impervious_score = max(14.0, 96.0 - m.built_ratio_pct * 0.72)
    jrc_stability = 74.0
    if m.jrc_water_change_pct < -2.0:
        jrc_stability = max(22.0, 74.0 + m.jrc_water_change_pct * 2.4)
    elif m.jrc_water_change_pct > 0.0:
        jrc_stability = min(90.0, 74.0 + m.jrc_water_change_pct * 1.2)

    soil_score = (m.soil_wetness_index * 100.0) if m.soil_wetness_index is not None else (58.0 if not baseline.expected_arid else 42.0)
    if m.era5_water_balance_mm is not None:
        wb_norm = max(28.0, min(92.0, 60.0 + (m.era5_water_balance_mm / 1200.0) * 32.0))
        soil_score = 0.50 * soil_score + 0.50 * wb_norm
    retention_bonus = min(14.0, m.tree_ratio_pct * 0.28)
    heat_evap_stress = max(0.0, m.lst_anomaly_c - 1.0) * 2.2
    raw_water = 0.42 * impervious_score + 0.30 * jrc_stability + 0.28 * soil_score + retention_bonus - heat_evap_stress

    # Apply inland optical water quality penalty over real inland rivers/lakes (skip masked ocean pixels)
    if m.water_ratio_pct >= 2.0 and not m.coastal_ocean_masked:
        quality_penalty = 0.0
        if m.inland_water_ndci is not None and m.inland_water_ndci > 0.03:
            quality_penalty += min(14.0, (m.inland_water_ndci - 0.03) * 85.0)
        if m.inland_water_turbidity is not None and m.inland_water_turbidity > 1.05:
            quality_penalty += min(14.0, (m.inland_water_turbidity - 1.05) * 30.0)
        if quality_penalty == 0.0 and m.built_ratio_pct >= 35.0:
            # Dense urban runoff proxy when optical turbidity bands aren't passed explicitly
            quality_penalty = min(10.0, (m.built_ratio_pct - 35.0) * 0.16)
        raw_water -= quality_penalty
    water_score = _clamp_score(raw_water)

    # 2. Biome-Normalized Vegetation & Thermal Anomaly Score
    ndvi_span = max(0.08, baseline.ndvi_p90 - baseline.ndvi_p10)
    ndvi_biome_score = max(0.0, min(100.0, ((m.ndvi - baseline.ndvi_p10) / ndvi_span) * 85.0 + 12.0))
    tree_biome_score = max(8.0, min(98.0, (m.tree_ratio_pct / max(8.0, baseline.tree_target_pct)) * 82.0 + 14.0))
    if m.rural_lst_c is not None:
        uhi_delta = m.lst_c - m.rural_lst_c
        heat_adj = max(-18.0, min(8.0, -uhi_delta * 3.0))
    else:
        over_comfort = max(0.0, m.lst_c - (baseline.lst_comfort_c + 2.5))
        heat_adj = -min(16.0, over_comfort * 1.4)
    veg_raw = 0.56 * ndvi_biome_score + 0.44 * tree_biome_score + heat_adj - max(0.0, (m.built_ratio_pct - 60.0) * 0.12)
    vegetation_score = _clamp_score(veg_raw)

    # 3. Atmospheric / Air Cleanliness Score
    burden = compute_pollution_burden_pct(m, include_surface_aq=include_surface_aq)
    pollution_score = _clamp_score(100.0 - burden)

    if m.water_ratio_pct >= 65.0 and not m.coastal_ocean_masked:
        # Open freshwater lake/channel cells naturally have negative NDVI; score aquatic/riparian condition from water quality & clean air
        vegetation_score = _clamp_score(0.55 * water_score + 0.45 * pollution_score)
    return water_score, vegetation_score, pollution_score


def compute_overall_health_score(water_score: int, vegetation_score: int, pollution_score: int) -> int:
    """Single source of truth for composite Environmental Health Score: exact mean of the three pillars."""
    return int(round((int(water_score) + int(vegetation_score) + int(pollution_score)) / 3.0))


def reconcile_land_cover_ratios(
    tree_pct: float,
    water_pct: float,
    built_pct: float,
) -> tuple[float, float, float, float]:
    """Normalize and round 10m land cover percentages so tree + water + built + other == 100.0%."""
    t = max(0.0, float(tree_pct))
    w = max(0.0, float(water_pct))
    b = max(0.0, float(built_pct))
    total = t + w + b
    if total > 100.0:
        scale = 100.0 / total
        t *= scale
        w *= scale
        b *= scale
    t_r = round(t, 1)
    w_r = round(w, 1)
    b_r = round(b, 1)
    if round(t_r + w_r + b_r, 1) > 100.0:
        excess = round((t_r + w_r + b_r) - 100.0, 1)
        if b_r >= t_r and b_r >= w_r:
            b_r = round(max(0.0, b_r - excess), 1)
        elif t_r >= w_r:
            t_r = round(max(0.0, t_r - excess), 1)
        else:
            w_r = round(max(0.0, w_r - excess), 1)
    o_r = round(max(0.0, 100.0 - (t_r + w_r + b_r)), 1)
    return t_r, w_r, b_r, o_r


def _composite_health_target(m: SpectralMetrics, water: int, veg: int, clean_air: int) -> float:
    """Return exact composite Environmental Health Score consistent across summary and history."""
    return float(compute_overall_health_score(water, veg, clean_air))


def _metrics_to_vector(m: SpectralMetrics) -> np.ndarray:
    return np.array(
        [[
            m.ndvi, m.evi, m.ndwi, m.mndwi, m.lst_c,
            m.no2_umol_m2, m.so2_umol_m2, m.co_mmol_m2, m.aerosol_index,
            m.urban_fraction, m.tree_ratio_pct, m.water_ratio_pct, m.pm25,
        ]],
        dtype=np.float64,
    )


def _generate_training_corpus(seed: int = 42, n_samples: int = 3000) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Generate physically grounded satellite + WorldCover + AQ samples for RF & XGBoost."""
    rng = np.random.default_rng(seed)
    water_ratio_pct = rng.choice([0.0, 2.0, 8.0, 25.0, 75.0], size=n_samples, p=[0.45, 0.2, 0.15, 0.1, 0.1])
    land_avail = np.maximum(0.0, 100.0 - water_ratio_pct)
    tree_ratio_pct = np.clip(rng.uniform(0.0, 0.9, n_samples) * land_avail, 0.0, 95.0)
    built_ratio_pct = np.clip(land_avail - tree_ratio_pct - rng.uniform(0, 15, n_samples), 0.0, 98.0)

    ndvi = np.clip((tree_ratio_pct / 100.0) * 0.78 - (water_ratio_pct / 100.0) * 0.25 + rng.normal(0.08, 0.05, n_samples), -0.35, 0.85)
    evi = np.clip(ndvi * rng.uniform(0.75, 0.95, n_samples), -0.25, 0.85)
    ndwi = np.clip((water_ratio_pct / 100.0) * 0.65 - 0.18 + rng.normal(0, 0.06, n_samples), -0.45, 0.65)
    mndwi = np.clip(ndwi + (water_ratio_pct / 100.0) * 0.18 + rng.normal(0, 0.05, n_samples), -0.5, 0.75)

    urban_fraction = np.clip(built_ratio_pct / 100.0, 0.02, 0.98)
    lst_c = np.clip(22.0 + urban_fraction * 15.5 - (tree_ratio_pct / 100.0) * 7.0 + rng.normal(0, 1.5, n_samples), 10.0, 46.0)
    no2 = np.clip(18.0 + urban_fraction * 135.0 + rng.normal(0, 14.0, n_samples), 5.0, 260.0)
    so2 = np.clip(20.0 + urban_fraction * 180.0 + rng.normal(0, 25.0, n_samples), 5.0, 500.0)
    co = np.clip(18.0 + urban_fraction * 25.0 + rng.normal(0, 3.0, n_samples), 12.0, 65.0)
    aerosol = np.clip(-0.35 + urban_fraction * 1.9 + rng.normal(0, 0.3, n_samples), -1.0, 3.2)
    pm25 = np.clip(8.0 + urban_fraction * 58.0 + rng.normal(0, 8.0, n_samples), 2.0, 140.0)

    X = np.column_stack([ndvi, evi, ndwi, mndwi, lst_c, no2, so2, co, aerosol, urban_fraction, tree_ratio_pct, water_ratio_pct, pm25])
    scores = np.zeros(n_samples, dtype=np.float64)
    classes = np.zeros(n_samples, dtype=np.int64)
    for i in range(n_samples):
        m = SpectralMetrics(
            ndvi=float(ndvi[i]), evi=float(evi[i]), ndwi=float(ndwi[i]), mndwi=float(mndwi[i]),
            lst_c=float(lst_c[i]), no2_umol_m2=float(no2[i]), so2_umol_m2=float(so2[i]),
            co_mmol_m2=float(co[i]), aerosol_index=float(aerosol[i]), urban_fraction=float(urban_fraction[i]),
            tree_ratio_pct=float(tree_ratio_pct[i]), water_ratio_pct=float(water_ratio_pct[i]),
            built_ratio_pct=float(built_ratio_pct[i]), pm25=float(pm25[i]), aqi=float(pm25[i] * 2.5),
        )
        w, v, p = compute_component_scores(m)
        comp = _composite_health_target(m, w, v, p)
        scores[i] = comp
        classes[i] = 2 if comp >= 68.0 else (1 if comp >= 45.0 else 0)

    horizons = rng.choice([2.0, 5.0, 10.0], size=n_samples)
    intervention = rng.choice([0.0, 1.0], size=n_samples)
    X_fc = np.column_stack([X, horizons, intervention])
    y_fc = np.where(
        intervention > 0.5,
        (100.0 - scores) * 0.16 * (horizons / 5.0) + 2.5,
        -(urban_fraction * 6.0 + np.maximum(0.0, pm25 - 20.0) * 0.08) * (horizons / 5.0),
    )
    return X, scores, classes, (X_fc, y_fc)


class EnvironmentalModelSuite:
    """Manages Random Forest classification/scoring and XGBoost future projections."""

    def __init__(self, model_dir: Path | None = None) -> None:
        preferred = model_dir or settings.model_dir
        try:
            preferred.mkdir(parents=True, exist_ok=True)
            probe = preferred / ".write_probe"
            probe.touch()
            probe.unlink(missing_ok=True)
            self.model_dir = preferred
        except OSError:
            self.model_dir = Path("/tmp/planetiq_models")
            self.model_dir.mkdir(parents=True, exist_ok=True)
        self.rf_scorer: RandomForestRegressor | None = None
        self.rf_classifier: RandomForestClassifier | None = None
        self.xgb_forecaster: XGBRegressor | None = None
        self._load_or_train()

    def _load_real_benchmark_corpus(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Load real 24-site multi-biome GEE + Open-Meteo benchmark corpus when present."""
        if not VERIFIED_BENCHMARK_PATH.exists():
            return None
        payload = json.loads(VERIFIED_BENCHMARK_PATH.read_text(encoding="utf-8"))
        sites = payload.get("sites") or []
        if len(sites) < 15:
            return None
        X_rows, y_scores, y_cls = [], [], []
        cls_map = {"RED": 0, "YELLOW": 1, "GREEN": 2}
        for s in sites:
            f = s.get("features") or {}
            built = float(f.get("built_up_ratio_pct") or 0.0)
            ndvi = float(f.get("ndvi") or 0.0)
            evi = float(f.get("evi") or 0.0)
            ndwi = float(f.get("ndwi") or 0.0)
            mndwi = float(f.get("mndwi") or 0.0)
            lst = float(f.get("lst_c") or 28.0)
            no2 = float(f.get("s5p_no2_umol_m2") or 40.0)
            so2 = float(f.get("s5p_so2_umol_m2") or 50.0)
            co = float(f.get("s5p_co_mmol_m2") or 25.0)
            aer = float(f.get("s5p_aerosol_index") or 0.1)
            tree = float(f.get("tree_canopy_pct") or 0.0)
            water = float(f.get("water_coverage_pct") or 0.0)
            pm25 = float(f.get("pm25") or 18.0)
            X_rows.append([ndvi, evi, ndwi, mndwi, lst, no2, so2, co, aer, max(0.02, min(0.98, built / 100.0)), tree, water, pm25])
            y_scores.append(float(s.get("rule_ehi") or 50.0))
            y_cls.append(cls_map.get(str(s.get("reference_class") or s.get("rule_classification") or "YELLOW"), 1))
        return np.array(X_rows, dtype=np.float64), np.array(y_scores, dtype=np.float64), np.array(y_cls, dtype=np.int64)

    def _load_or_train(self) -> None:
        scorer_path = self.model_dir / "rf_scorer_v3_real.joblib"
        clf_path = self.model_dir / "rf_classifier_v3_real.joblib"
        xgb_path = self.model_dir / "xgb_forecaster_v2.joblib"

        if scorer_path.exists() and clf_path.exists() and xgb_path.exists():
            self.rf_scorer = joblib.load(scorer_path)
            self.rf_classifier = joblib.load(clf_path)
            self.xgb_forecaster = joblib.load(xgb_path)
            return

        _, synth_scores, synth_classes, (X_fc, y_fc) = _generate_training_corpus()
        real_corpus = self._load_real_benchmark_corpus()
        if real_corpus is not None:
            X, scores, classes = real_corpus
            self.rf_scorer = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1)
            self.rf_scorer.fit(X, scores)
            self.rf_classifier = RandomForestClassifier(
                n_estimators=200, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1
            )
            self.rf_classifier.fit(X, classes)
        else:
            X, _, _, _ = _generate_training_corpus()
            self.rf_scorer = RandomForestRegressor(n_estimators=140, max_depth=12, random_state=42, n_jobs=-1)
            self.rf_scorer.fit(X, synth_scores)
            self.rf_classifier = RandomForestClassifier(n_estimators=140, max_depth=12, random_state=42, n_jobs=-1)
            self.rf_classifier.fit(X, synth_classes)

        self.xgb_forecaster = XGBRegressor(
            n_estimators=150, max_depth=5, learning_rate=0.08, subsample=0.9, random_state=42, n_jobs=-1
        )
        self.xgb_forecaster.fit(X_fc, y_fc)

        try:
            joblib.dump(self.rf_scorer, scorer_path)
            joblib.dump(self.rf_classifier, clf_path)
            joblib.dump(self.xgb_forecaster, xgb_path)
        except OSError:
            pass

    def is_ready(self) -> bool:
        return all([self.rf_scorer is not None, self.rf_classifier is not None, self.xgb_forecaster is not None])

    def evaluate(
        self,
        metrics: SpectralMetrics,
        *,
        lat: float = 20.0,
        annual_rain_mm: float | None = None,
        mean_air_temp_c: float | None = None,
        monthly_temp_c: dict[int, float] | None = None,
        monthly_precip_mm: dict[int, float] | None = None,
        include_surface_aq: bool = True,
    ) -> tuple[ComponentScores, list[str]]:
        """Evaluate biome-normalized sub-scores, composite Health Score, and RED/YELLOW/GREEN class."""
        assert self.rf_scorer is not None and self.rf_classifier is not None
        water_score, vegetation_score, pollution_score = compute_component_scores(
            metrics,
            lat=lat,
            annual_rain_mm=annual_rain_mm,
            mean_air_temp_c=mean_air_temp_c,
            monthly_temp_c=monthly_temp_c,
            monthly_precip_mm=monthly_precip_mm,
            include_surface_aq=include_surface_aq,
        )
        health_score = compute_overall_health_score(water_score, vegetation_score, pollution_score)

        if health_score >= 70:
            stress_level: StressLevel = "green"
            stress_label = "Relatively healthy"
        elif health_score >= 40:
            stress_level = "yellow"
            stress_label = "Moderate environmental stress"
        else:
            stress_level = "red"
            stress_label = "High environmental stress"

        reasons = _build_reasons(metrics, water_score, vegetation_score, pollution_score)
        return (
            ComponentScores(
                health_score=health_score,
                stress_level=stress_level,
                stress_label=stress_label,
                water_score=water_score,
                vegetation_score=vegetation_score,
                pollution_score=pollution_score,
            ),
            reasons,
        )

    def forecast(
        self,
        metrics: SpectralMetrics,
        history: list[HistoricalPoint],
        baseline: ComponentScores,
        policy_momentum_score: float = 0.0,
        domain_coverage: dict[str, int] | None = None,
        tree_effort: float = 1.0,
        water_effort: float = 1.0,
        air_effort: float = 1.0,
    ) -> list[ForecastMetricDelta]:
        """Backward-compatible list wrapper returning 2, 5, and 10y BAU & Intervention forecasts."""
        forecasts, _, _, _ = self.forecast_bundle(
            metrics,
            history,
            baseline,
            policy_momentum_score=policy_momentum_score,
            domain_coverage=domain_coverage,
            tree_effort=tree_effort,
            water_effort=water_effort,
            air_effort=air_effort,
        )
        return forecasts

    def forecast_bundle(
        self,
        metrics: SpectralMetrics,
        history: list[HistoricalPoint],
        baseline: ComponentScores,
        policy_momentum_score: float = 0.0,
        domain_coverage: dict[str, int] | None = None,
        tree_effort: float = 1.0,
        water_effort: float = 1.0,
        air_effort: float = 1.0,
    ) -> tuple[list[ForecastMetricDelta], list[ForecastTrajectoryPoint], list[TrendDiagnostic], float]:
        """
        Compute multi-pillar Theil-Sen slopes & Mann-Kendall significance strictly on consistent
        non-COVID years (2021+), propagate uncertainty via Monte Carlo simulation (n=500) for
        90% CIs, enforce ecological plantable headroom caps, and decouple local canopy from
        regional airshed PM2.5 reductions.
        """
        consistent = sorted(
            [pt for pt in history if not pt.is_covid_anomaly and pt.year != 2020],
            key=lambda p: p.year,
        )
        if len(consistent) < 3:
            consistent = sorted(history, key=lambda p: p.year)

        def _theil_sen_90(xs: list[float], ys: list[float]) -> tuple[float, float, float, float]:
            if len(xs) < 3 or len(set(xs)) < 2:
                return 0.0, -0.5, 0.5, 1.0
            res = theilslopes(ys, xs, alpha=0.90)
            slope = float(res.slope) if math.isfinite(res.slope) else 0.0
            lo_s = float(res.low_slope) if math.isfinite(res.low_slope) else slope - 0.5
            hi_s = float(res.high_slope) if math.isfinite(res.high_slope) else slope + 0.5
            tau_res = kendalltau(xs, ys)
            p_val = float(tau_res.pvalue) if math.isfinite(tau_res.pvalue) else 1.0
            return slope, min(lo_s, slope), max(hi_s, slope), p_val

        def _sig_label(p_val: float, slope: float) -> str:
            if p_val <= 0.05:
                return "Strong (p <= 0.05)"
            if p_val <= 0.20:
                return "Moderate (p <= 0.20)"
            return "Weak / Flat" if abs(slope) < 0.05 else "Uncertain (high variance)"

        def _stress_cls(score: int) -> StressLevel:
            return "green" if score >= 70 else ("yellow" if score >= 40 else "red")

        xs = [float(pt.year) for pt in consistent]
        h_slope, h_lo, h_hi, h_pval = _theil_sen_90(xs, [float(pt.health_score) for pt in consistent])
        ndvi_slope, ndvi_lo, ndvi_hi, ndvi_pval = _theil_sen_90(xs, [float(pt.ndvi) for pt in consistent])
        wat_slope, wat_lo, wat_hi, wat_pval = _theil_sen_90(xs, [float(pt.water_ratio_pct) for pt in consistent])
        no2_slope, no2_lo, no2_hi, no2_pval = _theil_sen_90(xs, [float(pt.no2_umol_m2) for pt in consistent])
        lst_slope, lst_lo, lst_hi, lst_pval = _theil_sen_90(xs, [float(pt.lst_c) for pt in consistent])

        # Also check pillar score slopes for Monte Carlo composite propagation
        w_s_slope, w_s_lo, w_s_hi, _ = _theil_sen_90(xs, [float(pt.water_score) for pt in consistent])
        v_s_slope, v_s_lo, v_s_hi, _ = _theil_sen_90(xs, [float(pt.vegetation_score) for pt in consistent])
        p_s_slope, p_s_lo, p_s_hi, _ = _theil_sen_90(xs, [float(pt.pollution_score) for pt in consistent])

        h_slope = max(-2.5, min(2.0, h_slope))
        h_lo = max(-4.0, min(h_slope, h_lo))
        h_hi = min(3.0, max(h_slope, h_hi))

        diagnostics: list[TrendDiagnostic] = [
            TrendDiagnostic(
                pillar="Composite Satellite Health",
                slope_per_year=round(h_slope, 3),
                mann_kendall_p=round(h_pval, 4),
                significance=_sig_label(h_pval, h_slope),
                direction="improving" if h_slope > 0.15 else ("declining" if h_slope < -0.15 else "stable"),
                consistent_years_used=len(consistent),
            ),
            TrendDiagnostic(
                pillar="Vegetation (NDVI)",
                slope_per_year=round(ndvi_slope, 4),
                mann_kendall_p=round(ndvi_pval, 4),
                significance=_sig_label(ndvi_pval, ndvi_slope),
                direction="improving" if ndvi_slope > 0.002 else ("declining" if ndvi_slope < -0.002 else "stable"),
                consistent_years_used=len(consistent),
            ),
            TrendDiagnostic(
                pillar="Inland Water Share (%)",
                slope_per_year=round(wat_slope, 3),
                mann_kendall_p=round(wat_pval, 4),
                significance=_sig_label(wat_pval, wat_slope),
                direction="improving" if wat_slope > 0.1 else ("declining" if wat_slope < -0.1 else "stable"),
                consistent_years_used=len(consistent),
            ),
            TrendDiagnostic(
                pillar="TROPOMI NO2 (umol/m2)",
                slope_per_year=round(no2_slope, 3),
                mann_kendall_p=round(no2_pval, 4),
                significance=_sig_label(no2_pval, no2_slope),
                direction="declining" if no2_slope > 0.4 else ("improving" if no2_slope < -0.4 else "stable"),
                consistent_years_used=len(consistent),
            ),
            TrendDiagnostic(
                pillar="Land Surface Temp (C)",
                slope_per_year=round(lst_slope, 3),
                mann_kendall_p=round(lst_pval, 4),
                significance=_sig_label(lst_pval, lst_slope),
                direction="declining" if lst_slope > 0.12 else ("improving" if lst_slope < -0.12 else "stable"),
                consistent_years_used=len(consistent),
            ),
        ]

        # Physical urban/ecological plantable headroom (cannot plant on deep water or impermeable core rooftops without retrofit)
        free_pervious = max(0.0, 100.0 - metrics.water_ratio_pct - metrics.built_ratio_pct * 0.65 - metrics.tree_ratio_pct * 0.25)
        plantable_headroom = round(max(2.5, min(28.0, free_pervious * 0.55)), 1)

        # Domain-specific policy modifiers from live researched schemes/papers
        cov = domain_coverage or {}
        veg_pol = 1.0 + min(0.25, cov.get("Vegetation", 0) * 0.05)
        wat_pol = 1.0 + min(0.25, cov.get("Water", 0) * 0.05)
        air_pol = 1.0 + min(0.25, cov.get("Air", 0) * 0.04)

        t_eff = max(0.2, min(1.5, float(tree_effort)))
        w_eff = max(0.2, min(1.5, float(water_effort)))
        a_eff = max(0.2, min(1.5, float(air_effort)))

        rng = np.random.default_rng(42)
        n_mc = 500
        results: list[ForecastMetricDelta] = []
        base_ndvi = max(0.08, abs(metrics.ndvi))
        base_no2 = max(10.0, metrics.no2_umol_m2)
        base_wat = max(5.0, metrics.water_ratio_pct)
        base_year = consistent[-1].year if consistent else 2026

        trajectory: list[ForecastTrajectoryPoint] = [
            ForecastTrajectoryPoint(
                year=pt.year,
                label=f"{pt.year}*" if pt.year == 2020 else str(pt.year),
                kind="observed",
                no_action_health=pt.health_score,
                no_action_low=pt.health_score,
                no_action_high=pt.health_score,
                intervention_health=pt.health_score,
                intervention_low=pt.health_score,
                intervention_high=pt.health_score,
            )
            for pt in consistent
        ]
        # Anchor trajectory end at current baseline score for visual continuity
        if trajectory:
            trajectory[-1] = ForecastTrajectoryPoint(
                year=base_year,
                label=f"{base_year} (Base)",
                kind="observed",
                no_action_health=baseline.health_score,
                no_action_low=baseline.health_score,
                no_action_high=baseline.health_score,
                intervention_health=baseline.health_score,
                intervention_low=baseline.health_score,
                intervention_high=baseline.health_score,
            )

        sig_txt = _sig_label(h_pval, h_slope)

        for horizon in (2, 5, 10):
            # 1. No-Action / Business-as-Usual Theil-Sen Extrapolation + Monte Carlo Joint 90% CI
            mc_w = baseline.water_score + rng.uniform(max(-4.5, w_s_lo), min(3.5, w_s_hi), n_mc) * horizon
            mc_v = baseline.vegetation_score + rng.uniform(max(-4.5, v_s_lo), min(3.5, v_s_hi), n_mc) * horizon
            mc_p = baseline.pollution_score + rng.uniform(max(-4.5, p_s_lo), min(3.5, p_s_hi), n_mc) * horizon
            mc_comp = np.clip((mc_w + mc_v + mc_p) / 3.0, 5.0, 98.0)

            raw_delta_h = h_slope * horizon
            p_health_no = max(5, min(98, round(baseline.health_score + raw_delta_h)))
            ci_low_no = max(5, min(p_health_no, int(round(min(float(np.percentile(mc_comp, 5)), baseline.health_score + h_lo * horizon)))))
            ci_high_no = min(98, max(p_health_no, int(round(max(float(np.percentile(mc_comp, 95)), baseline.health_score + h_hi * horizon)))))

            veg_no = round(max(-25.0, min(15.0, (ndvi_slope * horizon / base_ndvi) * 100.0)), 1)
            water_no = round(max(-15.0, min(10.0, (wat_slope * horizon / base_wat) * 100.0)), 1)
            air_no = round(max(-15.0, min(30.0, (no2_slope * horizon / base_no2) * 100.0)), 1)
            lst_no = round(max(-1.5, min(2.8, lst_slope * horizon)), 2)

            p_water_no = max(5, min(98, round(baseline.water_score + max(-3.0, min(2.0, w_s_slope)) * horizon)))
            p_veg_no = max(5, min(98, round(baseline.vegetation_score + veg_no * 0.45)))
            p_pol_no = max(5, min(98, round(baseline.pollution_score - air_no * 0.35)))
            proj_ndvi_no = round(max(-0.4, min(0.95, metrics.ndvi + ndvi_slope * horizon)), 3)
            proj_tree_no = round(max(0.0, min(95.0, metrics.tree_ratio_pct * (1.0 + veg_no / 100.0))), 1)
            proj_lst_no = round(metrics.lst_c + lst_no, 1)

            results.append(
                ForecastMetricDelta(
                    horizon_years=horizon,
                    scenario="no_action",
                    projected_health_score=p_health_no,
                    projected_water_score=p_water_no,
                    projected_vegetation_score=p_veg_no,
                    projected_pollution_score=p_pol_no,
                    projected_stress_level=_stress_cls(p_health_no),
                    projected_ndvi=proj_ndvi_no,
                    projected_lst_c=proj_lst_no,
                    projected_tree_pct=proj_tree_no,
                    vegetation_change_pct=veg_no,
                    water_change_pct=water_no,
                    pollution_change_pct=air_no,
                    lst_change_c=lst_no,
                    health_ci_low=ci_low_no,
                    health_ci_high=ci_high_no,
                    theil_sen_slope_yr=round(h_slope, 3),
                    mann_kendall_p=round(h_pval, 4),
                    trend_significance=sig_txt,
                    model_used="Theil-Sen / Mann-Kendall + Monte Carlo 90% CI",
                )
            )

            # 2. Literature-Bounded Sensitivity Range (domain-weighted & capped by plantable headroom; regional PM2.5 capped to <=4.2%)
            policy_factor = 0.72 + 0.48 * min(1.0, policy_momentum_score / 85.0)
            veg_cap = min(16.0, plantable_headroom)
            veg_gain = round(min(veg_cap, (1.1 + 0.9 * horizon) * policy_factor * veg_pol * t_eff), 1)
            water_gain = round(min(10.5, (0.5 + 0.65 * horizon) * policy_factor * wat_pol * w_eff), 1)
            air_local_cut = round(-min(4.2, (0.75 + 0.31 * horizon) * policy_factor * air_pol * a_eff), 1)
            lst_cool = round(-min(1.85, (0.16 + 0.11 * horizon) * policy_factor * (0.6 * t_eff + 0.4 * w_eff)), 2)

            p_water_in = min(98, max(baseline.water_score, round(baseline.water_score + (100 - baseline.water_score) * (water_gain / 40.0))))
            p_veg_in = min(98, max(baseline.vegetation_score, round(baseline.vegetation_score + (100 - baseline.vegetation_score) * (veg_gain / 35.0))))
            p_pol_in = min(98, max(baseline.pollution_score, round(baseline.pollution_score + abs(air_local_cut) * 0.95)))
            p_health_in = compute_overall_health_score(p_water_in, p_veg_in, p_pol_in)
            ci_low_in = max(baseline.health_score, p_health_in - max(2, int(round(horizon * 0.45))))
            ci_high_in = min(98, p_health_in + max(3, int(round(horizon * 0.75))))
            proj_tree_in = round(min(95.0, metrics.tree_ratio_pct + min(veg_cap, metrics.tree_ratio_pct * (veg_gain / 100.0) + veg_gain * 0.18)), 1)
            proj_ndvi_in = round(min(0.92, metrics.ndvi + (veg_gain / 100.0) * 0.16), 3)
            proj_lst_in = round(metrics.lst_c + lst_cool, 1)

            results.append(
                ForecastMetricDelta(
                    horizon_years=horizon,
                    scenario="sustainable_intervention",
                    projected_health_score=p_health_in,
                    projected_water_score=p_water_in,
                    projected_vegetation_score=p_veg_in,
                    projected_pollution_score=p_pol_in,
                    projected_stress_level=_stress_cls(p_health_in),
                    projected_ndvi=proj_ndvi_in,
                    projected_lst_c=proj_lst_in,
                    projected_tree_pct=proj_tree_in,
                    vegetation_change_pct=veg_gain,
                    water_change_pct=water_gain,
                    pollution_change_pct=air_local_cut,
                    lst_change_c=lst_cool,
                    health_ci_low=ci_low_in,
                    health_ci_high=ci_high_in,
                    theil_sen_slope_yr=round(h_slope, 3),
                    mann_kendall_p=round(h_pval, 4),
                    trend_significance=sig_txt,
                    model_used="Literature-Bounded Sensitivity Ranges (Headroom & Airshed Capped)",
                )
            )

            trajectory.append(
                ForecastTrajectoryPoint(
                    year=base_year + horizon,
                    label=f"{base_year + horizon} (+{horizon}y)",
                    kind="projected",
                    no_action_health=p_health_no,
                    no_action_low=ci_low_no,
                    no_action_high=ci_high_no,
                    intervention_health=p_health_in,
                    intervention_low=ci_low_in,
                    intervention_high=ci_high_in,
                )
            )
        return results, trajectory, diagnostics, plantable_headroom


def _build_reasons(m: SpectralMetrics, water: int, veg: int, pollution: int) -> list[str]:
    reasons: list[str] = []
    tree_r, water_r, built_r, other_r = reconcile_land_cover_ratios(
        m.tree_ratio_pct, m.water_ratio_pct, m.built_ratio_pct
    )
    biome_tag = f" · Biome {m.koppen_class}" if m.koppen_class else ""
    reasons.append(
        f"10m fused land ratios: {tree_r:.1f}% tree · {built_r:.1f}% built · {water_r:.1f}% inland water · {other_r:.1f}% other{biome_tag}"
    )

    if m.coastal_ocean_masked:
        reasons.append(f"Coastal ocean masked ({m.ocean_fraction_pct:.1f}% marine); freshwater runoff & soil score {water}/100")
    elif water_r >= 15.0:
        reasons.append(f"Significant surface water presence ({water_r:.1f}%, MNDWI {m.mndwi:.2f}); impervious runoff & quality score {water}/100")
    elif water_r >= 5.0:
        reasons.append(f"Moderate surface water presence ({water_r:.1f}%, MNDWI {m.mndwi:.2f}); hydrological score {water}/100")
    else:
        reasons.append(f"Low surface water share ({water_r:.1f}%, MNDWI {m.mndwi:.2f}); hydrological score {water}/100")

    heat_note = (
        f"UHI anomaly {m.lst_anomaly_c:+.1f} °C vs rural buffer"
        if m.rural_lst_c is not None
        else f"LST {m.lst_c:.1f} °C"
    )
    if veg < 55 or tree_r < 12.0:
        reasons.append(f"Sparse tree canopy ({tree_r:.1f}% cover, NDVI {m.ndvi:.2f}) with {heat_note}")
    else:
        reasons.append(f"Biome-aligned vegetation ({tree_r:.1f}% cover, NDVI {m.ndvi:.2f}, {heat_note})")

    if m.pm25 > 0:
        cpcb_txt = f" · India CPCB {m.india_cpcb_naqi:.0f}" if m.india_cpcb_naqi > 0 else ""
        eu_txt = f" · EU EAQI {m.european_aqi:.0f}" if m.european_aqi > 0 else ""
        who_txt = f" ({m.who_2021_annual_ratio:.1f}x WHO 5 µg/m³)" if m.who_2021_annual_ratio > 0 else ""
        reasons.append(
            f"PM2.5 {m.pm25:.1f} µg/m³{who_txt} · 24h-equiv US EPA {m.us_epa_aqi or m.aqi:.0f}{cpcb_txt}{eu_txt} · S5P NO2 {m.no2_umol_m2:.1f} µmol/m²"
        )
    elif pollution < 62 or m.no2_umol_m2 > 90.0:
        reasons.append(f"Elevated Sentinel-5P NO2 ({m.no2_umol_m2:.1f} µmol/m², aerosol {m.aerosol_index:.2f})")

    return reasons[:4]


model_suite = EnvironmentalModelSuite()
