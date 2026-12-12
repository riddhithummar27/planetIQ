"""Random Forest, XGBoost baseline & Annualized Trend/Intervention Sensitivity environmental models."""
from pathlib import Path
import json
import math
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBRegressor
from app.config import settings
from app.schemas import (
    ComponentScores,
    ForecastMetricDelta,
    HistoricalPoint,
    SpectralMetrics,
    StressLevel,
)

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


def compute_pollution_burden_pct(m: SpectralMetrics) -> float:
    """Compute a 0-100% air pollution burden combining ground PM2.5/AQI + Sentinel-5P gases."""
    pm25_norm = min(100.0, (max(0.0, m.pm25) / 75.0) * 100.0) if m.pm25 > 0 else 0.0
    aqi_norm = _epa_aqi_burden(m.us_epa_aqi or m.aqi) if (m.us_epa_aqi or m.aqi) > 0 else 0.0
    no2_norm = min(100.0, (max(0.0, m.no2_umol_m2) / 180.0) * 100.0)
    so2_norm = min(100.0, (max(0.0, m.so2_umol_m2) / 250.0) * 100.0)
    aer_norm = min(100.0, max(0.0, m.aerosol_index + 0.5) / 2.5 * 100.0)

    if m.pm25 > 0 or (m.us_epa_aqi or m.aqi) > 0:
        burden = 0.32 * pm25_norm + 0.32 * aqi_norm + 0.22 * no2_norm + 0.07 * so2_norm + 0.07 * aer_norm
    else:
        burden = 0.58 * no2_norm + 0.22 * so2_norm + 0.20 * aer_norm
    return round(max(2.0, min(98.0, burden)), 1)


def compute_component_scores(m: SpectralMetrics) -> tuple[int, int, int]:
    """Derive Water, Tree/Vegetation, and Clean-Air scores (0-100) from real ratios + indices."""
    # Water score: calibrate 10m Dynamic World open water fraction smoothly so coastal/lakeside parks aren't penalized by tree NDWI
    water_from_spectral = 52.0 + max(m.ndwi, m.mndwi) * 75.0
    if m.water_ratio_pct >= 2.0:
        water_from_cover = min(98.0, 30.0 + 68.0 * (1.0 - math.exp(-0.10 * m.water_ratio_pct)))
        spec_floor = max(water_from_spectral, 50.0) if m.water_ratio_pct >= 12.0 else water_from_spectral
        water_score = _clamp_score(0.75 * water_from_cover + 0.25 * spec_floor)
    elif m.water_ratio_pct > 0.0:
        water_from_cover = min(98.0, 35.0 + m.water_ratio_pct * 4.0)
        canopy_moisture = 24.0 + m.tree_ratio_pct * 0.50 if (m.tree_ratio_pct >= 25.0 or m.ndvi >= 0.40) else 0.0
        base_water = max(0.45 * water_from_cover + 0.55 * water_from_spectral - max(0.0, m.lst_c - 33.0) * 0.6, canopy_moisture)
        water_score = _clamp_score(base_water)
    else:
        canopy_moisture = 24.0 + m.tree_ratio_pct * 0.50 if (m.tree_ratio_pct >= 25.0 or m.ndvi >= 0.40) else 0.0
        raw_dry_water = water_from_spectral - max(0.0, m.lst_c - 33.0) * 1.1
        water_score = _clamp_score(max(raw_dry_water, canopy_moisture))

    # Vegetation score: blend Sentinel-2 NDVI/EVI greenness with 10m tree cover without crushing leaf-off/street trees
    veg_from_spectral = 22.0 + (0.65 * m.ndvi + 0.35 * m.evi) * 110.0
    if m.tree_ratio_pct > 0.0 or m.built_ratio_pct > 0.0:
        veg_from_cover = max(14.0, 22.0 + m.tree_ratio_pct * 1.15 + max(0.0, (m.ndvi - 0.15) * 40.0) - m.built_ratio_pct * 0.06)
        vegetation_score = _clamp_score(0.45 * veg_from_cover + 0.55 * veg_from_spectral)
    else:
        vegetation_score = _clamp_score(veg_from_spectral - m.urban_fraction * 14.0)

    # Clean air score is inverse of combined ground + Sentinel-5P pollution burden
    burden = compute_pollution_burden_pct(m)
    pollution_score = _clamp_score(100.0 - burden)
    if m.water_ratio_pct >= 65.0:
        # Open-water / coastal cells cannot host terrestrial tree canopy; normalize riparian/aquatic buffer score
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

    def evaluate(self, metrics: SpectralMetrics) -> tuple[ComponentScores, list[str]]:
        """Evaluate transparent component sub-scores, exact composite Health Score, and RED/YELLOW/GREEN class."""
        assert self.rf_scorer is not None and self.rf_classifier is not None
        water_score, vegetation_score, pollution_score = compute_component_scores(metrics)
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
    ) -> list[ForecastMetricDelta]:
        """Generate anchored, monotonic 2, 5, and 10-year sensitivity projections."""
        results: list[ForecastMetricDelta] = []
        prev_no_action = baseline.health_score
        prev_interv = baseline.health_score

        for horizon in (2, 5, 10):
            # 1. No-action scenario: non-linear saturating stress & strictly monotonic non-increasing health
            veg_no = round(-max(0.8, (1.0 - math.exp(-0.115 * horizon)) * (12.0 + metrics.urban_fraction * 12.0)), 1)
            water_no = round(-max(0.4, (1.0 - math.exp(-0.110 * horizon)) * (6.5 + max(0.0, metrics.lst_c - 28.0) * 0.9)), 1)
            air_no = round(max(1.2, (1.0 - math.exp(-0.120 * horizon)) * (14.0 + metrics.urban_fraction * 10.5)), 1)
            lst_no = round((1.0 - math.exp(-0.095 * horizon)) * (1.8 + metrics.urban_fraction * 1.1), 2)

            p_water_no = max(5, min(baseline.water_score, round(baseline.water_score * (1.0 + water_no / 100.0))))
            p_veg_no = max(5, min(baseline.vegetation_score, round(baseline.vegetation_score * (1.0 + veg_no / 100.0))))
            p_pol_no = max(5, min(baseline.pollution_score, round(baseline.pollution_score * (1.0 - air_no / 100.0))))
            raw_no = compute_overall_health_score(p_water_no, p_veg_no, p_pol_no)
            p_health_no = max(5, min(prev_no_action - 1 if prev_no_action > 5 else 5, raw_no))
            prev_no_action = p_health_no

            results.append(
                ForecastMetricDelta(
                    horizon_years=horizon,
                    scenario="no_action",
                    projected_health_score=p_health_no,
                    projected_water_score=p_water_no,
                    projected_vegetation_score=p_veg_no,
                    projected_pollution_score=p_pol_no,
                    vegetation_change_pct=veg_no,
                    water_change_pct=water_no,
                    pollution_change_pct=air_no,
                    lst_change_c=lst_no,
                    model_used="Annualized Trend & Intervention Sensitivity Model",
                )
            )

            # 2. Sustainable intervention scenario: anchored strictly above or equal to baseline & previous horizon
            policy_scale = 1.0 + (policy_momentum_score / 250.0)
            veg_in = round(max(1.4, (1.0 - math.exp(-0.135 * horizon)) * (14.0 + (1.0 - max(0.0, metrics.ndvi)) * 11.0) * policy_scale), 1)
            water_in = round(max(0.7, (1.0 - math.exp(-0.130 * horizon)) * 6.8 * policy_scale), 1)
            air_in = round(-max(1.2, (1.0 - math.exp(-0.145 * horizon)) * (16.0 + (100 - baseline.pollution_score) * 0.35) * policy_scale), 1)
            lst_in = round(-(1.0 - math.exp(-0.120 * horizon)) * 1.75 * policy_scale, 2)

            p_water_in = min(98, max(baseline.water_score, round(baseline.water_score + (100 - baseline.water_score) * (water_in / 35.0))))
            p_veg_in = min(98, max(baseline.vegetation_score, round(baseline.vegetation_score + (100 - baseline.vegetation_score) * (veg_in / 45.0))))
            p_pol_in = min(98, max(baseline.pollution_score, round(baseline.pollution_score + (100 - baseline.pollution_score) * (abs(air_in) / 55.0))))
            raw_in = compute_overall_health_score(p_water_in, p_veg_in, p_pol_in)
            p_health_in = min(98, max(prev_interv + (1 if prev_interv < 98 else 0), raw_in))
            prev_interv = p_health_in

            results.append(
                ForecastMetricDelta(
                    horizon_years=horizon,
                    scenario="sustainable_intervention",
                    projected_health_score=p_health_in,
                    projected_water_score=p_water_in,
                    projected_vegetation_score=p_veg_in,
                    projected_pollution_score=p_pol_in,
                    vegetation_change_pct=veg_in,
                    water_change_pct=water_in,
                    pollution_change_pct=air_in,
                    lst_change_c=lst_in,
                    model_used="Annualized Trend & Intervention Sensitivity Model",
                )
            )
        return results


def _build_reasons(m: SpectralMetrics, water: int, veg: int, pollution: int) -> list[str]:
    reasons: list[str] = []
    tree_r, water_r, built_r, other_r = reconcile_land_cover_ratios(
        m.tree_ratio_pct, m.water_ratio_pct, m.built_ratio_pct
    )
    reasons.append(
        f"10m land ratios: {tree_r:.1f}% tree · {built_r:.1f}% built · {water_r:.1f}% water · {other_r:.1f}% other (crops/bare/grass)"
    )

    if water_r >= 15.0:
        reasons.append(f"Significant surface water presence ({water_r:.1f}%, MNDWI {m.mndwi:.2f})")
    elif water_r >= 5.0:
        reasons.append(f"Moderate surface water presence ({water_r:.1f}%, MNDWI {m.mndwi:.2f})")
    else:
        reasons.append(f"Low surface water share ({water_r:.1f}%, MNDWI {m.mndwi:.2f})")

    if veg < 55 or tree_r < 12.0:
        reasons.append(f"Sparse tree canopy ({tree_r:.1f}% cover, NDVI {m.ndvi:.2f}) elevates urban heat ({m.lst_c:.1f} °C)")
    else:
        reasons.append(f"Healthy tree canopy ({tree_r:.1f}% cover, NDVI {m.ndvi:.2f}) moderates surface heat")

    if m.pm25 > 0:
        cpcb_txt = f" · India CPCB {m.india_cpcb_naqi:.0f}" if m.india_cpcb_naqi > 0 else ""
        eu_txt = f" · EU EAQI {m.european_aqi:.0f}" if m.european_aqi > 0 else ""
        reasons.append(
            f"Air burden {m.air_pollution_ratio_pct:.0f}% (PM2.5 {m.pm25:.1f} µg/m³ · US EPA AQI {m.us_epa_aqi or m.aqi:.0f}{cpcb_txt}{eu_txt} · NO2 {m.no2_umol_m2:.1f} µmol/m²)"
        )
    elif pollution < 62 or m.no2_umol_m2 > 90.0:
        reasons.append(f"Elevated Sentinel-5P NO2 ({m.no2_umol_m2:.1f} µmol/m², aerosol {m.aerosol_index:.2f})")

    return reasons[:4]


model_suite = EnvironmentalModelSuite()
