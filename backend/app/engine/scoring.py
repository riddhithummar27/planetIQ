"""Environmental Health Index (EHI), RED/YELLOW/GREEN classifier, and Environmental Priority Index (EPI)."""
from dataclasses import dataclass
from typing import Literal
from app.engine.config_science import EHIThresholds, EHIWeights
from app.engine.normalisation import clamp_0_100

ClassificationLabel = Literal["RED", "YELLOW", "GREEN"]


@dataclass
class EHIResult:
    """Complete EHI result with missing-data-aware weight renormalization and explainability."""

    ehi: float | None
    classification: ClassificationLabel | Literal["INSUFFICIENT_DATA"]
    classification_meaning: str
    component_scores: dict[str, float | None]
    configured_weights: dict[str, float]
    effective_weights: dict[str, float]
    missing_indicators: list[str]
    confidence_pct: float
    top_contributors: list[str]
    formula_note: str


@dataclass
class PriorityResult:
    """Separate Environmental Priority Index (EPI) identifying areas needing investigation."""

    priority_index: float
    priority_tier: Literal["CRITICAL", "HIGH", "MODERATE", "LOW"]
    stress_component: float
    deterioration_component: float
    exposure_component: float
    sensitivity_hotspot_component: float
    uncertainty_component: float
    explanation: list[str]


def classify_ehi(ehi: float | None, thresholds: EHIThresholds | None = None) -> tuple[ClassificationLabel | Literal["INSUFFICIENT_DATA"], str]:
    """Classify EHI using configurable PlanetIQ prototype thresholds: RED 0-39, YELLOW 40-69, GREEN 70-100."""
    if ehi is None:
        return "INSUFFICIENT_DATA", "No valid component indicators available to compute EHI."
    t = thresholds or EHIThresholds()
    if ehi <= t.red_max:
        return "RED", "High environmental stress. Requires investigation and priority attention."
    if ehi <= t.yellow_max:
        return "YELLOW", "Moderate environmental stress. Requires monitoring and improvement."
    return "GREEN", "Relatively healthy environmental condition. Protect and maintain."


def compute_ehi(
    *,
    vegetation_score: float | None,
    water_score: float | None,
    air_score: float | None,
    climate_score: float | None,
    landuse_score: float | None,
    weights: EHIWeights | None = None,
    thresholds: EHIThresholds | None = None,
    base_data_confidence_pct: float = 100.0,
) -> EHIResult:
    """
    Compute weighted EHI:
        EHI = 0.25*V + 0.20*W + 0.25*A + 0.20*C + 0.10*L
    If any indicator is None:
      - Do not invent a value or treat missing data as healthy.
      - Recalculate over available indicators using renormalized weights.
      - Report missing_indicators and reduced confidence.
    """
    w = weights or EHIWeights()
    configured = {
        "vegetation": float(w.vegetation),
        "water": float(w.water),
        "air": float(w.air),
        "climate": float(w.climate),
        "landuse": float(w.landuse),
    }
    raw_scores: dict[str, float | None] = {
        "vegetation": vegetation_score,
        "water": water_score,
        "air": air_score,
        "climate": climate_score,
        "landuse": landuse_score,
    }

    available_keys = [k for k, v in raw_scores.items() if v is not None]
    missing_keys = [k for k, v in raw_scores.items() if v is None]

    total_configured_weight = sum(configured.values()) or 1.0
    available_weight_sum = sum(configured[k] for k in available_keys)

    if not available_keys or available_weight_sum <= 0.0:
        cls, meaning = classify_ehi(None, thresholds)
        return EHIResult(
            ehi=None,
            classification=cls,
            classification_meaning=meaning,
            component_scores=raw_scores,
            configured_weights=configured,
            effective_weights={k: 0.0 for k in configured},
            missing_indicators=missing_keys,
            confidence_pct=0.0,
            top_contributors=["No valid component scores available; EHI cannot be computed."],
            formula_note="Proposed PlanetIQ prototype weights; insufficient valid indicators.",
        )

    effective_weights = {
        k: round((configured[k] / available_weight_sum) if k in available_keys else 0.0, 4)
        for k in configured
    }
    weighted_sum = sum(float(raw_scores[k]) * (configured[k] / available_weight_sum) for k in available_keys)
    ehi_val = round(clamp_0_100(weighted_sum), 2)

    coverage_ratio = available_weight_sum / total_configured_weight
    confidence = round(clamp_0_100(base_data_confidence_pct * coverage_ratio), 1)

    cls, meaning = classify_ehi(ehi_val, thresholds)

    # Identify positive vs negative drivers sorted by deviation from neutral 60 weighted by effective weight
    impacts = []
    labels = {
        "vegetation": "Vegetation (V)",
        "water": "Water (W)",
        "air": "Air Quality (A)",
        "climate": "Climate & Heat (C)",
        "landuse": "Land Use (L)",
    }
    for k in available_keys:
        val = float(raw_scores[k])
        ew = effective_weights[k]
        signed_impact = (val - 60.0) * ew
        impacts.append((signed_impact, k, val, ew))
    impacts.sort(key=lambda item: abs(item[0]), reverse=True)

    contributors: list[str] = []
    for signed_impact, k, val, ew in impacts:
        direction = "supports health" if val >= 65.0 else ("moderate pressure" if val >= 40.0 else "major stress driver")
        contributors.append(f"{labels[k]}: {val:.1f}/100 (effective weight {ew*100:.1f}%, {direction})")
    if missing_keys:
        contributors.append(
            f"Missing indicators excluded (not imputed as healthy): {', '.join(missing_keys)}; confidence reduced to {confidence:.1f}%."
        )

    return EHIResult(
        ehi=ehi_val,
        classification=cls,
        classification_meaning=meaning,
        component_scores={k: (round(float(v), 2) if v is not None else None) for k, v in raw_scores.items()},
        configured_weights=configured,
        effective_weights=effective_weights,
        missing_indicators=missing_keys,
        confidence_pct=confidence,
        top_contributors=contributors,
        formula_note=(
            "EHI = 0.25*V + 0.20*W + 0.25*A + 0.20*C + 0.10*L "
            "(proposed configurable PlanetIQ prototype weights & thresholds, renormalized across available indicators)."
        ),
    )


def compute_priority_index(
    *,
    ehi_result: EHIResult,
    historical_ehi_change: float | None = None,
    vegetation_loss_pct: float | None = None,
    water_loss_pct: float | None = None,
    built_up_ratio_pct: float | None = None,
    population_exposure_proxy: float | None = None,
) -> PriorityResult:
    """
    Separate Environmental Priority Index (0-100, higher = higher investigation priority).
    Can flag an otherwise GREEN overall EHI if a critical local air/water hotspot or rapid loss exists.
    """
    ehi_val = ehi_result.ehi if ehi_result.ehi is not None else 45.0
    stress_comp = clamp_0_100(100.0 - ehi_val)

    # Rate of deterioration (positive losses or negative EHI delta increase priority)
    decline_signals = []
    if historical_ehi_change is not None:
        decline_signals.append(clamp_0_100(max(0.0, -historical_ehi_change) * 4.5))
    if vegetation_loss_pct is not None:
        decline_signals.append(clamp_0_100(max(0.0, vegetation_loss_pct) * 2.5))
    if water_loss_pct is not None:
        decline_signals.append(clamp_0_100(max(0.0, water_loss_pct) * 2.5))
    deterioration_comp = round(max(decline_signals), 2) if decline_signals else 20.0

    # Population / urban exposure proxy
    if population_exposure_proxy is not None:
        exposure_comp = round(clamp_0_100(population_exposure_proxy), 2)
    elif built_up_ratio_pct is not None:
        exposure_comp = round(clamp_0_100(built_up_ratio_pct * 1.05), 2)
    else:
        exposure_comp = 35.0

    # Localized critical hotspot sensitivity even when overall EHI is healthy
    valid_scores = [v for v in ehi_result.component_scores.values() if v is not None]
    min_component = min(valid_scores) if valid_scores else 50.0
    localized_hotspot = clamp_0_100((65.0 - min_component) * 1.85)

    # Uncertainty penalty: very low data confidence warrants targeted inspection
    uncertainty_comp = clamp_0_100(100.0 - ehi_result.confidence_pct)

    weighted_priority = (
        0.30 * stress_comp
        + 0.28 * localized_hotspot
        + 0.22 * deterioration_comp
        + 0.14 * exposure_comp
        + 0.06 * uncertainty_comp
    )
    # Escalate investigation priority if any single indicator indicates severe localized stress (<30/100)
    hotspot_floor = (0.56 * localized_hotspot + 0.20 * exposure_comp) if min_component < 30.0 else 0.0
    priority = round(clamp_0_100(max(weighted_priority, hotspot_floor)), 2)

    if priority >= 72.0:
        tier: Literal["CRITICAL", "HIGH", "MODERATE", "LOW"] = "CRITICAL"
    elif priority >= 54.0:
        tier = "HIGH"
    elif priority >= 35.0:
        tier = "MODERATE"
    else:
        tier = "LOW"

    reasons = [
        f"Overall stress contribution (100 - EHI): {stress_comp:.1f}/100",
        f"Worst single-component hotspot penalty (min indicator {min_component:.1f}/100): {localized_hotspot:.1f}/100",
        f"Deterioration trend signal: {deterioration_comp:.1f}/100",
        f"Exposure proxy: {exposure_comp:.1f}/100 | Confidence deficit: {uncertainty_comp:.1f}/100",
    ]
    return PriorityResult(
        priority_index=priority,
        priority_tier=tier,
        stress_component=round(stress_comp, 2),
        deterioration_component=deterioration_comp,
        exposure_component=exposure_comp,
        sensitivity_hotspot_component=round(localized_hotspot, 2),
        uncertainty_component=round(uncertainty_comp, 2),
        explanation=reasons,
    )
