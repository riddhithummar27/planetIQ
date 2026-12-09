"""AI environmental recommendation and change-detection alert engine."""
from app.schemas import (
    AlertItem,
    ComponentScores,
    HistoricalPoint,
    RecommendationItem,
    SpectralMetrics,
)


def generate_recommendations(
    place: str,
    metrics: SpectralMetrics,
    scores: ComponentScores,
) -> list[RecommendationItem]:
    """Produce tailored water, vegetation, and air recommendations from satellite indicators."""
    recs: list[RecommendationItem] = []

    if scores.vegetation_score < 68 or metrics.lst_c >= 32.0:
        recs.append(
            RecommendationItem(
                category="Vegetation",
                priority="HIGH" if scores.vegetation_score < 55 else "MEDIUM",
                title=f"Expand native urban tree canopy in {place}",
                reason=(
                    f"NDVI is {metrics.ndvi:.2f} with Landsat surface temperature at {metrics.lst_c:.1f} °C, "
                    "indicating thermal exposure and fragmented green cover."
                ),
                action="Prioritise native shade trees along arterial streets, schools, and bare parcels.",
                intended_benefit="Lower land surface temperatures and restore continuous vegetation corridors.",
            )
        )
    else:
        recs.append(
            RecommendationItem(
                category="Vegetation",
                priority="LOW",
                title=f"Protect existing green corridors in {place}",
                reason=f"Vegetation index remains strong (NDVI {metrics.ndvi:.2f}, EVI {metrics.evi:.2f}).",
                action="Enforce green-buffer zoning and monitor perimeter land-cover conversion.",
                intended_benefit="Preserve biodiversity and urban cooling capacity.",
            )
        )

    if scores.water_score < 65 or metrics.mndwi < -0.10:
        recs.append(
            RecommendationItem(
                category="Water",
                priority="HIGH" if scores.water_score < 50 else "MEDIUM",
                title="Strengthen water conservation and catchment recharge",
                reason=f"Surface water indices (NDWI {metrics.ndwi:.2f}, MNDWI {metrics.mndwi:.2f}) show limited moisture retention.",
                action="Implement rainwater harvesting, permeable paving, and buffer protection around local water bodies.",
                intended_benefit="Reduce runoff stress and stabilise seasonal water availability.",
            )
        )
    else:
        recs.append(
            RecommendationItem(
                category="Water",
                priority="MEDIUM",
                title="Monitor seasonal shoreline and water-body extent",
                reason=f"Surface water signal (MNDWI {metrics.mndwi:.2f}) indicates active local water bodies.",
                action="Track post-monsoon and dry-season Sentinel-2 water masks for encroachment.",
                intended_benefit="Detect early water-body shrinkage before irreversible loss.",
            )
        )

    recs.append(
        RecommendationItem(
            category="Air",
            priority="HIGH" if scores.pollution_score < 58 else "MEDIUM",
            title="Target corridor-level emission and dust controls",
            reason=(
                f"Sentinel-5P shows NO2 at {metrics.no2_umol_m2:.1f} µmol/m², CO at {metrics.co_mmol_m2:.1f} mmol/m², "
                f"and aerosol index {metrics.aerosol_index:.2f}."
            ),
            action="Expand clean-transit buffers, vegetative dust barriers, and local air-sensor calibration.",
            intended_benefit="Reduce nitrogen dioxide and particulate accumulation in dense corridors.",
        )
    )

    priority_order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    return sorted(recs, key=lambda r: priority_order[r.priority])


def detect_alerts(
    place: str,
    metrics: SpectralMetrics,
    scores: ComponentScores,
    history: list[HistoricalPoint],
) -> list[AlertItem]:
    """Detect vegetation loss, water shrinkage, and elevated atmospheric pollution across years."""
    alerts: list[AlertItem] = []
    if len(history) >= 2:
        first, latest = history[0], history[-1]
        ndvi_delta = ((latest.ndvi - first.ndvi) / max(abs(first.ndvi), 0.05)) * 100.0
        water_delta = ((latest.mndwi - first.mndwi) / max(abs(first.mndwi), 0.05)) * 100.0
        no2_delta = ((latest.no2_umol_m2 - first.no2_umol_m2) / max(first.no2_umol_m2, 1.0)) * 100.0

        if ndvi_delta < -5.0 or scores.vegetation_score < 55:
            alerts.append(
                AlertItem(
                    category="Vegetation",
                    severity="High" if ndvi_delta < -10.0 or scores.vegetation_score < 48 else "Moderate",
                    title="Vegetation cover decline detected",
                    place=place,
                    observed_date=f"{latest.year} Composite",
                    description=f"NDVI shifted from {first.ndvi:.2f} ({first.year}) to {latest.ndvi:.2f} ({latest.year}).",
                    delta_pct=round(ndvi_delta, 1),
                )
            )
        if water_delta < -6.0 or scores.water_score < 55:
            alerts.append(
                AlertItem(
                    category="Water",
                    severity="High" if water_delta < -15.0 else "Moderate",
                    title="Surface water stress or shrinkage signal",
                    place=place,
                    observed_date=f"{latest.year} Composite",
                    description=f"MNDWI changed from {first.mndwi:.2f} ({first.year}) to {latest.mndwi:.2f} ({latest.year}).",
                    delta_pct=round(water_delta, 1),
                )
            )
        if no2_delta > 6.0 or metrics.no2_umol_m2 > 95.0:
            alerts.append(
                AlertItem(
                    category="Air",
                    severity="High" if metrics.no2_umol_m2 > 130.0 else "Moderate",
                    title="Elevated atmospheric NO2 indicator",
                    place=place,
                    observed_date=f"{latest.year} TROPOMI",
                    description=f"Sentinel-5P tropospheric NO2 measured {metrics.no2_umol_m2:.1f} µmol/m² ({no2_delta:+.1f}% vs {first.year}).",
                    delta_pct=round(no2_delta, 1),
                )
            )

    if not alerts:
        alerts.append(
            AlertItem(
                category="Air",
                severity="Informational",
                title="Routine satellite baseline observation",
                place=place,
                observed_date=f"{history[-1].year if history else 2025} Composite",
                description="No abrupt multi-year degradation crossed alert thresholds; continue routine monitoring.",
                delta_pct=0.0,
            )
        )
    return alerts
