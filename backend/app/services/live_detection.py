"""Near-real-time satellite anomaly and change-detection logic."""
from datetime import datetime, timezone
from shapely.geometry import mapping
from app.schemas import (
    AlertItem,
    LiveDeltaSummary,
    LiveDetectionResponse,
    LiveHotspotCollection,
    LiveHotspotFeature,
    LiveHotspotProperties,
    SatellitePassInfo,
    SpectralMetrics,
    StressLevel,
)


def _pct_delta(recent: float, baseline: float, floor: float = 0.05) -> float:
    return round(((recent - baseline) / max(abs(baseline), floor)) * 100.0, 1)


def _classify_zone_anomaly(
    recent: SpectralMetrics,
    baseline: SpectralMetrics,
) -> tuple[StressLevel, str, float, float, float, float, list[str]]:
    ndvi_delta = _pct_delta(recent.ndvi, baseline.ndvi, floor=0.08)
    mndwi_delta = _pct_delta(recent.mndwi, baseline.mndwi, floor=0.08)
    lst_delta = round(recent.lst_c - baseline.lst_c, 2)
    no2_delta = _pct_delta(recent.no2_umol_m2, baseline.no2_umol_m2, floor=15.0)

    signals: list[str] = []
    severity_points = 0

    if ndvi_delta <= -8.0:
        signals.append(f"Rapid vegetation drop ({ndvi_delta:+.1f}% NDVI)")
        severity_points += 2 if ndvi_delta <= -15.0 else 1
    if mndwi_delta <= -10.0 and baseline.mndwi > -0.15:
        signals.append(f"Water extent decline ({mndwi_delta:+.1f}% MNDWI)")
        severity_points += 2 if mndwi_delta <= -20.0 else 1
    if lst_delta >= 2.0:
        signals.append(f"Thermal heat spike ({lst_delta:+.1f} °C LST)")
        severity_points += 2 if lst_delta >= 3.5 else 1
    if no2_delta >= 12.0 or recent.no2_umol_m2 >= 125.0:
        label_prefix = "NO2 surge" if no2_delta >= 12.0 else "Elevated NO2"
        signals.append(f"{label_prefix} ({no2_delta:+.1f}% · {recent.no2_umol_m2:.1f} µmol/m²)")
        severity_points += 2 if (no2_delta >= 22.0 or recent.no2_umol_m2 >= 145.0) else 1
    if recent.aerosol_index - baseline.aerosol_index >= 0.45:
        signals.append(f"Aerosol plume rise (+{recent.aerosol_index - baseline.aerosol_index:.2f} AI)")
        severity_points += 1

    if not signals:
        signals.append("Indicators within seasonal baseline")

    if severity_points >= 3:
        return "red", "Active anomaly detected", ndvi_delta, mndwi_delta, lst_delta, no2_delta, signals
    if severity_points >= 1:
        return "yellow", "Watch · Moderate shift", ndvi_delta, mndwi_delta, lst_delta, no2_delta, signals
    return "green", "Normal · Stable", ndvi_delta, mndwi_delta, lst_delta, no2_delta, signals


def build_live_detection_report(
    *,
    location_name: str,
    lat: float,
    lon: float,
    window_days: int,
    grid_gdf: object,
    recent_zones: list[SpectralMetrics],
    baseline_zones: list[SpectralMetrics],
    passes: list[SatellitePassInfo],
) -> LiveDetectionResponse:
    """Assemble GeoJSON hotspots, delta summary, and real-time alerts from GEE windows."""
    scanned_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    features: list[LiveHotspotFeature] = []

    red_count = yellow_count = 0
    for idx, row in grid_gdf.iterrows():  # type: ignore[attr-defined]
        r_m = recent_zones[int(idx)]
        b_m = baseline_zones[int(idx)]
        level, label, ndvi_d, mndwi_d, lst_d, no2_d, signals = _classify_zone_anomaly(r_m, b_m)
        if level == "red":
            red_count += 1
        elif level == "yellow":
            yellow_count += 1
        features.append(
            LiveHotspotFeature(
                geometry=mapping(row.geometry),
                properties=LiveHotspotProperties(
                    zone_name=str(row["zone_name"]),
                    area_sq_km=float(row["area_sq_km"]),
                    anomaly_level=level,
                    anomaly_label=label,
                    ndvi_delta_pct=ndvi_d,
                    mndwi_delta_pct=mndwi_d,
                    lst_delta_c=lst_d,
                    no2_delta_pct=no2_d,
                    signals=signals,
                ),
            )
        )

    central_idx = 4 if len(recent_zones) > 4 else 0
    cr = recent_zones[central_idx]
    cb = baseline_zones[central_idx]

    deltas = LiveDeltaSummary(
        ndvi_recent=cr.ndvi,
        ndvi_baseline=cb.ndvi,
        ndvi_delta_pct=_pct_delta(cr.ndvi, cb.ndvi, floor=0.08),
        mndwi_recent=cr.mndwi,
        mndwi_baseline=cb.mndwi,
        mndwi_delta_pct=_pct_delta(cr.mndwi, cb.mndwi, floor=0.08),
        lst_recent_c=cr.lst_c,
        lst_baseline_c=cb.lst_c,
        lst_delta_c=round(cr.lst_c - cb.lst_c, 2),
        no2_recent=cr.no2_umol_m2,
        no2_baseline=cb.no2_umol_m2,
        no2_delta_pct=_pct_delta(cr.no2_umol_m2, cb.no2_umol_m2, floor=15.0),
        aerosol_recent=cr.aerosol_index,
        aerosol_baseline=cb.aerosol_index,
    )

    alerts: list[AlertItem] = []
    if deltas.ndvi_delta_pct <= -8.0:
        alerts.append(
            AlertItem(
                category="Vegetation",
                severity="High" if deltas.ndvi_delta_pct <= -15.0 else "Moderate",
                title="Live vegetation loss detected",
                place=location_name,
                observed_date=passes[0].latest_acquisition,
                description=f"Recent {window_days}d NDVI ({deltas.ndvi_recent:.3f}) dropped {deltas.ndvi_delta_pct:+.1f}% vs prior-year window ({deltas.ndvi_baseline:.3f}).",
                delta_pct=deltas.ndvi_delta_pct,
            )
        )
    if deltas.lst_delta_c >= 2.0:
        alerts.append(
            AlertItem(
                category="Vegetation",
                severity="High" if deltas.lst_delta_c >= 3.5 else "Moderate",
                title="Live surface thermal anomaly",
                place=location_name,
                observed_date=passes[2].latest_acquisition,
                description=f"Landsat LST reached {deltas.lst_recent_c:.1f} °C ({deltas.lst_delta_c:+.1f} °C above seasonal baseline).",
                delta_pct=round((deltas.lst_delta_c / max(deltas.lst_baseline_c, 1.0)) * 100.0, 1),
            )
        )
    if deltas.mndwi_delta_pct <= -10.0:
        alerts.append(
            AlertItem(
                category="Water",
                severity="High" if deltas.mndwi_delta_pct <= -20.0 else "Moderate",
                title="Live surface water shrinkage signal",
                place=location_name,
                observed_date=passes[0].latest_acquisition,
                description=f"Recent {window_days}d MNDWI ({deltas.mndwi_recent:.3f}) fell {deltas.mndwi_delta_pct:+.1f}% vs baseline.",
                delta_pct=deltas.mndwi_delta_pct,
            )
        )
    if deltas.no2_delta_pct >= 12.0 or deltas.no2_recent >= 120.0:
        alerts.append(
            AlertItem(
                category="Air",
                severity="High" if (deltas.no2_delta_pct >= 22.0 or deltas.no2_recent >= 145.0) else "Moderate",
                title="Live Sentinel-5P NO2 elevation",
                place=location_name,
                observed_date=passes[1].latest_acquisition,
                description=f"TROPOMI NRTI NO2 is {deltas.no2_recent:.1f} µmol/m² ({deltas.no2_delta_pct:+.1f}% vs baseline).",
                delta_pct=deltas.no2_delta_pct,
            )
        )
    if not alerts:
        alerts.append(
            AlertItem(
                category="Air",
                severity="Informational",
                title="Live scan completed — no acute anomaly",
                place=location_name,
                observed_date=scanned_at,
                description=f"Latest {window_days}-day satellite passes match seasonal baseline across {location_name}.",
                delta_pct=0.0,
            )
        )

    if red_count >= 2:
        overall_status: StressLevel = "red"
        overall_label = f"{red_count} high-anomaly zones detected"
    elif red_count == 1 or yellow_count >= 2:
        overall_status = "yellow"
        overall_label = f"{red_count + yellow_count} zones under active watch"
    else:
        overall_status = "green"
        overall_label = "No acute change anomalies"

    return LiveDetectionResponse(
        location_name=location_name,
        lat=lat,
        lon=lon,
        scanned_at=scanned_at,
        window_days=window_days,
        overall_status=overall_status,
        overall_label=overall_label,
        passes=passes,
        deltas=deltas,
        hotspots=LiveHotspotCollection(features=features),
        alerts=alerts,
    )
