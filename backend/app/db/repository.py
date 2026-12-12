"""PostgreSQL + PostGIS repository operations for PlanetIQ."""
from geoalchemy2.shape import from_shape, to_shape
from shapely.geometry import Point, mapping
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session
from app.db.models import Alert, EnvironmentalZone, Location, Observation, Recommendation
from app.services.air_quality_service import _epa_category, compute_eu_eaqi, compute_india_cpcb_naqi, compute_us_epa_aqi
from app.services.ml_models import reconcile_land_cover_ratios
from app.schemas import (
    AlertItem,
    AnalysisResponse,
    ComponentScores,
    GeoJSONFeature,
    GeoJSONFeatureCollection,
    HistoricalPoint,
    OsmContext,
    RankingItem,
    RecommendationItem,
    SpectralMetrics,
    ZoneProperties,
)


def _stress_label(level: str) -> str:
    return {
        "green": "Relatively healthy",
        "yellow": "Moderate environmental stress",
        "red": "High environmental stress",
    }.get(level, "Moderate environmental stress")


def find_location_near(db: Session, lat: float, lon: float, radius_deg: float = 0.0015) -> Location | None:
    """Find an already-analyzed location strictly matching (lat, lon) within ~160m using PostGIS ST_DWithin."""
    target = from_shape(Point(lon, lat), srid=4326)
    stmt = (
        select(Location)
        .where(func.ST_DWithin(Location.geom, target, radius_deg))
        .order_by(func.ST_Distance(Location.geom, target))
        .limit(1)
    )
    return db.execute(stmt).scalar_one_or_none()


def get_location_by_name(db: Session, name: str) -> Location | None:
    """Fetch a persisted location by case-insensitive name match."""
    stmt = select(Location).where(func.lower(Location.name) == name.strip().lower()).limit(1)
    return db.execute(stmt).scalar_one_or_none()


def _build_metrics_from_zone(row: EnvironmentalZone) -> SpectralMetrics:
    us_epa = compute_us_epa_aqi(row.pm25, row.pm10) if row.pm25 > 0 else float(row.aqi or 0.0)
    cpcb = compute_india_cpcb_naqi(row.pm25, row.pm10) if row.pm25 > 0 else 0.0
    eu_eaqi = compute_eu_eaqi(row.pm25, row.pm10) if row.pm25 > 0 else 0.0
    tree_r, water_r, built_r, other_r = reconcile_land_cover_ratios(
        row.tree_ratio_pct, row.water_ratio_pct, row.built_ratio_pct
    )
    return SpectralMetrics(
        ndvi=row.ndvi,
        evi=row.evi,
        ndwi=row.ndwi,
        mndwi=row.mndwi,
        lst_c=row.lst_c,
        no2_umol_m2=row.no2_umol_m2,
        so2_umol_m2=row.so2_umol_m2,
        co_mmol_m2=row.co_mmol_m2,
        aerosol_index=row.aerosol_index,
        urban_fraction=row.urban_fraction,
        tree_ratio_pct=tree_r,
        water_ratio_pct=water_r,
        built_ratio_pct=built_r,
        other_ratio_pct=other_r,
        air_pollution_ratio_pct=row.air_pollution_ratio_pct,
        pm25=row.pm25,
        pm10=row.pm10,
        aqi=us_epa,
        us_epa_aqi=us_epa,
        india_cpcb_naqi=cpcb,
        european_aqi=eu_eaqi,
        aqi_category=_epa_category(us_epa),
    )


def _zone_row_to_feature(row: EnvironmentalZone) -> GeoJSONFeature:
    geom = mapping(to_shape(row.geom))
    props = ZoneProperties(
        id=row.id,
        zone_name=row.zone_name,
        area_sq_km=row.area_sq_km,
        health_score=row.health_score,
        stress_level=row.stress_level,  # type: ignore[arg-type]
        stress_label=row.stress_label,
        water_score=row.water_score,
        vegetation_score=row.vegetation_score,
        pollution_score=row.pollution_score,
        metrics=_build_metrics_from_zone(row),
        reasons=list(row.reasons or []),
    )
    return GeoJSONFeature(geometry=geom, properties=props)


def save_location_analysis(
    db: Session,
    *,
    name: str,
    display_name: str,
    country: str,
    lat: float,
    lon: float,
    osm_context: OsmContext,
    analysis_meta: dict | None = None,
    satellite_tile_url: str = "",
    zone_records: list[dict],
    history: list[HistoricalPoint],
    recommendations: list[RecommendationItem],
    alerts: list[AlertItem],
    existing: Location | None = None,
) -> Location:
    """Persist location, PostGIS polygon zones, historical observations, alerts, and recommendations."""
    osm_payload = osm_context.model_dump()
    if analysis_meta:
        osm_payload["analysis_meta"] = analysis_meta
    if existing is not None:
        loc = existing
        loc.name = name
        loc.display_name = display_name
        loc.country = country
        loc.latitude = lat
        loc.longitude = lon
        loc.geom = from_shape(Point(lon, lat), srid=4326)
        loc.osm_context = osm_payload
        loc.satellite_tile_url = satellite_tile_url
        db.execute(delete(EnvironmentalZone).where(EnvironmentalZone.location_id == loc.id))
        db.execute(delete(Observation).where(Observation.location_id == loc.id))
        db.execute(delete(Alert).where(Alert.location_id == loc.id))
        db.execute(delete(Recommendation).where(Recommendation.location_id == loc.id))
        db.flush()
    else:
        loc = Location(
            name=name,
            display_name=display_name,
            country=country,
            latitude=lat,
            longitude=lon,
            geom=from_shape(Point(lon, lat), srid=4326),
            osm_context=osm_payload,
            satellite_tile_url=satellite_tile_url,
        )
        db.add(loc)
        db.flush()

    for zr in zone_records:
        m: SpectralMetrics = zr["metrics"]
        sc: ComponentScores = zr["scores"]
        db.add(
            EnvironmentalZone(
                location_id=loc.id,
                zone_name=zr["zone_name"],
                geom=from_shape(zr["geometry"], srid=4326),
                area_sq_km=zr["area_sq_km"],
                health_score=sc.health_score,
                stress_level=sc.stress_level,
                stress_label=sc.stress_label,
                water_score=sc.water_score,
                vegetation_score=sc.vegetation_score,
                pollution_score=sc.pollution_score,
                ndvi=m.ndvi,
                evi=m.evi,
                ndwi=m.ndwi,
                mndwi=m.mndwi,
                lst_c=m.lst_c,
                no2_umol_m2=m.no2_umol_m2,
                so2_umol_m2=m.so2_umol_m2,
                co_mmol_m2=m.co_mmol_m2,
                aerosol_index=m.aerosol_index,
                urban_fraction=m.urban_fraction,
                tree_ratio_pct=m.tree_ratio_pct,
                water_ratio_pct=m.water_ratio_pct,
                built_ratio_pct=m.built_ratio_pct,
                air_pollution_ratio_pct=m.air_pollution_ratio_pct,
                pm25=m.pm25,
                pm10=m.pm10,
                aqi=m.aqi,
                reasons=zr["reasons"],
            )
        )

    for h in history:
        db.add(
            Observation(
                location_id=loc.id,
                year=h.year,
                ndvi=h.ndvi,
                evi=h.evi,
                ndwi=h.ndwi,
                mndwi=h.mndwi,
                lst_c=h.lst_c,
                no2_umol_m2=h.no2_umol_m2,
                so2_umol_m2=h.so2_umol_m2,
                co_mmol_m2=h.co_mmol_m2,
                aerosol_index=h.aerosol_index,
                urban_fraction=h.urban_fraction,
                tree_ratio_pct=h.tree_ratio_pct,
                water_ratio_pct=h.water_ratio_pct,
                built_ratio_pct=h.built_ratio_pct,
                air_temp_c=h.air_temp_c,
                rainfall_mm=h.rainfall_mm,
                water_score=h.water_score,
                vegetation_score=h.vegetation_score,
                pollution_score=h.pollution_score,
                health_score=h.health_score,
            )
        )

    for a in alerts:
        db.add(
            Alert(
                location_id=loc.id,
                category=a.category,
                severity=a.severity,
                title=a.title,
                description=a.description,
                delta_pct=a.delta_pct,
                observed_date=a.observed_date,
            )
        )

    for r in recommendations:
        db.add(
            Recommendation(
                location_id=loc.id,
                category=r.category,
                priority=r.priority,
                title=r.title,
                reason=r.reason,
                action=r.action,
                intended_benefit=r.intended_benefit,
            )
        )

    db.commit()
    db.refresh(loc)
    return loc


def build_analysis_response(db: Session, loc: Location) -> AnalysisResponse:
    """Assemble full AnalysisResponse from persisted PostGIS records."""
    zones = db.execute(
        select(EnvironmentalZone).where(EnvironmentalZone.location_id == loc.id).order_by(EnvironmentalZone.id)
    ).scalars().all()
    obs_rows = db.execute(
        select(Observation).where(Observation.location_id == loc.id).order_by(Observation.year)
    ).scalars().all()
    alert_rows = db.execute(
        select(Alert).where(Alert.location_id == loc.id).order_by(Alert.id)
    ).scalars().all()
    rec_rows = db.execute(
        select(Recommendation).where(Recommendation.location_id == loc.id).order_by(Recommendation.id)
    ).scalars().all()

    meta = (loc.osm_context or {}).get("analysis_meta") or {}
    if meta.get("schema_version", 0) >= 2 and meta.get("aoi_scores") and meta.get("aoi_metrics"):
        scores = ComponentScores(**meta["aoi_scores"])
        metrics = SpectralMetrics(**meta["aoi_metrics"])
        reasons = list(meta.get("aoi_reasons") or [])
        radius_km = float(meta.get("radius_km") or 1.0)
    else:
        central = next((z for z in zones if "Central" in z.zone_name), zones[0])
        scores = ComponentScores(
            health_score=central.health_score,
            stress_level=central.stress_level,  # type: ignore[arg-type]
            stress_label=central.stress_label,
            water_score=central.water_score,
            vegetation_score=central.vegetation_score,
            pollution_score=central.pollution_score,
        )
        metrics = _build_metrics_from_zone(central)
        reasons = list(central.reasons or [])
        radius_km = 3.0

    history = []
    for o in obs_rows:
        t_r, w_r, b_r, o_r = reconcile_land_cover_ratios(
            o.tree_ratio_pct if o.tree_ratio_pct is not None else 0.0,
            o.water_ratio_pct if o.water_ratio_pct is not None else 0.0,
            o.built_ratio_pct if o.built_ratio_pct is not None else max(2.0, min(96.0, o.urban_fraction * 100.0)),
        )
        history.append(
            HistoricalPoint(
                year=o.year,
                ndvi=o.ndvi,
                evi=o.evi,
                ndwi=o.ndwi,
                mndwi=o.mndwi,
                lst_c=o.lst_c,
                no2_umol_m2=o.no2_umol_m2,
                so2_umol_m2=o.so2_umol_m2,
                co_mmol_m2=o.co_mmol_m2,
                aerosol_index=o.aerosol_index,
                urban_fraction=o.urban_fraction,
                tree_ratio_pct=t_r,
                water_ratio_pct=w_r,
                built_ratio_pct=b_r,
                other_ratio_pct=o_r,
                air_temp_c=o.air_temp_c or 0.0,
                rainfall_mm=o.rainfall_mm or 0.0,
                water_score=o.water_score,
                vegetation_score=o.vegetation_score,
                pollution_score=o.pollution_score,
                health_score=o.health_score,
                is_covid_anomaly=(o.year == 2020),
                methodology_track="consistent_satellite_2020_2026",
            )
        )

    return AnalysisResponse(
        location_id=loc.id,
        name=loc.name,
        display_name=loc.display_name,
        country=loc.country,
        lat=loc.latitude,
        lon=loc.longitude,
        radius_km=radius_km,
        observed_year=history[-1].year if history else 2026,
        scores=scores,
        metrics=metrics,
        reasons=reasons,
        osm_context=OsmContext(**(loc.osm_context or {})),
        zones=GeoJSONFeatureCollection(features=[_zone_row_to_feature(z) for z in zones]),
        history=history,
        recommendations=[
            RecommendationItem(
                category=r.category,  # type: ignore[arg-type]
                priority=r.priority,  # type: ignore[arg-type]
                title=r.title,
                reason=r.reason,
                action=r.action,
                intended_benefit=r.intended_benefit,
            )
            for r in rec_rows
        ],
        alerts=[
            AlertItem(
                category=a.category,  # type: ignore[arg-type]
                severity=a.severity,  # type: ignore[arg-type]
                title=a.title,
                place=loc.name,
                observed_date=a.observed_date,
                description=a.description,
                delta_pct=a.delta_pct,
            )
            for a in alert_rows
        ],
        satellite_tile_url=loc.satellite_tile_url or "",
        provenance=meta.get("provenance") or {},
    )


def list_all_zones_geojson(db: Session, stress_level: str | None = None) -> GeoJSONFeatureCollection:
    """Query PostGIS environmental zones, optionally filtered by stress_level (red/yellow/green)."""
    stmt = select(EnvironmentalZone)
    if stress_level in {"red", "yellow", "green"}:
        stmt = stmt.where(EnvironmentalZone.stress_level == stress_level)
    rows = db.execute(stmt.order_by(EnvironmentalZone.id.desc()).limit(250)).scalars().all()
    return GeoJSONFeatureCollection(features=[_zone_row_to_feature(r) for r in rows])


def list_priority_rankings(db: Session) -> list[RankingItem]:
    """Rank all persisted locations by environmental urgency (lowest health score first)."""
    locations = db.execute(select(Location)).scalars().all()
    items: list[RankingItem] = []
    for loc in locations:
        zones = db.execute(
            select(EnvironmentalZone).where(EnvironmentalZone.location_id == loc.id)
        ).scalars().all()
        if not zones:
            continue
        meta = (loc.osm_context or {}).get("analysis_meta") or {}
        if meta.get("schema_version", 0) >= 2 and meta.get("aoi_scores"):
            sc = meta["aoi_scores"]
            h_score = int(sc["health_score"])
            s_level = str(sc["stress_level"])
            w_score = int(sc["water_score"])
            v_score = int(sc["vegetation_score"])
            p_score = int(sc["pollution_score"])
        else:
            central = next((z for z in zones if "Central" in z.zone_name), zones[0])
            h_score = central.health_score
            s_level = central.stress_level
            w_score = central.water_score
            v_score = central.vegetation_score
            p_score = central.pollution_score
        items.append(
            RankingItem(
                location_id=loc.id,
                name=loc.name,
                display_name=loc.display_name,
                country=loc.country,
                lat=loc.latitude,
                lon=loc.longitude,
                health_score=h_score,
                stress_level=s_level,  # type: ignore[arg-type]
                stress_label=_stress_label(s_level),
                water_score=w_score,
                vegetation_score=v_score,
                pollution_score=p_score,
                priority_rank=0,
            )
        )
    items.sort(key=lambda x: x.health_score)
    for idx, item in enumerate(items, start=1):
        item.priority_rank = idx
    return items


def record_live_alerts(db: Session, lat: float, lon: float, alerts: list[AlertItem]) -> None:
    """Persist detected live alerts onto the matching PostGIS location if already stored."""
    loc = find_location_near(db, lat, lon)
    if loc is None:
        return
    for a in alerts:
        if a.severity == "Informational":
            continue
        db.add(
            Alert(
                location_id=loc.id,
                category=a.category,
                severity=a.severity,
                title=a.title,
                description=a.description,
                delta_pct=a.delta_pct,
                observed_date=a.observed_date,
            )
        )
    db.commit()


def list_recent_alerts(db: Session, limit: int = 25) -> list[AlertItem]:
    """Return newest alerts stored in PostgreSQL across all monitored locations."""
    rows = db.execute(
        select(Alert, Location.name)
        .join(Location, Alert.location_id == Location.id)
        .order_by(Alert.id.desc())
        .limit(limit)
    ).all()
    return [
        AlertItem(
            category=alert.category,  # type: ignore[arg-type]
            severity=alert.severity,  # type: ignore[arg-type]
            title=alert.title,
            place=loc_name,
            observed_date=alert.observed_date,
            description=alert.description,
            delta_pct=alert.delta_pct,
        )
        for alert, loc_name in rows
    ]
