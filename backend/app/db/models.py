"""SQLAlchemy + GeoAlchemy2 PostGIS models for PlanetIQ."""
from datetime import datetime
from geoalchemy2 import Geometry
from sqlalchemy import DateTime, Float, ForeignKey, Integer, JSON, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.db.database import Base


class Location(Base):
    """A searched or clicked geographical location stored with a PostGIS Point."""

    __tablename__ = "locations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False, index=True)
    display_name: Mapped[str] = mapped_column(String(400), nullable=False)
    country: Mapped[str] = mapped_column(String(120), default="")
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    geom: Mapped[object] = mapped_column(Geometry("POINT", srid=4326), nullable=False)
    osm_context: Mapped[dict] = mapped_column(JSON, default=dict)
    satellite_tile_url: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    zones: Mapped[list["EnvironmentalZone"]] = relationship(
        back_populates="location", cascade="all, delete-orphan"
    )
    observations: Mapped[list["Observation"]] = relationship(
        back_populates="location", cascade="all, delete-orphan"
    )
    alerts: Mapped[list["Alert"]] = relationship(
        back_populates="location", cascade="all, delete-orphan"
    )
    recommendations: Mapped[list["Recommendation"]] = relationship(
        back_populates="location", cascade="all, delete-orphan"
    )


class EnvironmentalZone(Base):
    """Red/Yellow/Green environmental stress polygon stored in PostGIS."""

    __tablename__ = "environmental_zones"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    location_id: Mapped[int] = mapped_column(ForeignKey("locations.id", ondelete="CASCADE"), index=True)
    zone_name: Mapped[str] = mapped_column(String(160), nullable=False)
    geom: Mapped[object] = mapped_column(Geometry("POLYGON", srid=4326), nullable=False)
    area_sq_km: Mapped[float] = mapped_column(Float, nullable=False)
    health_score: Mapped[int] = mapped_column(Integer, nullable=False)
    stress_level: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    stress_label: Mapped[str] = mapped_column(String(64), nullable=False)
    water_score: Mapped[int] = mapped_column(Integer, nullable=False)
    vegetation_score: Mapped[int] = mapped_column(Integer, nullable=False)
    pollution_score: Mapped[int] = mapped_column(Integer, nullable=False)
    ndvi: Mapped[float] = mapped_column(Float, nullable=False)
    evi: Mapped[float] = mapped_column(Float, nullable=False)
    ndwi: Mapped[float] = mapped_column(Float, nullable=False)
    mndwi: Mapped[float] = mapped_column(Float, nullable=False)
    lst_c: Mapped[float] = mapped_column(Float, nullable=False)
    no2_umol_m2: Mapped[float] = mapped_column(Float, nullable=False)
    so2_umol_m2: Mapped[float] = mapped_column(Float, nullable=False)
    co_mmol_m2: Mapped[float] = mapped_column(Float, nullable=False)
    aerosol_index: Mapped[float] = mapped_column(Float, nullable=False)
    urban_fraction: Mapped[float] = mapped_column(Float, nullable=False)
    tree_ratio_pct: Mapped[float] = mapped_column(Float, default=0.0)
    water_ratio_pct: Mapped[float] = mapped_column(Float, default=0.0)
    built_ratio_pct: Mapped[float] = mapped_column(Float, default=0.0)
    air_pollution_ratio_pct: Mapped[float] = mapped_column(Float, default=0.0)
    pm25: Mapped[float] = mapped_column(Float, default=0.0)
    pm10: Mapped[float] = mapped_column(Float, default=0.0)
    aqi: Mapped[float] = mapped_column(Float, default=0.0)
    reasons: Mapped[list] = mapped_column(JSON, default=list)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    location: Mapped["Location"] = relationship(back_populates="zones")


class Observation(Base):
    """Annual satellite observation record for historical and ML trend analysis."""

    __tablename__ = "observations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    location_id: Mapped[int] = mapped_column(ForeignKey("locations.id", ondelete="CASCADE"), index=True)
    year: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    ndvi: Mapped[float] = mapped_column(Float, nullable=False)
    evi: Mapped[float] = mapped_column(Float, nullable=False)
    ndwi: Mapped[float] = mapped_column(Float, nullable=False)
    mndwi: Mapped[float] = mapped_column(Float, nullable=False)
    lst_c: Mapped[float] = mapped_column(Float, nullable=False)
    no2_umol_m2: Mapped[float] = mapped_column(Float, nullable=False)
    so2_umol_m2: Mapped[float] = mapped_column(Float, nullable=False)
    co_mmol_m2: Mapped[float] = mapped_column(Float, nullable=False)
    aerosol_index: Mapped[float] = mapped_column(Float, nullable=False)
    urban_fraction: Mapped[float] = mapped_column(Float, nullable=False)
    tree_ratio_pct: Mapped[float] = mapped_column(Float, default=0.0)
    water_ratio_pct: Mapped[float] = mapped_column(Float, default=0.0)
    built_ratio_pct: Mapped[float] = mapped_column(Float, default=0.0)
    air_temp_c: Mapped[float] = mapped_column(Float, default=0.0)
    rainfall_mm: Mapped[float] = mapped_column(Float, default=0.0)
    water_score: Mapped[int] = mapped_column(Integer, nullable=False)
    vegetation_score: Mapped[int] = mapped_column(Integer, nullable=False)
    pollution_score: Mapped[int] = mapped_column(Integer, nullable=False)
    health_score: Mapped[int] = mapped_column(Integer, nullable=False)
    source: Mapped[str] = mapped_column(String(120), default="Google Earth Engine")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    location: Mapped["Location"] = relationship(back_populates="observations")


class Alert(Base):
    """Detected vegetation loss, water shrinkage, or pollution alert."""

    __tablename__ = "alerts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    location_id: Mapped[int] = mapped_column(ForeignKey("locations.id", ondelete="CASCADE"), index=True)
    category: Mapped[str] = mapped_column(String(32), nullable=False)
    severity: Mapped[str] = mapped_column(String(32), nullable=False)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    delta_pct: Mapped[float] = mapped_column(Float, default=0.0)
    observed_date: Mapped[str] = mapped_column(String(32), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    location: Mapped["Location"] = relationship(back_populates="alerts")


class Recommendation(Base):
    """Location-specific AI environmental recommendation."""

    __tablename__ = "recommendations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    location_id: Mapped[int] = mapped_column(ForeignKey("locations.id", ondelete="CASCADE"), index=True)
    category: Mapped[str] = mapped_column(String(32), nullable=False)
    priority: Mapped[str] = mapped_column(String(16), nullable=False)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    action: Mapped[str] = mapped_column(Text, nullable=False)
    intended_benefit: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    location: Mapped["Location"] = relationship(back_populates="recommendations")
