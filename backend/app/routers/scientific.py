"""Scientific /environment/* FastAPI routes exposing modular indicators, EHI, EPI, ML, and gridded cells."""
from __future__ import annotations
from typing import Any, Literal
from fastapi import APIRouter, HTTPException, Query
from app.engine.pipeline import run_scientific_pipeline
from app.services.gee_service import GEEUnavailableError
from app.services.policy_research_service import research_policies_and_blogs

router = APIRouter(prefix="/environment", tags=["scientific-engine"])


async def _execute(
    *,
    lat: float | None,
    lon: float | None,
    city: str | None,
    bbox: str | None,
    polygon: str | None,
    radius_km: float,
    grid_size: int,
    resolution_m: int,
    year: int,
    mode: Literal["real", "demo"],
) -> dict[str, Any]:
    try:
        return await run_scientific_pipeline(
            lat=lat,
            lon=lon,
            city=city,
            bbox=bbox,
            polygon=polygon,
            radius_km=radius_km,
            grid_size=grid_size,
            resolution_m=resolution_m,
            year=year,
            mode=mode,
        )
    except GEEUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Environmental analysis failed: {exc}") from exc


def _base_envelope(full: dict[str, Any], *, indicator_key: str | None = None, payload: Any = None, extra_explanations: list[str] | None = None) -> dict[str, Any]:
    return {
        "coordinates_or_polygon": full["coordinates_or_polygon"],
        "data_origin": full["data_origin"],
        "indicator_values": payload if indicator_key is None else full["indicator_values"][indicator_key],
        "normalised_scores": full["normalised_scores"],
        "ehi": full["ehi"],
        "classification": full["classification"],
        "classification_meaning": full["classification_meaning"],
        "data_sources": full["data_sources"],
        "observation_dates": full["observation_dates"],
        "data_confidence_pct": full["data_confidence_pct"],
        "missing_indicators": full["missing_indicators"],
        "calculation_explanations": extra_explanations if extra_explanations is not None else full["calculation_explanations"],
    }


@router.get("/analyze")
async def analyze_environment(
    lat: float | None = Query(default=None, ge=-90.0, le=90.0),
    lon: float | None = Query(default=None, ge=-180.0, le=180.0),
    city: str | None = Query(default=None),
    bbox: str | None = Query(default=None, description="min_lon,min_lat,max_lon,max_lat"),
    polygon: str | None = Query(default=None, description="GeoJSON geometry string or WKT Polygon"),
    radius_km: float = Query(default=3.0, ge=0.5, le=25.0),
    grid_size: int = Query(default=5, ge=1, le=8),
    resolution_m: int = Query(default=30, ge=10, le=500),
    year: int = Query(default=2025, ge=2020, le=2026),
    mode: Literal["real", "demo"] = Query(default="real"),
) -> dict[str, Any]:
    """Run full scientific EHI, domain indicators, priority index, and ML classification/prediction."""
    full = await _execute(
        lat=lat, lon=lon, city=city, bbox=bbox, polygon=polygon,
        radius_km=radius_km, grid_size=grid_size, resolution_m=resolution_m, year=year, mode=mode,
    )
    resp = _base_envelope(full, payload=full["indicator_values"])
    resp["priority"] = full["priority"]
    resp["ml"] = full["ml"]
    resp["nasa_earthdata_metadata"] = full["nasa_earthdata_metadata"]
    resp["configured_weights"] = full["configured_weights"]
    resp["effective_weights"] = full["effective_weights"]
    return resp


@router.get("/vegetation")
async def get_vegetation_analysis(
    lat: float | None = Query(default=None, ge=-90.0, le=90.0),
    lon: float | None = Query(default=None, ge=-180.0, le=180.0),
    city: str | None = Query(default=None),
    bbox: str | None = Query(default=None),
    polygon: str | None = Query(default=None),
    radius_km: float = Query(default=3.0, ge=0.5, le=25.0),
    resolution_m: int = Query(default=30, ge=10, le=500),
    year: int = Query(default=2025, ge=2020, le=2026),
    mode: Literal["real", "demo"] = Query(default="real"),
) -> dict[str, Any]:
    """Vegetation NDVI, coverage %, tree canopy separation, and historical vegetation loss."""
    full = await _execute(
        lat=lat, lon=lon, city=city, bbox=bbox, polygon=polygon,
        radius_km=radius_km, grid_size=3, resolution_m=resolution_m, year=year, mode=mode,
    )
    return _base_envelope(
        full,
        indicator_key="vegetation",
        extra_explanations=full["indicator_values"]["vegetation"]["explanation"],
    )


@router.get("/water")
async def get_water_analysis(
    lat: float | None = Query(default=None, ge=-90.0, le=90.0),
    lon: float | None = Query(default=None, ge=-180.0, le=180.0),
    city: str | None = Query(default=None),
    bbox: str | None = Query(default=None),
    polygon: str | None = Query(default=None),
    radius_km: float = Query(default=3.0, ge=0.5, le=25.0),
    resolution_m: int = Query(default=30, ge=10, le=500),
    year: int = Query(default=2025, ge=2020, le=2026),
    mode: Literal["real", "demo"] = Query(default="real"),
) -> dict[str, Any]:
    """Water NDWI/MNDWI coverage %, seasonal rainfall context, and loss tracking."""
    full = await _execute(
        lat=lat, lon=lon, city=city, bbox=bbox, polygon=polygon,
        radius_km=radius_km, grid_size=3, resolution_m=resolution_m, year=year, mode=mode,
    )
    return _base_envelope(
        full,
        indicator_key="water",
        extra_explanations=full["indicator_values"]["water"]["explanation"],
    )


@router.get("/air")
async def get_air_analysis(
    lat: float | None = Query(default=None, ge=-90.0, le=90.0),
    lon: float | None = Query(default=None, ge=-180.0, le=180.0),
    city: str | None = Query(default=None),
    bbox: str | None = Query(default=None),
    polygon: str | None = Query(default=None),
    radius_km: float = Query(default=3.0, ge=0.5, le=25.0),
    resolution_m: int = Query(default=30, ge=10, le=500),
    year: int = Query(default=2025, ge=2020, le=2026),
    mode: Literal["real", "demo"] = Query(default="real"),
) -> dict[str, Any]:
    """Sentinel-5P TROPOMI column gases + ground AQ guideline ratios (R, P, Air Health Score)."""
    full = await _execute(
        lat=lat, lon=lon, city=city, bbox=bbox, polygon=polygon,
        radius_km=radius_km, grid_size=3, resolution_m=resolution_m, year=year, mode=mode,
    )
    return _base_envelope(
        full,
        indicator_key="air",
        extra_explanations=full["indicator_values"]["air"]["explanation"],
    )


@router.get("/climate")
async def get_climate_analysis(
    lat: float | None = Query(default=None, ge=-90.0, le=90.0),
    lon: float | None = Query(default=None, ge=-180.0, le=180.0),
    city: str | None = Query(default=None),
    bbox: str | None = Query(default=None),
    polygon: str | None = Query(default=None),
    radius_km: float = Query(default=3.0, ge=0.5, le=25.0),
    resolution_m: int = Query(default=30, ge=10, le=500),
    year: int = Query(default=2025, ge=2020, le=2026),
    mode: Literal["real", "demo"] = Query(default="real"),
) -> dict[str, Any]:
    """Landsat LST anomalies, standardized Z-scores, rainfall anomalies, and SPEI moisture index."""
    full = await _execute(
        lat=lat, lon=lon, city=city, bbox=bbox, polygon=polygon,
        radius_km=radius_km, grid_size=3, resolution_m=resolution_m, year=year, mode=mode,
    )
    return _base_envelope(
        full,
        indicator_key="climate",
        extra_explanations=full["indicator_values"]["climate"]["explanation"],
    )


@router.get("/landuse")
async def get_landuse_analysis(
    lat: float | None = Query(default=None, ge=-90.0, le=90.0),
    lon: float | None = Query(default=None, ge=-180.0, le=180.0),
    city: str | None = Query(default=None),
    bbox: str | None = Query(default=None),
    polygon: str | None = Query(default=None),
    radius_km: float = Query(default=3.0, ge=0.5, le=25.0),
    resolution_m: int = Query(default=30, ge=10, le=500),
    year: int = Query(default=2025, ge=2020, le=2026),
    mode: Literal["real", "demo"] = Query(default="real"),
) -> dict[str, Any]:
    """Built-up area ratio, urban expansion %, and contextual ecological land-use score."""
    full = await _execute(
        lat=lat, lon=lon, city=city, bbox=bbox, polygon=polygon,
        radius_km=radius_km, grid_size=3, resolution_m=resolution_m, year=year, mode=mode,
    )
    return _base_envelope(
        full,
        indicator_key="landuse",
        extra_explanations=full["indicator_values"]["landuse"]["explanation"],
    )


@router.get("/history")
async def get_historical_analysis(
    lat: float | None = Query(default=None, ge=-90.0, le=90.0),
    lon: float | None = Query(default=None, ge=-180.0, le=180.0),
    city: str | None = Query(default=None),
    bbox: str | None = Query(default=None),
    polygon: str | None = Query(default=None),
    radius_km: float = Query(default=3.0, ge=0.5, le=25.0),
    resolution_m: int = Query(default=30, ge=10, le=500),
    year: int = Query(default=2025, ge=2020, le=2026),
    mode: Literal["real", "demo"] = Query(default="real"),
) -> dict[str, Any]:
    """Multi-year (2020-2026) vegetation, water, pollution, climate, urban, and EHI comparison."""
    full = await _execute(
        lat=lat, lon=lon, city=city, bbox=bbox, polygon=polygon,
        radius_km=radius_km, grid_size=3, resolution_m=resolution_m, year=year, mode=mode,
    )
    return _base_envelope(full, payload=full["history"])


@router.get("/predictions")
async def get_future_predictions(
    lat: float | None = Query(default=None, ge=-90.0, le=90.0),
    lon: float | None = Query(default=None, ge=-180.0, le=180.0),
    city: str | None = Query(default=None),
    bbox: str | None = Query(default=None),
    polygon: str | None = Query(default=None),
    radius_km: float = Query(default=3.0, ge=0.5, le=25.0),
    resolution_m: int = Query(default=30, ge=10, le=500),
    year: int = Query(default=2025, ge=2020, le=2026),
    mode: Literal["real", "demo"] = Query(default="real"),
) -> dict[str, Any]:
    """XGBoost 2, 5, and 10-year projections under Scenario A vs Scenario B + live web policy & blog research."""
    full = await _execute(
        lat=lat, lon=lon, city=city, bbox=bbox, polygon=polygon,
        radius_km=radius_km, grid_size=3, resolution_m=resolution_m, year=year, mode=mode,
    )
    payload = dict(full["ml"]["model_b_forecaster"])
    if mode == "real":
        scores = full["normalised_scores"]
        policy = await research_policies_and_blogs(
            location_name=full["coordinates_or_polygon"]["label"],
            display_name=city or full["coordinates_or_polygon"]["label"],
            water_score=int(scores.get("water") or 50),
            vegetation_score=int(scores.get("vegetation") or 50),
            pollution_score=int(scores.get("air") or 50),
        )
        payload["policy_research"] = policy.model_dump()
    return _base_envelope(full, payload=payload)


@router.get("/priority")
async def get_environmental_priority(
    lat: float | None = Query(default=None, ge=-90.0, le=90.0),
    lon: float | None = Query(default=None, ge=-180.0, le=180.0),
    city: str | None = Query(default=None),
    bbox: str | None = Query(default=None),
    polygon: str | None = Query(default=None),
    radius_km: float = Query(default=3.0, ge=0.5, le=25.0),
    resolution_m: int = Query(default=30, ge=10, le=500),
    year: int = Query(default=2025, ge=2020, le=2026),
    mode: Literal["real", "demo"] = Query(default="real"),
) -> dict[str, Any]:
    """Separate Environmental Priority Index (EPI) for investigation triage."""
    full = await _execute(
        lat=lat, lon=lon, city=city, bbox=bbox, polygon=polygon,
        radius_km=radius_km, grid_size=3, resolution_m=resolution_m, year=year, mode=mode,
    )
    return _base_envelope(
        full,
        payload=full["priority"],
        extra_explanations=full["priority"]["explanation"],
    )


@router.get("/map-cells")
async def get_map_cells(
    lat: float | None = Query(default=None, ge=-90.0, le=90.0),
    lon: float | None = Query(default=None, ge=-180.0, le=180.0),
    city: str | None = Query(default=None),
    bbox: str | None = Query(default=None),
    polygon: str | None = Query(default=None),
    radius_km: float = Query(default=3.0, ge=0.5, le=25.0),
    grid_size: int = Query(default=5, ge=1, le=8),
    resolution_m: int = Query(default=30, ge=10, le=500),
    year: int = Query(default=2025, ge=2020, le=2026),
    mode: Literal["real", "demo"] = Query(default="real"),
) -> dict[str, Any]:
    """Return gridded cells, per-cell EHI, RED/YELLOW/GREEN classes, and GeoJSON geometries."""
    full = await _execute(
        lat=lat, lon=lon, city=city, bbox=bbox, polygon=polygon,
        radius_km=radius_km, grid_size=grid_size, resolution_m=resolution_m, year=year, mode=mode,
    )
    return _base_envelope(full, payload=full["map_cells"])
