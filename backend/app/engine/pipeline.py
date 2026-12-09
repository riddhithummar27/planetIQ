"""End-to-end scientific environmental evaluation pipeline combining satellite, climate, EHI, EPI, and ML."""
from __future__ import annotations
from dataclasses import asdict
from typing import Any, Literal
import numpy as np
import pandas as pd
from app.engine.acquisition import AcquiredEnvironmentalBundle, CellRawObservation, acquire_environmental_bundle
from app.engine.config_science import ScienceConfig, select_regional_reference
from app.engine.indicators import (
    analyze_air_pollution,
    analyze_climate_and_temperature,
    analyze_landuse,
    analyze_vegetation,
    analyze_water,
)
from app.engine.ml_pipeline import ScientificClassifier, forecast_future_scenarios
from app.engine.preprocessing import resolve_geographical_input
from app.engine.scoring import compute_ehi, compute_priority_index

classifier = ScientificClassifier()
classifier.load_and_train_from_verified_file()


def _mean_or_none(values: list[float | None]) -> float | None:
    valid = [float(v) for v in values if v is not None]
    return round(sum(valid) / len(valid), 3) if valid else None


def _evaluate_single_cell(
    cell: CellRawObservation,
    *,
    bundle: AcquiredEnvironmentalBundle,
    historical_years: list[int],
    historical_lst: list[float],
    historical_air_temp: list[float],
    historical_rain: list[float],
    historical_pet: list[float],
    prev_veg_cov: float | None,
    prev_wat_cov: float | None,
    prev_built_pct: float | None,
    obs_air_temp: float | None,
    obs_rain_mm: float | None,
    obs_pet_mm: float | None,
    config: ScienceConfig,
    ref: Any,
) -> dict[str, Any]:
    climate = analyze_climate_and_temperature(
        observed_lst_c=cell.lst_c,
        observed_air_temp_c=obs_air_temp,
        observed_rainfall_mm=obs_rain_mm,
        historical_years=historical_years,
        historical_lst_series=historical_lst,
        historical_air_temp_series=historical_air_temp,
        historical_rain_series=historical_rain,
        observed_pet_mm=obs_pet_mm,
        historical_pet_series=historical_pet,
        ref=ref,
    )
    vegetation = analyze_vegetation(
        ndvi_mean=cell.ndvi_mean,
        evi_mean=cell.evi_mean,
        vegetation_coverage_pct=cell.vegetation_coverage_pct,
        tree_canopy_pct=cell.tree_canopy_pct,
        previous_veg_coverage_pct=prev_veg_cov,
        ref=ref,
    )
    water = analyze_water(
        ndwi_mean=cell.ndwi_mean,
        mndwi_mean=cell.mndwi_mean,
        water_coverage_pct=cell.water_coverage_pct,
        previous_water_coverage_pct=prev_wat_cov,
        rainfall_anomaly_pct=climate.rainfall_anomaly_pct,
        spei_proxy=climate.spei_proxy_index,
        ref=ref,
    )

    aq = bundle.ground_aq
    air_measurements: dict[str, float | None] = {
        "pm25": aq.pm2_5 if bundle.ground_aq_available else None,
        "pm10": aq.pm10 if bundle.ground_aq_available else None,
        "ground_no2": aq.nitrogen_dioxide if bundle.ground_aq_available else None,
        "ground_so2": aq.sulphur_dioxide if bundle.ground_aq_available else None,
        "ground_co": aq.carbon_monoxide if bundle.ground_aq_available else None,
        "s5p_no2": cell.s5p_no2_umol_m2,
        "s5p_so2": cell.s5p_so2_umol_m2,
        "s5p_co": cell.s5p_co_mmol_m2,
        "s5p_aerosol": cell.s5p_aerosol_index,
    }
    air = analyze_air_pollution(air_measurements)
    landuse = analyze_landuse(
        built_up_ratio_pct=cell.built_up_ratio_pct,
        previous_built_up_ratio_pct=prev_built_pct,
        vegetation_coverage_pct=cell.vegetation_coverage_pct,
        tree_canopy_pct=cell.tree_canopy_pct,
        ref=ref,
    )

    pixel_conf = cell.valid_pixel_coverage_pct if cell.valid_pixel_coverage_pct is not None else 75.0
    base_conf = min(100.0, 0.65 * pixel_conf + 0.35 * air.confidence_pct)
    ehi_res = compute_ehi(
        vegetation_score=vegetation.score,
        water_score=water.score,
        air_score=air.score,
        climate_score=climate.score,
        landuse_score=landuse.score,
        weights=config.weights,
        thresholds=config.thresholds,
        base_data_confidence_pct=base_conf,
    )

    return {
        "zone_name": cell.zone_name,
        "area_sq_km": cell.area_sq_km,
        "geometry": cell.geometry_geojson,
        "vegetation": vegetation,
        "water": water,
        "air": air,
        "climate": climate,
        "landuse": landuse,
        "ehi_result": ehi_res,
        "valid_pixel_coverage_pct": cell.valid_pixel_coverage_pct,
    }


async def run_scientific_pipeline(
    *,
    lat: float | None = None,
    lon: float | None = None,
    city: str | None = None,
    bbox: str | None = None,
    polygon: str | None = None,
    radius_km: float = 3.0,
    grid_size: int = 5,
    resolution_m: int = 30,
    year: int = 2025,
    mode: Literal["real", "demo"] = "real",
    config: ScienceConfig | None = None,
) -> dict[str, Any]:
    """Execute modular acquisition -> preprocessing -> indicators -> normalisation -> EHI -> ML -> Priority pipeline."""
    cfg = config or ScienceConfig(default_resolution_m=resolution_m, grid_size=grid_size)
    aoi = await resolve_geographical_input(
        lat=lat,
        lon=lon,
        city=city,
        bbox=bbox,
        polygon=polygon,
        radius_km=radius_km,
        grid_size=grid_size,
        resolution_m=resolution_m,
    )

    # Select initial regional reference (refined once rainfall history is fetched)
    prelim_ref = select_regional_reference(aoi.lat)
    bundle = await acquire_environmental_bundle(
        aoi,
        target_year=year,
        ndvi_threshold=prelim_ref.ndvi_threshold,
        ndwi_threshold=prelim_ref.ndwi_threshold,
        mndwi_threshold=prelim_ref.mndwi_threshold,
        mode=mode,
    )

    hist_snaps = sorted(bundle.history, key=lambda s: s.year)
    hist_years = [s.year for s in hist_snaps]
    hist_lst = [float(s.lst_c) if s.lst_c is not None else float("nan") for s in hist_snaps]
    hist_air = [float(s.air_temp_c) if s.air_temp_c is not None else float("nan") for s in hist_snaps]
    hist_rain = [float(s.rainfall_mm) if s.rainfall_mm is not None else 0.0 for s in hist_snaps]
    hist_pet = [float(s.pet_mm) if s.pet_mm is not None else 0.0 for s in hist_snaps]

    valid_rains = [r for r in hist_rain if r > 0]
    mean_rain = (sum(valid_rains) / len(valid_rains)) if valid_rains else None
    ref = select_regional_reference(aoi.lat, mean_rain)

    prev_snap = hist_snaps[-2] if len(hist_snaps) >= 2 else None
    latest_snap = hist_snaps[-1] if hist_snaps else None

    cell_results = [
        _evaluate_single_cell(
            cell,
            bundle=bundle,
            historical_years=hist_years,
            historical_lst=hist_lst,
            historical_air_temp=hist_air,
            historical_rain=hist_rain,
            historical_pet=hist_pet,
            prev_veg_cov=prev_snap.vegetation_coverage_pct if prev_snap else None,
            prev_wat_cov=prev_snap.water_coverage_pct if prev_snap else None,
            prev_built_pct=prev_snap.built_up_ratio_pct if prev_snap else None,
            obs_air_temp=latest_snap.air_temp_c if latest_snap else None,
            obs_rain_mm=latest_snap.rainfall_mm if latest_snap else None,
            obs_pet_mm=latest_snap.pet_mm if latest_snap else None,
            config=cfg,
            ref=ref,
        )
        for cell in bundle.cells
    ]

    # AOI summary cell metrics (averaged across cells cleanly without inventing missing cells)
    aoi_cell = CellRawObservation(
        zone_name=aoi.label,
        area_sq_km=round(sum(c.area_sq_km for c in bundle.cells), 3),
        geometry_geojson=aoi.geometry.__geo_interface__,
        ndvi_mean=_mean_or_none([c.ndvi_mean for c in bundle.cells]),
        evi_mean=_mean_or_none([c.evi_mean for c in bundle.cells]),
        ndwi_mean=_mean_or_none([c.ndwi_mean for c in bundle.cells]),
        mndwi_mean=_mean_or_none([c.mndwi_mean for c in bundle.cells]),
        ndbi_mean=_mean_or_none([c.ndbi_mean for c in bundle.cells]),
        vegetation_coverage_pct=_mean_or_none([c.vegetation_coverage_pct for c in bundle.cells]),
        tree_canopy_pct=_mean_or_none([c.tree_canopy_pct for c in bundle.cells]),
        water_coverage_pct=_mean_or_none([c.water_coverage_pct for c in bundle.cells]),
        built_up_ratio_pct=_mean_or_none([c.built_up_ratio_pct for c in bundle.cells]),
        lst_c=_mean_or_none([c.lst_c for c in bundle.cells]),
        s5p_no2_umol_m2=_mean_or_none([c.s5p_no2_umol_m2 for c in bundle.cells]),
        s5p_so2_umol_m2=_mean_or_none([c.s5p_so2_umol_m2 for c in bundle.cells]),
        s5p_co_mmol_m2=_mean_or_none([c.s5p_co_mmol_m2 for c in bundle.cells]),
        s5p_aerosol_index=_mean_or_none([c.s5p_aerosol_index for c in bundle.cells]),
        valid_pixel_coverage_pct=_mean_or_none([c.valid_pixel_coverage_pct for c in bundle.cells]),
    )
    summary_eval = _evaluate_single_cell(
        aoi_cell,
        bundle=bundle,
        historical_years=hist_years,
        historical_lst=hist_lst,
        historical_air_temp=hist_air,
        historical_rain=hist_rain,
        historical_pet=hist_pet,
        prev_veg_cov=hist_snaps[0].vegetation_coverage_pct if hist_snaps else None,
        prev_wat_cov=hist_snaps[0].water_coverage_pct if hist_snaps else None,
        prev_built_pct=hist_snaps[0].built_up_ratio_pct if hist_snaps else None,
        obs_air_temp=latest_snap.air_temp_c if latest_snap else None,
        obs_rain_mm=latest_snap.rainfall_mm if latest_snap else None,
        obs_pet_mm=latest_snap.pet_mm if latest_snap else None,
        config=cfg,
        ref=ref,
    )

    # Historical EHI series across 2020-2026
    history_records: list[dict[str, Any]] = []
    valid_lsts = [x for x in hist_lst if not np.isnan(x)]
    mean_hist_lst = (sum(valid_lsts) / len(valid_lsts)) if valid_lsts else ref.lst_baseline_c

    for idx_y, snap in enumerate(hist_snaps):
        prev_y = hist_snaps[idx_y - 1] if idx_y > 0 else None
        yr_clim = analyze_climate_and_temperature(
            observed_lst_c=snap.lst_c,
            observed_air_temp_c=snap.air_temp_c,
            observed_rainfall_mm=snap.rainfall_mm,
            historical_years=hist_years,
            historical_lst_series=hist_lst,
            historical_air_temp_series=hist_air,
            historical_rain_series=hist_rain,
            observed_pet_mm=snap.pet_mm,
            historical_pet_series=hist_pet,
            ref=ref,
        )
        yr_veg = analyze_vegetation(
            ndvi_mean=snap.ndvi_mean,
            evi_mean=snap.evi_mean,
            vegetation_coverage_pct=snap.vegetation_coverage_pct,
            tree_canopy_pct=snap.tree_canopy_pct,
            previous_veg_coverage_pct=prev_y.vegetation_coverage_pct if prev_y else None,
            ref=ref,
        )
        yr_wat = analyze_water(
            ndwi_mean=snap.ndwi_mean,
            mndwi_mean=snap.mndwi_mean,
            water_coverage_pct=snap.water_coverage_pct,
            previous_water_coverage_pct=prev_y.water_coverage_pct if prev_y else None,
            rainfall_anomaly_pct=yr_clim.rainfall_anomaly_pct,
            spei_proxy=yr_clim.spei_proxy_index,
            ref=ref,
        )
        yr_air = analyze_air_pollution(
            {
                "s5p_no2": snap.s5p_no2_umol_m2,
                "s5p_so2": snap.s5p_so2_umol_m2,
                "s5p_co": snap.s5p_co_mmol_m2,
                "s5p_aerosol": snap.s5p_aerosol_index,
            }
        )
        yr_land = analyze_landuse(
            built_up_ratio_pct=snap.built_up_ratio_pct,
            previous_built_up_ratio_pct=prev_y.built_up_ratio_pct if prev_y else None,
            vegetation_coverage_pct=snap.vegetation_coverage_pct,
            tree_canopy_pct=snap.tree_canopy_pct,
            ref=ref,
        )
        yr_ehi = compute_ehi(
            vegetation_score=yr_veg.score,
            water_score=yr_wat.score,
            air_score=yr_air.score,
            climate_score=yr_clim.score,
            landuse_score=yr_land.score,
            weights=cfg.weights,
            thresholds=cfg.thresholds,
            base_data_confidence_pct=snap.valid_pixel_coverage_pct or 80.0,
        )
        history_records.append(
            {
                "year": snap.year,
                "ehi": yr_ehi.ehi,
                "classification": yr_ehi.classification,
                "vegetation_score": yr_veg.score,
                "water_score": yr_wat.score,
                "air_score": yr_air.score,
                "climate_score": yr_clim.score,
                "landuse_score": yr_land.score,
                "ndvi": snap.ndvi_mean,
                "ndwi": snap.ndwi_mean,
                "mndwi": snap.mndwi_mean,
                "vegetation_coverage_pct": snap.vegetation_coverage_pct,
                "water_coverage_pct": snap.water_coverage_pct,
                "built_up_ratio_pct": snap.built_up_ratio_pct,
                "lst_c": snap.lst_c,
                "temp_anomaly_c": round(snap.lst_c - mean_hist_lst, 2) if snap.lst_c is not None else None,
                "air_temp_c": snap.air_temp_c,
                "rainfall_mm": snap.rainfall_mm,
                "rainfall_anomaly_pct": yr_clim.rainfall_anomaly_pct,
                "s5p_no2_umol_m2": snap.s5p_no2_umol_m2,
                "vegetation_change_pct": yr_veg.vegetation_loss_pct,
                "water_change_pct": yr_wat.water_loss_pct,
                "urban_expansion_pct": yr_land.urban_expansion_pct,
            }
        )

    valid_ehis = [h["ehi"] for h in history_records if h["ehi"] is not None]
    hist_ehi_change = round(float(valid_ehis[-1]) - float(valid_ehis[0]), 2) if len(valid_ehis) >= 2 else None

    summary_ehi = summary_eval["ehi_result"]
    priority_res = compute_priority_index(
        ehi_result=summary_ehi,
        historical_ehi_change=hist_ehi_change,
        vegetation_loss_pct=summary_eval["vegetation"].vegetation_loss_pct,
        water_loss_pct=summary_eval["water"].water_loss_pct,
        built_up_ratio_pct=summary_eval["landuse"].built_up_ratio_pct,
    )

    ml_a = classifier.predict(
        feature_row={
            "ndvi": aoi_cell.ndvi_mean,
            "vegetation_coverage_pct": aoi_cell.vegetation_coverage_pct,
            "ndwi": aoi_cell.ndwi_mean,
            "mndwi": aoi_cell.mndwi_mean,
            "water_coverage_pct": aoi_cell.water_coverage_pct,
            "s5p_no2_umol_m2": aoi_cell.s5p_no2_umol_m2,
            "temp_anomaly_c": summary_eval["climate"].temp_anomaly_c,
            "rainfall_anomaly_pct": summary_eval["climate"].rainfall_anomaly_pct,
            "built_up_ratio_pct": aoi_cell.built_up_ratio_pct,
            "historical_ehi_change": hist_ehi_change,
        },
        rule_ehi=summary_ehi.ehi,
        rule_confidence_pct=summary_ehi.confidence_pct,
    )

    hist_df = pd.DataFrame(history_records)
    ml_b_status, ml_b_projections, ml_b_note = forecast_future_scenarios(hist_df)

    obs_dates = sorted({d.latest_observation_date for d in bundle.datasets if d.latest_observation_date})
    missing_all = sorted(set(summary_ehi.missing_indicators + [f"air:{m}" for m in summary_eval["air"].missing_pollutants]))

    return {
        "coordinates_or_polygon": {
            "label": aoi.label,
            "lat": round(aoi.lat, 6),
            "lon": round(aoi.lon, 6),
            "bbox": [round(x, 6) for x in aoi.bbox],
            "input_type": aoi.input_type,
            "spatial_resolution_m": aoi.spatial_resolution_m,
            "biome_reference": ref.biome,
            "total_area_sq_km": aoi_cell.area_sq_km,
        },
        "data_origin": bundle.data_origin,
        "data_sources": [asdict(d) for d in bundle.datasets],
        "nasa_earthdata_metadata": bundle.nasa_cmr_metadata,
        "observation_dates": obs_dates,
        "data_confidence_pct": summary_ehi.confidence_pct,
        "missing_indicators": missing_all,
        "ehi": summary_ehi.ehi,
        "classification": summary_ehi.classification,
        "classification_meaning": summary_ehi.classification_meaning,
        "normalised_scores": summary_ehi.component_scores,
        "configured_weights": summary_ehi.configured_weights,
        "effective_weights": summary_ehi.effective_weights,
        "calculation_explanations": summary_ehi.top_contributors + [summary_ehi.formula_note],
        "indicator_values": {
            "vegetation": asdict(summary_eval["vegetation"]),
            "water": asdict(summary_eval["water"]),
            "air": asdict(summary_eval["air"]),
            "climate": asdict(summary_eval["climate"]),
            "landuse": asdict(summary_eval["landuse"]),
        },
        "priority": asdict(priority_res),
        "history": {
            "years": hist_years,
            "historical_ehi_change": hist_ehi_change,
            "records": history_records,
        },
        "ml": {
            "model_a_classifier": asdict(ml_a),
            "model_b_forecaster": {
                "model_status": ml_b_status,
                "note": ml_b_note,
                "projections": [asdict(p) for p in ml_b_projections],
            },
        },
        "map_cells": [
            {
                "zone_name": c["zone_name"],
                "area_sq_km": c["area_sq_km"],
                "geometry": c["geometry"],
                "ehi": c["ehi_result"].ehi,
                "classification": c["ehi_result"].classification,
                "normalised_scores": c["ehi_result"].component_scores,
                "missing_indicators": c["ehi_result"].missing_indicators,
                "confidence_pct": c["ehi_result"].confidence_pct,
                "valid_pixel_coverage_pct": c["valid_pixel_coverage_pct"],
                "top_contributors": c["ehi_result"].top_contributors,
            }
            for c in cell_results
        ],
    }
