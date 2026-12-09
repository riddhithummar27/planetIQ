"""Domain-specific environmental indicator calculators with scientific formulas, caveats, and xarray climate processing."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import numpy as np
import xarray as xr
from app.engine.config_science import POLLUTANT_GUIDELINES, RegionalReference
from app.engine.normalisation import (
    clamp_0_100,
    compute_pollution_stress_and_score,
    normalise_higher_better,
    normalise_higher_worse,
)
from app.engine.preprocessing import compute_percentage_loss, compute_urban_expansion_pct


@dataclass
class VegetationAssessment:
    score: float | None
    ndvi_mean: float | None
    evi_mean: float | None
    vegetation_coverage_pct: float | None
    tree_canopy_pct: float | None
    grass_crop_pct: float | None
    vegetation_loss_pct: float | None
    ndvi_threshold_used: float
    explanation: list[str]
    limitations: str


@dataclass
class WaterAssessment:
    score: float | None
    ndwi_mean: float | None
    mndwi_mean: float | None
    water_coverage_pct: float | None
    water_loss_pct: float | None
    rainfall_anomaly_pct: float | None
    seasonal_context: str
    explanation: list[str]
    limitations: str


@dataclass
class AirAssessment:
    score: float | None
    pollutant_breakdown: dict[str, dict[str, Any]]
    ground_available: bool
    satellite_column_available: bool
    missing_pollutants: list[str]
    confidence_pct: float
    explanation: list[str]
    limitations: str


@dataclass
class ClimateAssessment:
    score: float | None
    lst_c: float | None
    air_temp_c: float | None
    temp_anomaly_c: float | None
    temp_z_score: float | None
    rainfall_mm: float | None
    rainfall_anomaly_pct: float | None
    spei_proxy_index: float | None
    long_term_slope_c_per_yr: float | None
    explanation: list[str]
    limitations: str


@dataclass
class LandUseAssessment:
    score: float | None
    built_up_ratio_pct: float | None
    urban_expansion_pct: float | None
    green_built_balance: float | None
    explanation: list[str]
    limitations: str


def analyze_vegetation(
    *,
    ndvi_mean: float | None,
    evi_mean: float | None,
    vegetation_coverage_pct: float | None,
    tree_canopy_pct: float | None,
    previous_veg_coverage_pct: float | None,
    ref: RegionalReference,
    ndvi_std: float | None = None,
) -> VegetationAssessment:
    """Compute Vegetation Health Score (0-100) distinguishing NDVI greenness from tree canopy."""
    veg_loss_pct = compute_percentage_loss(previous_veg_coverage_pct, vegetation_coverage_pct)
    grass_crop_pct = (
        round(max(0.0, float(vegetation_coverage_pct) - float(tree_canopy_pct)), 2)
        if (vegetation_coverage_pct is not None and tree_canopy_pct is not None)
        else None
    )

    cov_norm = normalise_higher_better(vegetation_coverage_pct, ref.veg_cov_p5, ref.veg_cov_p95)
    ndvi_norm = normalise_higher_better(ndvi_mean, ref.ndvi_p5, ref.ndvi_p95)
    tree_norm = normalise_higher_better(tree_canopy_pct, 2.0, max(25.0, ref.veg_cov_p95 * 0.75))

    weighted_parts: list[tuple[float, float]] = []
    if cov_norm is not None:
        weighted_parts.append((cov_norm, 0.40))
    if ndvi_norm is not None:
        weighted_parts.append((ndvi_norm, 0.35))
    if tree_norm is not None:
        weighted_parts.append((tree_norm, 0.25))

    if not weighted_parts:
        return VegetationAssessment(
            score=None,
            ndvi_mean=ndvi_mean,
            evi_mean=evi_mean,
            vegetation_coverage_pct=vegetation_coverage_pct,
            tree_canopy_pct=tree_canopy_pct,
            grass_crop_pct=grass_crop_pct,
            vegetation_loss_pct=veg_loss_pct,
            ndvi_threshold_used=ref.ndvi_threshold,
            explanation=["Missing valid Sentinel-2 vegetation inputs; vegetation score unavailable (not imputed)."],
            limitations="NDVI measures photosynthetic greenness, not exact individual tree counts.",
        )

    w_sum = sum(w for _, w in weighted_parts)
    base_score = sum(val * w for val, w in weighted_parts) / w_sum
    loss_penalty = clamp_0_100(max(0.0, veg_loss_pct) * 0.65) * 0.20 if veg_loss_pct is not None else 0.0
    final_score = round(clamp_0_100(base_score - loss_penalty), 2)

    explanation = [
        f"NDVI=(B8-B4)/(B8+B4) calibrated for biome '{ref.biome}' (vegetated threshold >= {ref.ndvi_threshold:.2f}).",
        f"Vegetation coverage={vegetation_coverage_pct}% (P5={ref.veg_cov_p5}%, P95={ref.veg_cov_p95}%) -> normalised score={cov_norm}.",
    ]
    if tree_canopy_pct is not None and grass_crop_pct is not None:
        explanation.append(
            f"ESA WorldCover separation: tree/shrub canopy ~{tree_canopy_pct:.1f}% vs herbaceous/cropland ~{grass_crop_pct:.1f}%."
        )
    if ndvi_std is not None:
        explanation.append(f"Within-AOI NDVI spread (std)={ndvi_std:.3f}.")
    if veg_loss_pct is not None:
        explanation.append(f"Historical Vegetation Loss = {veg_loss_pct:+.2f}% relative to baseline year.")

    return VegetationAssessment(
        score=final_score,
        ndvi_mean=ndvi_mean,
        evi_mean=evi_mean,
        vegetation_coverage_pct=vegetation_coverage_pct,
        tree_canopy_pct=tree_canopy_pct,
        grass_crop_pct=grass_crop_pct,
        vegetation_loss_pct=veg_loss_pct,
        ndvi_threshold_used=ref.ndvi_threshold,
        explanation=explanation,
        limitations=(
            "NDVI reflects leaf greenness/chlorophyll density rather than physical stem counts; "
            "seasonal agricultural crop cycles and deciduous leaf-off phases must be distinguished via land-cover datasets."
        ),
    )


def analyze_water(
    *,
    ndwi_mean: float | None,
    mndwi_mean: float | None,
    water_coverage_pct: float | None,
    previous_water_coverage_pct: float | None,
    rainfall_anomaly_pct: float | None,
    spei_proxy: float | None,
    ref: RegionalReference,
) -> WaterAssessment:
    """Compute Water Health Score considering NDWI/MNDWI, coverage, rainfall anomaly, and seasonal caveats."""
    water_loss_pct = compute_percentage_loss(previous_water_coverage_pct, water_coverage_pct)

    cov_norm = normalise_higher_better(water_coverage_pct, ref.water_cov_p5, ref.water_cov_p95)
    mndwi_norm = normalise_higher_better(mndwi_mean, -0.35, 0.55)
    rain_norm = (
        normalise_higher_better(rainfall_anomaly_pct, -40.0, 35.0)
        if rainfall_anomaly_pct is not None
        else None
    )
    drought_norm = normalise_higher_better(spei_proxy, -2.0, 1.5) if spei_proxy is not None else None

    weighted: list[tuple[float, float]] = []
    if cov_norm is not None:
        weighted.append((cov_norm, 0.42))
    if mndwi_norm is not None:
        weighted.append((mndwi_norm, 0.28))
    if rain_norm is not None:
        weighted.append((rain_norm, 0.18))
    if drought_norm is not None:
        weighted.append((drought_norm, 0.12))

    if not weighted:
        return WaterAssessment(
            score=None,
            ndwi_mean=ndwi_mean,
            mndwi_mean=mndwi_mean,
            water_coverage_pct=water_coverage_pct,
            water_loss_pct=water_loss_pct,
            rainfall_anomaly_pct=rainfall_anomaly_pct,
            seasonal_context="No seasonal rainfall context available",
            explanation=["Missing valid water spectral and rainfall observations; score unavailable."],
            limitations="Decreases in surface water extent may reflect seasonal dry periods rather than permanent disappearance.",
        )

    w_sum = sum(w for _, w in weighted)
    base_score = sum(v * w for v, w in weighted) / w_sum

    # Avoid over-penalizing seasonal dry dips when rainfall anomaly is strongly negative and noted
    loss_penalty = 0.0
    if water_loss_pct is not None and water_loss_pct > 0:
        damping = 0.55 if (rainfall_anomaly_pct is not None and rainfall_anomaly_pct < -15.0) else 1.0
        loss_penalty = min(14.0, water_loss_pct * 0.25 * damping)
    final_score = round(clamp_0_100(base_score - loss_penalty), 2)

    seasonal_ctx = "Normal hydrological balance"
    if rainfall_anomaly_pct is not None:
        if rainfall_anomaly_pct <= -20.0:
            seasonal_ctx = f"Below-baseline precipitation ({rainfall_anomaly_pct:+.1f}%): seasonal contraction possible"
        elif rainfall_anomaly_pct >= 20.0:
            seasonal_ctx = f"Above-baseline precipitation ({rainfall_anomaly_pct:+.1f}%): temporary ponding possible"

    explanation = [
        f"NDWI=(B3-B8)/(B3+B8)={ndwi_mean}, MNDWI=(B3-B11)/(B3+B11)={mndwi_mean}.",
        f"Water coverage={water_coverage_pct}% (P5={ref.water_cov_p5}%, P95={ref.water_cov_p95}%) -> normalised={cov_norm}.",
        seasonal_ctx,
    ]
    if water_loss_pct is not None:
        explanation.append(f"Year-over-year Water Loss = {water_loss_pct:+.2f}% (interpreted cautiously alongside rainfall).")

    return WaterAssessment(
        score=final_score,
        ndwi_mean=ndwi_mean,
        mndwi_mean=mndwi_mean,
        water_coverage_pct=water_coverage_pct,
        water_loss_pct=water_loss_pct,
        rainfall_anomaly_pct=rainfall_anomaly_pct,
        seasonal_context=seasonal_ctx,
        explanation=explanation,
        limitations=(
            "Optical water indices (NDWI/MNDWI) can vary substantially across monsoon vs dry seasons and cannot "
            "independently distinguish temporary seasonal inundation from permanent wetland loss without multi-year wet-season comparisons."
        ),
    )


def analyze_air_pollution(measurements: dict[str, float | None]) -> AirAssessment:
    """
    Evaluate Air Health Score = 100 - weighted_mean(P_i), where:
      R_i = Measured_i / Guideline_i
      P_i = 100 * min(1, R_i / R_critical_i)
    Clearly separates ground breathing-zone CAMS observations from Sentinel-5P column density.
    """
    weights_priority = {
        "pm25": 0.28,
        "pm10": 0.14,
        "ground_no2": 0.14,
        "ground_so2": 0.06,
        "ground_co": 0.06,
        "s5p_no2": 0.14,
        "s5p_so2": 0.06,
        "s5p_co": 0.06,
        "s5p_aerosol": 0.06,
    }

    breakdown: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    avail_stress_weighted: list[tuple[float, float]] = []
    ground_ok = False
    sat_ok = False

    for key, guide in POLLUTANT_GUIDELINES.items():
        val = measurements.get(key)
        ratio_r, stress_p, air_score = compute_pollution_stress_and_score(
            val, guide.guideline, guide.r_critical
        )
        if val is None or stress_p is None:
            missing.append(key)
            breakdown[key] = {
                "name": guide.name,
                "measured": None,
                "unit": guide.unit,
                "guideline": guide.guideline,
                "r_critical": guide.r_critical,
                "ratio_r": None,
                "stress_p": None,
                "air_score": None,
                "observation_type": guide.observation_type,
                "averaging_period": guide.averaging_period,
                "standard": guide.source_standard,
            }
            continue

        if guide.observation_type == "ground_breathing_zone":
            ground_ok = True
        else:
            sat_ok = True
        w = weights_priority[key]
        avail_stress_weighted.append((stress_p, w))
        breakdown[key] = {
            "name": guide.name,
            "measured": round(float(val), 3),
            "unit": guide.unit,
            "guideline": guide.guideline,
            "r_critical": guide.r_critical,
            "ratio_r": ratio_r,
            "stress_p": stress_p,
            "air_score": air_score,
            "observation_type": guide.observation_type,
            "averaging_period": guide.averaging_period,
            "standard": guide.source_standard,
        }

    total_w = sum(weights_priority.values())
    avail_w = sum(w for _, w in avail_stress_weighted)
    confidence = round((avail_w / total_w) * 100.0, 1) if total_w > 0 else 0.0

    if not avail_stress_weighted or avail_w <= 0:
        return AirAssessment(
            score=None,
            pollutant_breakdown=breakdown,
            ground_available=False,
            satellite_column_available=False,
            missing_pollutants=missing,
            confidence_pct=0.0,
            explanation=["No atmospheric column or ground air-quality observations available."],
            limitations="Sentinel-5P measures vertical atmospheric columns, not street-level breathing-zone concentrations.",
        )

    combined_stress_p = sum(p * w for p, w in avail_stress_weighted) / avail_w
    final_air_score = round(clamp_0_100(100.0 - combined_stress_p), 2)

    explanation = [
        "Each pollutant uses R = Measured / Guideline, P = 100 * min(1, R / R_critical), Air Score = 100 - P.",
        f"Ground monitors available={ground_ok}; Sentinel-5P satellite columns available={sat_ok}; weighted pollution stress P={combined_stress_p:.1f}.",
    ]
    if missing:
        explanation.append(f"Missing pollutants excluded (not imputed): {', '.join(missing)}.")

    return AirAssessment(
        score=final_air_score,
        pollutant_breakdown=breakdown,
        ground_available=ground_ok,
        satellite_column_available=sat_ok,
        missing_pollutants=missing,
        confidence_pct=confidence,
        explanation=explanation,
        limitations=(
            "Sentinel-5P TROPOMI measures total/tropospheric vertical column density across ~3.5x5.5 km pixels, NOT "
            "street-level breathing-zone AQI. Ground breathing-zone estimates use Open-Meteo CAMS (~40 km model grid) unless local sensors exist."
        ),
    )


def analyze_climate_and_temperature(
    *,
    observed_lst_c: float | None,
    observed_air_temp_c: float | None,
    observed_rainfall_mm: float | None,
    historical_years: list[int],
    historical_lst_series: list[float],
    historical_air_temp_series: list[float],
    historical_rain_series: list[float],
    ref: RegionalReference,
    observed_pet_mm: float | None = None,
    historical_pet_series: list[float] | None = None,
) -> ClimateAssessment:
    """
    Use Xarray multi-year climate DataArrays to compute:
      - Temperature Anomaly = Observed - Historical Mean
      - Standardised Anomaly Z = (Observed - Historical Mean) / Historical StdDev
      - Rainfall Anomaly (%) = ((Current Rain - Baseline Rain) / Baseline Rain) * 100
      - SPEI-inspired climatic moisture index
    """
    temp_anom_c: float | None = None
    temp_z: float | None = None
    rain_anom_pct: float | None = None
    spei_proxy: float | None = None
    slope_c_yr: float | None = None

    if historical_years and len(historical_years) == len(historical_lst_series) and len(historical_years) >= 2:
        ds = xr.Dataset(
            {
                "lst_c": (("year",), np.asarray(historical_lst_series, dtype=np.float64)),
                "air_temp_c": (("year",), np.asarray(historical_air_temp_series, dtype=np.float64)),
                "rainfall_mm": (("year",), np.asarray(historical_rain_series, dtype=np.float64)),
            },
            coords={"year": np.asarray(historical_years, dtype=np.int64)},
        )
        valid_lst = ds["lst_c"].where(np.isfinite(ds["lst_c"]))
        hist_lst_mean = float(valid_lst.mean(skipna=True).item()) if np.isfinite(valid_lst.mean(skipna=True).item()) else ref.lst_baseline_c
        raw_std = float(valid_lst.std(ddof=1, skipna=True).item()) if len(historical_years) >= 3 else ref.lst_sigma_c
        hist_lst_std = max(0.8, raw_std) if np.isfinite(raw_std) else ref.lst_sigma_c

        if observed_lst_c is not None:
            temp_anom_c = round(float(observed_lst_c) - hist_lst_mean, 2)
            temp_z = round(temp_anom_c / hist_lst_std, 2)

        valid_rain = ds["rainfall_mm"].where(ds["rainfall_mm"] > 0)
        rain_base = (
            float(valid_rain.mean(skipna=True).item())
            if int(valid_rain.count().item()) >= 1
            else ref.rain_baseline_mm
        )
        if observed_rainfall_mm is not None and rain_base > 1e-6:
            rain_anom_pct = round(((float(observed_rainfall_mm) - rain_base) / rain_base) * 100.0, 2)

        # SPEI standardized climatic water balance: P - PET (uses Hargreaves PET when available)
        valid_air = ds["air_temp_c"].where(ds["air_temp_c"] > -50.0)
        if int(valid_rain.count().item()) >= 2 and int(valid_air.count().item()) >= 2 and observed_rainfall_mm is not None:
            if historical_pet_series and len(historical_pet_series) == len(historical_years) and any(p > 0 for p in historical_pet_series):
                pet_series = np.asarray(historical_pet_series, dtype=np.float64)
                obs_pet = observed_pet_mm if (observed_pet_mm is not None and observed_pet_mm > 0) else float(np.nanmean(pet_series))
            else:
                pet_series = np.maximum(350.0, ds["air_temp_c"].values * 48.0)
                obs_air = observed_air_temp_c if (observed_air_temp_c is not None and observed_air_temp_c > -50.0) else float(np.nanmean(ds["air_temp_c"].values))
                obs_pet = max(350.0, obs_air * 48.0)
            wb_series = ds["rainfall_mm"].values - pet_series
            wb_mean = float(np.nanmean(wb_series))
            wb_std = max(120.0, float(np.nanstd(wb_series, ddof=1)))
            obs_wb = float(observed_rainfall_mm) - obs_pet
            spei_proxy = round(float(np.clip((obs_wb - wb_mean) / wb_std, -3.0, 3.0)), 2)

        # Linear climate trend slope on air temperature if >=3 points exist
        if int(valid_air.count().item()) >= 3:
            yrs = ds["year"].values.astype(np.float64)
            temps = ds["air_temp_c"].values.astype(np.float64)
            mask = np.isfinite(temps) & (temps > -50.0)
            if int(np.count_nonzero(mask)) >= 3:
                slope_c_yr = round(float(np.polyfit(yrs[mask], temps[mask], 1)[0]), 3)
    elif observed_lst_c is not None:
        temp_anom_c = round(float(observed_lst_c) - ref.lst_baseline_c, 2)
        temp_z = round(temp_anom_c / max(0.8, ref.lst_sigma_c), 2)

    if temp_anom_c is None and rain_anom_pct is None and observed_lst_c is None:
        return ClimateAssessment(
            score=None,
            lst_c=observed_lst_c,
            air_temp_c=observed_air_temp_c,
            temp_anomaly_c=None,
            temp_z_score=None,
            rainfall_mm=observed_rainfall_mm,
            rainfall_anomaly_pct=None,
            spei_proxy_index=None,
            long_term_slope_c_per_yr=None,
            explanation=["Missing thermal LST and climate archive inputs; climate score unavailable."],
            limitations="Land Surface Temperature (radiometric skin temp) differs from 2m air temperature.",
        )

    # Convert climate anomalies into 0-100 health score (neutral anomaly -> ~75; severe +Z heat or drought -> lower)
    lst_score = normalise_higher_worse(observed_lst_c, ref.lst_baseline_c - 5.0, ref.lst_baseline_c + 10.0)
    z_score_norm = normalise_higher_worse(temp_z, -1.0, 2.8) if temp_z is not None else None
    drought_norm = normalise_higher_better(spei_proxy, -2.0, 1.5) if spei_proxy is not None else None

    parts: list[tuple[float, float]] = []
    if lst_score is not None:
        parts.append((lst_score, 0.45))
    if z_score_norm is not None:
        parts.append((z_score_norm, 0.35))
    if drought_norm is not None:
        parts.append((drought_norm, 0.20))

    score = round(clamp_0_100(sum(v * w for v, w in parts) / sum(w for _, w in parts)), 2) if parts else None

    explanation = [
        f"Landsat Thermal LST={observed_lst_c}°C vs historical baseline -> Temp Anomaly={temp_anom_c}°C, Z-score={temp_z}.",
    ]
    if observed_air_temp_c is not None and observed_rainfall_mm is not None:
        explanation.append(
            f"Open-Meteo 2m Air Temp={observed_air_temp_c}°C, Annual Rainfall={observed_rainfall_mm}mm (Anomaly={rain_anom_pct}%), SPEI-proxy={spei_proxy}."
        )

    return ClimateAssessment(
        score=score,
        lst_c=observed_lst_c,
        air_temp_c=observed_air_temp_c,
        temp_anomaly_c=temp_anom_c,
        temp_z_score=temp_z,
        rainfall_mm=observed_rainfall_mm,
        rainfall_anomaly_pct=rain_anom_pct,
        spei_proxy_index=spei_proxy,
        long_term_slope_c_per_yr=slope_c_yr,
        explanation=explanation,
        limitations=(
            "Landsat Land Surface Temperature (LST) measures skin temperature of roofs, asphalt, soil, and canopy—NOT 2m air temperature. "
            "Local multi-year urban heat anomalies do not by themselves constitute proof of global climate change."
        ),
    )


def analyze_landuse(
    *,
    built_up_ratio_pct: float | None,
    previous_built_up_ratio_pct: float | None,
    vegetation_coverage_pct: float | None,
    tree_canopy_pct: float | None,
    ref: RegionalReference,
) -> LandUseAssessment:
    """Compute contextual Land-Use Health Score (0-100) balancing built density with natural ecosystem retention."""
    expansion_pct = compute_urban_expansion_pct(previous_built_up_ratio_pct, built_up_ratio_pct)
    if built_up_ratio_pct is None:
        return LandUseAssessment(
            score=None,
            built_up_ratio_pct=None,
            urban_expansion_pct=expansion_pct,
            green_built_balance=None,
            explanation=["Missing land-cover built-up ratio; land-use score unavailable."],
            limitations="Built-up density alone does not quantify green architecture or stormwater permeability.",
        )

    built_norm = normalise_higher_worse(built_up_ratio_pct, ref.built_up_ideal_max_pct * 0.4, ref.built_up_p95_pct)
    green_ref = tree_canopy_pct if tree_canopy_pct is not None else (vegetation_coverage_pct or 0.0)
    balance = round(float(green_ref) - 0.35 * float(built_up_ratio_pct), 2)

    # Contextual bonus if a dense urban zone preserves substantial greenery (>20%)
    contextual_bonus = min(14.0, max(0.0, green_ref - 12.0) * 0.5) if built_up_ratio_pct > 45.0 else 0.0
    expansion_penalty = min(12.0, max(0.0, expansion_pct) * 0.35) if expansion_pct is not None else 0.0
    score = round(clamp_0_100((built_norm or 50.0) + contextual_bonus - expansion_penalty), 2)

    explanation = [
        f"Built-up Ratio=(Built Pixels / Valid Land Pixels)*100 = {built_up_ratio_pct:.1f}% (biome P95={ref.built_up_p95_pct}%).",
        f"Green-to-built ecological balance={balance:+.1f} (contextual urban greenery bonus=+{contextual_bonus:.1f}).",
    ]
    if expansion_pct is not None:
        explanation.append(f"Historical Urban Expansion = {expansion_pct:+.2f}% relative to baseline year.")

    return LandUseAssessment(
        score=score,
        built_up_ratio_pct=built_up_ratio_pct,
        urban_expansion_pct=expansion_pct,
        green_built_balance=balance,
        explanation=explanation,
        limitations=(
            "10m WorldCover / 30m NDBI classifications do not automatically distinguish energy-efficient or green-roofed urban districts "
            "from poorly planned impervious sprawl without street-level cadastre data."
        ),
    )
