"""Köppen-Geiger climate classification & RESOLVE Ecoregion baseline anchoring (Beck et al., 2023)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BiomeBaseline:
    """Ecological reference quantiles & thermal baselines for biome-normalized scoring."""

    koppen_class: str
    koppen_group: str
    description: str
    ndvi_p10: float
    ndvi_p90: float
    tree_target_pct: float
    lst_comfort_c: float
    expected_arid: bool = False


# Biome calibration profiles anchored to Köppen-Geiger & RESOLVE Ecoregions 2017
_BIOME_PROFILES: dict[str, BiomeBaseline] = {
    "Af": BiomeBaseline(
        koppen_class="Af / Am",
        koppen_group="Tropical Rainforest",
        description="Equatorial & tropical humid forest baseline",
        ndvi_p10=0.28,
        ndvi_p90=0.78,
        tree_target_pct=55.0,
        lst_comfort_c=29.5,
    ),
    "Aw": BiomeBaseline(
        koppen_class="Aw / BSh",
        koppen_group="Tropical Savanna & Monsoon",
        description="Seasonal tropical / semi-arid monsoon corridor baseline",
        ndvi_p10=0.14,
        ndvi_p90=0.56,
        tree_target_pct=28.0,
        lst_comfort_c=31.5,
    ),
    "BWh": BiomeBaseline(
        koppen_class="BWh / BWk",
        koppen_group="Arid Desert",
        description="Hyper-arid / desert oasis urban baseline",
        ndvi_p10=0.06,
        ndvi_p90=0.30,
        tree_target_pct=12.0,
        lst_comfort_c=38.0,
        expected_arid=True,
    ),
    "Cfb": BiomeBaseline(
        koppen_class="Cfa / Cfb / Csa",
        koppen_group="Temperate & Mediterranean",
        description="Humid temperate / maritime & Mediterranean baseline",
        ndvi_p10=0.18,
        ndvi_p90=0.68,
        tree_target_pct=38.0,
        lst_comfort_c=25.0,
    ),
    "ET": BiomeBaseline(
        koppen_class="Dfc / Cfc / ET",
        koppen_group="Boreal & Sub-Arctic",
        description="Sub-arctic / boreal / alpine tundra baseline",
        ndvi_p10=0.10,
        ndvi_p90=0.52,
        tree_target_pct=20.0,
        lst_comfort_c=15.0,
    ),
}


def classify_koppen_from_monthly(
    lat: float,
    monthly_temp_c: dict[int, float] | None = None,
    monthly_precip_mm: dict[int, float] | None = None,
) -> BiomeBaseline | None:
    """
    Deterministic Beck et al. (2018/2023) Koppen-Geiger climate classification from ERA5-Land
    monthly temperature (C) and precipitation (mm) — avoids unverified third-party asset IDs.
    """
    if not monthly_temp_c or not monthly_precip_mm or len(monthly_temp_c) < 6 or len(monthly_precip_mm) < 6:
        return None
    t_vals = list(monthly_temp_c.values())
    t_ann = sum(t_vals) / len(t_vals)
    t_max = max(t_vals)
    t_min = min(t_vals)
    p_ann = sum(monthly_precip_mm.values()) * (12.0 / len(monthly_precip_mm))

    # High-sun vs low-sun half-year precipitation for aridity threshold (Beck et al. 2018)
    high_sun_months = {4, 5, 6, 7, 8, 9} if lat >= 0 else {10, 11, 12, 1, 2, 3}
    p_high_sun = sum(p for m, p in monthly_precip_mm.items() if m in high_sun_months)
    p_total_obs = max(1e-6, sum(monthly_precip_mm.values()))
    high_sun_share = p_high_sun / p_total_obs
    if high_sun_share >= 0.70:
        p_thresh = 20.0 * t_ann + 280.0
    elif high_sun_share >= 0.30:
        p_thresh = 20.0 * t_ann + 140.0
    else:
        p_thresh = 20.0 * t_ann

    # Polar / Alpine / Boreal cold regimes (E, Dfc, Cfc)
    if t_max < 10.0 or t_ann < 6.0 or t_min < -3.0:
        return _BIOME_PROFILES["ET"]
    # Arid desert vs semi-arid steppe (BWh/BWk when P < 5 * P_thresh/10)
    if p_ann < 0.55 * p_thresh:
        return _BIOME_PROFILES["BWh"]
    if p_ann < p_thresh:
        return _BIOME_PROFILES["Aw"] if t_ann >= 18.0 else _BIOME_PROFILES["Cfb"]
    # Tropical A climates (T_min >= 18 C)
    if t_min >= 18.0:
        p_dry = min(monthly_precip_mm.values())
        if p_dry >= 60.0 or p_ann >= 1650.0:
            return _BIOME_PROFILES["Af"]
        return _BIOME_PROFILES["Aw"]
    return _BIOME_PROFILES["Cfb"]


def resolve_biome_baseline(
    *,
    lat: float,
    biome_num: int = 0,
    annual_rain_mm: float | None = None,
    mean_air_temp_c: float | None = None,
    explicit_koppen: str = "",
    monthly_temp_c: dict[int, float] | None = None,
    monthly_precip_mm: dict[int, float] | None = None,
) -> BiomeBaseline:
    """
    Determine 1 km Köppen-Geiger + RESOLVE Ecoregion baseline for any coordinate on Earth.
    Prefers Beck et al. deterministic rules from ERA5-Land monthly T/P when available, alongside
    RESOLVE BIOME_NUM (1-14) and NASA/ERA5 climatology fallback.
    """
    if explicit_koppen:
        for key, prof in _BIOME_PROFILES.items():
            if explicit_koppen.startswith(key) or explicit_koppen == prof.koppen_class:
                return prof

    era5_koppen = classify_koppen_from_monthly(lat, monthly_temp_c, monthly_precip_mm)
    if era5_koppen is not None:
        return era5_koppen

    # Sub-arctic / Tundra / Boreal
    if biome_num in (6, 11) or abs(lat) >= 57.0 or (mean_air_temp_c is not None and mean_air_temp_c < 8.5):
        return _BIOME_PROFILES["ET"]

    # Deserts & Xeric Shrublands
    if biome_num == 13 or (annual_rain_mm is not None and annual_rain_mm > 0.0 and annual_rain_mm < 340.0):
        return _BIOME_PROFILES["BWh"]

    # Tropical/Subtropical Moist Broadleaf Forest & Mangroves
    if biome_num in (1, 14) or (
        abs(lat) <= 18.0 and (annual_rain_mm is None or annual_rain_mm >= 1400.0)
    ):
        return _BIOME_PROFILES["Af"]

    # Tropical/Subtropical Dry Broadleaf, Savannas, Flooded Grasslands (e.g. India/Surat, Sahel)
    if biome_num in (2, 7, 9) or (abs(lat) <= 28.0 and (annual_rain_mm is None or annual_rain_mm < 1400.0)):
        return _BIOME_PROFILES["Aw"]

    return _BIOME_PROFILES["Cfb"]
