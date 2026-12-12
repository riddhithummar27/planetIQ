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


def resolve_biome_baseline(
    *,
    lat: float,
    biome_num: int = 0,
    annual_rain_mm: float | None = None,
    mean_air_temp_c: float | None = None,
    explicit_koppen: str = "",
) -> BiomeBaseline:
    """
    Determine 1 km Köppen-Geiger + RESOLVE Ecoregion baseline for any coordinate on Earth.
    Uses RESOLVE BIOME_NUM (1-14) and NASA/ERA5 climatology with latitude fallback.
    """
    if explicit_koppen:
        for key, prof in _BIOME_PROFILES.items():
            if explicit_koppen.startswith(key) or explicit_koppen == prof.koppen_class:
                return prof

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
