"""Configurable scientific constants, regional reference percentiles, and prototype thresholds."""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class EHIWeights:
    """Proposed PlanetIQ prototype weights (not an internationally validated scientific standard)."""

    vegetation: float = 0.25
    water: float = 0.20
    air: float = 0.25
    climate: float = 0.20
    landuse: float = 0.10


@dataclass(frozen=True)
class EHIThresholds:
    """Configurable prototype thresholds for RED / YELLOW / GREEN stress classification."""

    red_max: float = 39.0
    yellow_max: float = 69.0


@dataclass(frozen=True)
class RegionalReference:
    """Regional and seasonal P5/P95 reference bounds to avoid cross-biome bias."""

    biome: str
    ndvi_threshold: float
    ndvi_p5: float
    ndvi_p95: float
    veg_cov_p5: float
    veg_cov_p95: float
    ndwi_threshold: float
    mndwi_threshold: float
    water_cov_p5: float
    water_cov_p95: float
    lst_baseline_c: float
    lst_sigma_c: float
    rain_baseline_mm: float
    built_up_ideal_max_pct: float
    built_up_p95_pct: float


BIOME_REFERENCES: dict[str, RegionalReference] = {
    "tropical_humid": RegionalReference(
        biome="tropical_humid",
        ndvi_threshold=0.30,
        ndvi_p5=0.05,
        ndvi_p95=0.78,
        veg_cov_p5=8.0,
        veg_cov_p95=85.0,
        ndwi_threshold=0.05,
        mndwi_threshold=0.02,
        water_cov_p5=1.0,
        water_cov_p95=45.0,
        lst_baseline_c=29.0,
        lst_sigma_c=2.4,
        rain_baseline_mm=1800.0,
        built_up_ideal_max_pct=25.0,
        built_up_p95_pct=88.0,
    ),
    "arid_semiarid": RegionalReference(
        biome="arid_semiarid",
        ndvi_threshold=0.18,
        ndvi_p5=0.01,
        ndvi_p95=0.45,
        veg_cov_p5=2.0,
        veg_cov_p95=45.0,
        ndwi_threshold=0.02,
        mndwi_threshold=0.00,
        water_cov_p5=0.2,
        water_cov_p95=18.0,
        lst_baseline_c=35.5,
        lst_sigma_c=3.0,
        rain_baseline_mm=320.0,
        built_up_ideal_max_pct=20.0,
        built_up_p95_pct=82.0,
    ),
    "temperate": RegionalReference(
        biome="temperate",
        ndvi_threshold=0.25,
        ndvi_p5=0.04,
        ndvi_p95=0.72,
        veg_cov_p5=6.0,
        veg_cov_p95=80.0,
        ndwi_threshold=0.04,
        mndwi_threshold=0.02,
        water_cov_p5=1.0,
        water_cov_p95=40.0,
        lst_baseline_c=20.5,
        lst_sigma_c=2.5,
        rain_baseline_mm=850.0,
        built_up_ideal_max_pct=28.0,
        built_up_p95_pct=85.0,
    ),
    "boreal_polar": RegionalReference(
        biome="boreal_polar",
        ndvi_threshold=0.20,
        ndvi_p5=0.02,
        ndvi_p95=0.60,
        veg_cov_p5=5.0,
        veg_cov_p95=75.0,
        ndwi_threshold=0.04,
        mndwi_threshold=0.02,
        water_cov_p5=1.5,
        water_cov_p95=50.0,
        lst_baseline_c=8.0,
        lst_sigma_c=3.2,
        rain_baseline_mm=520.0,
        built_up_ideal_max_pct=15.0,
        built_up_p95_pct=65.0,
    ),
}


def select_regional_reference(lat: float, annual_rain_mm: float | None = None) -> RegionalReference:
    """Select an appropriate regional reference profile by latitude belt and precipitation regime."""
    abs_lat = abs(lat)
    if abs_lat >= 56.0:
        return BIOME_REFERENCES["boreal_polar"]
    if abs_lat <= 26.0:
        if annual_rain_mm is not None and annual_rain_mm < 550.0:
            return BIOME_REFERENCES["arid_semiarid"]
        return BIOME_REFERENCES["tropical_humid"]
    if abs_lat <= 35.0 and annual_rain_mm is not None and annual_rain_mm < 480.0:
        return BIOME_REFERENCES["arid_semiarid"]
    return BIOME_REFERENCES["temperate"]


@dataclass(frozen=True)
class PollutantGuideline:
    """Pollutant reference guideline concentration and critical multiplier R_critical."""

    name: str
    unit: str
    guideline: float
    r_critical: float
    observation_type: str  # "ground_breathing_zone" or "satellite_column"
    source_standard: str
    averaging_period: str


POLLUTANT_GUIDELINES: dict[str, PollutantGuideline] = {
    "pm25": PollutantGuideline(
        name="PM2.5",
        unit="ug/m3",
        guideline=15.0,
        r_critical=5.0,  # 75 ug/m3 => P=100
        observation_type="ground_breathing_zone",
        source_standard="WHO 2021 Air Quality Guidelines (24-hour)",
        averaging_period="24-hour / current hourly CAMS",
    ),
    "pm10": PollutantGuideline(
        name="PM10",
        unit="ug/m3",
        guideline=45.0,
        r_critical=4.0,  # 180 ug/m3 => P=100
        observation_type="ground_breathing_zone",
        source_standard="WHO 2021 Air Quality Guidelines (24-hour)",
        averaging_period="24-hour / current hourly CAMS",
    ),
    "ground_no2": PollutantGuideline(
        name="Ground NO2",
        unit="ug/m3",
        guideline=25.0,
        r_critical=4.0,  # 100 ug/m3 => P=100
        observation_type="ground_breathing_zone",
        source_standard="WHO 2021 Air Quality Guidelines (24-hour)",
        averaging_period="24-hour / current hourly CAMS",
    ),
    "ground_so2": PollutantGuideline(
        name="Ground SO2",
        unit="ug/m3",
        guideline=40.0,
        r_critical=4.0,  # 160 ug/m3 => P=100
        observation_type="ground_breathing_zone",
        source_standard="WHO 2021 Air Quality Guidelines (24-hour)",
        averaging_period="24-hour / current hourly CAMS",
    ),
    "ground_co": PollutantGuideline(
        name="Ground CO",
        unit="ug/m3",
        guideline=4000.0,
        r_critical=3.0,  # 12000 ug/m3 => P=100
        observation_type="ground_breathing_zone",
        source_standard="WHO 2021 Air Quality Guidelines (24-hour)",
        averaging_period="24-hour / current hourly CAMS",
    ),
    "s5p_no2": PollutantGuideline(
        name="Tropospheric NO2 Column",
        unit="umol/m2",
        guideline=60.0,
        r_critical=3.5,  # 210 umol/m2 => P=100
        observation_type="satellite_column",
        source_standard="Sentinel-5P TROPOMI Column Screening Benchmark",
        averaging_period="Annual / window column mean",
    ),
    "s5p_so2": PollutantGuideline(
        name="Atmospheric SO2 Column",
        unit="umol/m2",
        guideline=80.0,
        r_critical=4.0,  # 320 umol/m2 => P=100
        observation_type="satellite_column",
        source_standard="Sentinel-5P TROPOMI Column Screening Benchmark",
        averaging_period="Annual / window column mean",
    ),
    "s5p_co": PollutantGuideline(
        name="Atmospheric CO Column",
        unit="mmol/m2",
        guideline=30.0,
        r_critical=2.0,  # 60 mmol/m2 => P=100
        observation_type="satellite_column",
        source_standard="Sentinel-5P TROPOMI Column Screening Benchmark",
        averaging_period="Annual / window column mean",
    ),
    "s5p_aerosol": PollutantGuideline(
        name="Absorbing Aerosol Index",
        unit="index",
        guideline=0.5,
        r_critical=4.0,  # AAI 2.0 => P=100
        observation_type="satellite_column",
        source_standard="Sentinel-5P TROPOMI AAI Screening Benchmark",
        averaging_period="Annual / window column mean",
    ),
}


@dataclass
class ScienceConfig:
    """Top-level configurable parameters for PlanetIQ mathematical calculations."""

    weights: EHIWeights = field(default_factory=EHIWeights)
    thresholds: EHIThresholds = field(default_factory=EHIThresholds)
    default_resolution_m: int = 30
    grid_size: int = 5
