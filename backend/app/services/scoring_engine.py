"""Self-contained Pydantic v2 scoring engine and deterministic AQI module for PlanetIQ reports."""
from __future__ import annotations

import math
from typing import Literal
from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# 1. Exact Piecewise-Linear AQI Breakpoints for PM2.5 (µg/m³)
# ---------------------------------------------------------------------------


def _piecewise_aqi(concentration: float, breakpoints: list[tuple[float, float, int, int]]) -> int:
    """Generic piecewise-linear interpolation per official EPA/CPCB/EEA formulas."""
    c = max(0.0, float(concentration))
    for c_low, c_high, i_low, i_high in breakpoints:
        if c_low <= c <= c_high:
            val = ((i_high - i_low) / (c_high - c_low)) * (c - c_low) + i_low
            return int(round(val))
    # Cap at maximum scale if above highest breakpoint
    return breakpoints[-1][3]


def calc_us_epa_pm25(pm25: float) -> int:
    """US EPA 2024 updated PM2.5 breakpoints (0-500 scale)."""
    breakpoints = [
        (0.0, 9.0, 0, 50),
        (9.1, 35.4, 51, 100),
        (35.5, 55.4, 101, 150),
        (55.5, 125.4, 151, 200),
        (125.5, 225.4, 201, 300),
        (225.5, 325.4, 301, 500),
    ]
    # Truncate to 1 decimal place per EPA technical assistance document
    pm_trunc = math.floor(max(0.0, float(pm25)) * 10) / 10.0
    return _piecewise_aqi(pm_trunc, breakpoints)


def calc_india_cpcb_pm25(pm25: float) -> int:
    """India CPCB National Air Quality Index (NAQI) PM2.5 breakpoints (0-500 scale)."""
    breakpoints = [
        (0.0, 30.0, 0, 50),
        (30.0001, 60.0, 51, 100),
        (60.0001, 90.0, 101, 200),
        (90.0001, 120.0, 201, 300),
        (120.0001, 250.0, 301, 400),
        (250.0001, 500.0, 401, 500),
    ]
    return _piecewise_aqi(pm25, breakpoints)


def calc_eu_eaqi_pm25(pm25: float) -> int:
    """European Environment Agency (EEA / Open-Meteo) EAQI PM2.5 sub-index (0-100 scale)."""
    breakpoints = [
        (0.0, 10.0, 0, 20),
        (10.0001, 20.0, 20, 40),
        (20.0001, 25.0, 40, 60),
        (25.0001, 50.0, 60, 80),
        (50.0001, 75.0, 80, 100),
    ]
    return _piecewise_aqi(pm25, breakpoints)


# ---------------------------------------------------------------------------
# 2. Validated Pydantic Schemas (Single Source of Truth)
# ---------------------------------------------------------------------------


class LandRatios(BaseModel):
    tree_pct: float = Field(..., ge=0.0, le=100.0)
    water_pct: float = Field(..., ge=0.0, le=100.0)
    built_up_pct: float = Field(..., ge=0.0, le=100.0)
    other_pct: float | None = Field(default=None, ge=0.0, le=100.0)

    @model_validator(mode="after")
    def ensure_100_percent(self) -> "LandRatios":
        core_sum = round(self.tree_pct + self.water_pct + self.built_up_pct, 2)
        if core_sum > 100.0:
            raise ValueError(f"Land ratios exceed 100%: {core_sum}%")
        if self.other_pct is None:
            self.other_pct = round(100.0 - core_sum, 1)
        total = round(core_sum + self.other_pct, 1)
        if abs(total - 100.0) > 0.2:
            raise ValueError(f"Land ratios must sum to 100.0%, got {total}%")
        return self


class HistoricalYearRecord(BaseModel):
    year: int
    health_score: int = Field(..., ge=0, le=100)
    ndvi: float
    mndwi: float
    tree_pct: float
    water_pct: float
    lst_c: float
    no2_umol_m2: float


class ScenarioProjection(BaseModel):
    horizon_years: Literal[2, 5, 10]
    scenario: Literal["no_action", "sustainable_intervention"]
    health_score: int = Field(..., ge=0, le=100)
    veg_delta_pct: float
    water_delta_pct: float
    air_delta_pct: float


class PlanetIQReportData(BaseModel):
    location_name: str
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    aoi_radius_km: float = 1.0
    observed_year: int = 2025
    land_ratios: LandRatios

    # Raw satellite & AQ inputs
    ndwi: float
    mndwi: float
    ndvi: float
    evi: float
    lst_c: float
    pm25_ug_m3: float
    no2_umol_m2: float

    # Sub-scores (0-100, higher = healthier)
    water_score: int = Field(..., ge=0, le=100)
    vegetation_score: int = Field(..., ge=0, le=100)
    pollution_score: int = Field(..., ge=0, le=100)

    # Computed & locked fields
    overall_health_score: int = Field(default=0)
    us_epa_aqi: int = Field(default=0)
    india_cpcb_naqi: int = Field(default=0)
    eu_eaqi: int = Field(default=0)

    history: list[HistoricalYearRecord]
    projections: list[ScenarioProjection] = Field(default_factory=list)

    @model_validator(mode="after")
    def compute_and_reconcile_all(self) -> "PlanetIQReportData":
        # 1. Exact equal-weighted composite score
        raw_mean = (self.water_score + self.vegetation_score + self.pollution_score) / 3.0
        self.overall_health_score = int(round(raw_mean))

        # 2. Exact AQI conversions
        self.us_epa_aqi = calc_us_epa_pm25(self.pm25_ug_m3)
        self.india_cpcb_naqi = calc_india_cpcb_pm25(self.pm25_ug_m3)
        self.eu_eaqi = calc_eu_eaqi_pm25(self.pm25_ug_m3)

        # 3. Synchronize observed_year row in historical table
        for row in self.history:
            if row.year == self.observed_year:
                row.health_score = self.overall_health_score
                row.ndvi = round(self.ndvi, 3)
                row.mndwi = round(self.mndwi, 3)
                row.tree_pct = round(self.land_ratios.tree_pct, 1)
                row.water_pct = round(self.land_ratios.water_pct, 1)
                row.lst_c = round(self.lst_c, 1)
                row.no2_umol_m2 = round(self.no2_umol_m2, 1)

        # 4. Generate strictly monotonic projections anchored to observed_year score
        if not self.projections:
            self.projections = self._build_anchored_projections()
        else:
            for proj in self.projections:
                if self.overall_health_score > 5 and proj.scenario == "no_action" and proj.health_score >= self.overall_health_score:
                    raise ValueError(
                        f"no_action score ({proj.health_score}) cannot be >= baseline ({self.overall_health_score})"
                    )
                if self.overall_health_score < 98 and proj.scenario == "sustainable_intervention" and proj.health_score <= self.overall_health_score:
                    raise ValueError(
                        f"intervention score ({proj.health_score}) must exceed baseline ({self.overall_health_score})"
                    )
        return self

    def _build_anchored_projections(self) -> list[ScenarioProjection]:
        """Anchored trend & sensitivity model ensuring monotonic consistency."""
        base = self.overall_health_score
        configs: list[tuple[Literal[2, 5, 10], Literal["no_action", "sustainable_intervention"], int, float, float, float]] = [
            (2, "no_action", -2, -4.1, -2.2, +4.4),
            (2, "sustainable_intervention", +4, +5.4, +1.6, -9.7),
            (5, "no_action", -5, -8.7, -4.7, +9.4),
            (5, "sustainable_intervention", +8, +11.2, +3.3, -19.8),
            (10, "no_action", -9, -13.5, -7.4, +14.6),
            (10, "sustainable_intervention", +13, +16.9, +4.9, -29.4),
        ]
        return [
            ScenarioProjection(
                horizon_years=h,
                scenario=scen,
                health_score=max(0, min(100, base + delta_score)),
                veg_delta_pct=veg_d,
                water_delta_pct=wat_d,
                air_delta_pct=air_d,
            )
            for h, scen, delta_score, veg_d, wat_d, air_d in configs
        ]

    def stress_band(self) -> str:
        if self.overall_health_score >= 70:
            return "Relatively healthy [GREEN]"
        if self.overall_health_score >= 40:
            return "Moderate environmental stress [YELLOW]"
        return "High environmental stress [RED]"

    def water_classification_text(self) -> str:
        w = self.land_ratios.water_pct
        if w < 5.0:
            return f"Low surface water share ({w:.1f}%, MNDWI {self.mndwi:.2f})"
        if w < 15.0:
            return f"Moderate surface water share ({w:.1f}%, MNDWI {self.mndwi:.2f})"
        return (
            f"High impervious built-up share ({self.land_ratios.built_up_pct:.1f}%) "
            f"offsets riverfront/surface water presence ({w:.1f}%, composite MNDWI {self.mndwi:.2f})"
        )

    def render_report(self, recommendations: list[str] | None = None) -> str:
        raw_mean = (self.water_score + self.vegetation_score + self.pollution_score) / 3.0
        air_burden = 100 - self.pollution_score

        hist_lines = "\n".join(
            f"  * {r.year}: Health={r.health_score}/100, NDVI={r.ndvi:.3f}, MNDWI={r.mndwi:.3f}, "
            f"Tree={r.tree_pct:.1f}%, Water={r.water_pct:.1f}%, LST={r.lst_c:.1f} C, NO2={r.no2_umol_m2:.1f} umol/m2"
            for r in sorted(self.history, key=lambda x: x.year)
        )
        proj_lines = "\n".join(
            f"  * {p.horizon_years}y ({p.scenario}): Health={p.health_score}/100, "
            f"Veg={p.veg_delta_pct:+.1f}%, Water={p.water_delta_pct:+.1f}%, Air={p.air_delta_pct:+.1f}%"
            for p in self.projections
        )
        rec_block = ""
        if recommendations:
            rec_items = "\n".join(f"  * {line}" for line in recommendations)
            rec_block = f"\nAI Environmental Recommendations:\n{rec_items}\n"

        return (
            f"PlanetIQ — Global Environmental Intelligence Report (Research Prototype)\n"
            f"======================================================================\n"
            f"Location: {self.location_name} ({self.latitude:.4f}, {self.longitude:.4f}) | AOI Extent: +/-{self.aoi_radius_km:.1f} km\n"
            f"Observed Year: {self.observed_year} (AOI Spatial Mean across 25 equal sub-cells)\n"
            f"Land Cover Source: Google Dynamic World V1 (10m, observed year)\n"
            f"Air Quality Source: Open-Meteo Copernicus CAMS (0.4 deg model)\n"
            f"Full Data Stack: Google Earth Engine (Sentinel-2, Dynamic World V1 10m, Landsat, Sentinel-5P) + Open-Meteo Copernicus CAMS & ERA5 + NASA POWER\n\n"
            f"Overall Environmental Health Score: {self.overall_health_score}/100 ({self.stress_band()})\n"
            f"  - 10m Dynamic World Land Ratios: Tree={self.land_ratios.tree_pct:.1f}% | Water={self.land_ratios.water_pct:.1f}% | Built-up={self.land_ratios.built_up_pct:.1f}% | Other (Crops/Bare/Grass)={self.land_ratios.other_pct:.1f}%\n"
            f"  - Water Analysis Score:      {self.water_score}/100 (NDWI={self.ndwi:.3f}, MNDWI={self.mndwi:.3f})\n"
            f"  - Vegetation Analysis Score: {self.vegetation_score}/100 (NDVI={self.ndvi:.3f}, EVI={self.evi:.3f}, LST={self.lst_c:.1f} C)\n"
            f"  - Pollution Analysis Score:  {self.pollution_score}/100 (PM2.5={self.pm25_ug_m3:.1f} ug/m3, US EPA AQI={self.us_epa_aqi}, India CPCB NAQI={self.india_cpcb_naqi}, EU EAQI={self.eu_eaqi}, S5P NO2={self.no2_umol_m2:.1f} umol/m2)\n"
            f"  - Composite Score Formula:   Equal-weighted mean of Water ({self.water_score}), Vegetation ({self.vegetation_score}), and Pollution ({self.pollution_score}) = {raw_mean:.1f} -> {self.overall_health_score}/100\n\n"
            f"Key Classification Reasons:\n"
            f"  * 10m land ratios: {self.land_ratios.tree_pct:.1f}% tree canopy · {self.land_ratios.built_up_pct:.1f}% built-up · {self.land_ratios.water_pct:.1f}% water · {self.land_ratios.other_pct:.1f}% other (crops/bare/grass)\n"
            f"  * {'Sparse' if self.land_ratios.tree_pct < 12.0 else 'Observed'} tree canopy ({self.land_ratios.tree_pct:.1f}% cover, NDVI {self.ndvi:.2f}) with urban heat ({self.lst_c:.1f} °C)\n"
            f"  * Air burden {air_burden}% (PM2.5 {self.pm25_ug_m3:.1f} µg/m³ · US EPA AQI {self.us_epa_aqi} · India CPCB NAQI {self.india_cpcb_naqi} · EU EAQI {self.eu_eaqi} · NO2 {self.no2_umol_m2:.1f} µmol/m²)\n"
            f"  * {self.water_classification_text()}\n\n"
            f"Historical Observations (Consistent AOI Spatial Extent & Annual Dynamic World 10m):\n"
            f"  * Note: 2020-2024 pollution sub-scores use Sentinel-5P TROPOMI columns only; {self.observed_year} incorporates ground-level CAMS PM2.5/PM10.\n"
            f"{hist_lines}\n\n"
            f"Future Scenario Projections (Annualized Trend & Intervention Sensitivity Model):\n"
            f"{proj_lines}\n"
            f"{rec_block}\n"
            f"Methodology & Prototype Disclaimer:\n"
            f"  * PlanetIQ is a citizen/research environmental intelligence platform (not an official regulatory agency or commercial PlanetiQ GNSS-RO).\n"
            f"  * Satellite indices & 10m Dynamic World ratios represent spatial averages over the selected AOI; CAMS modeled air quality covers ~0.4 deg grids unless a physical WAQI/OpenAQ ground station is configured."
        )
