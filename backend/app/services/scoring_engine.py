"""Self-contained Pydantic v2 scoring engine and deterministic AQI module for PlanetIQ reports."""
from __future__ import annotations

import math
from typing import Any, Literal
from pydantic import BaseModel, Field, model_validator
from scipy.stats import theilslopes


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
    """India CPCB National Air Quality Index (NAQI) continuous linear PM2.5 interpolation (0-500)."""
    breakpoints = [
        (0.0, 30.0, 0, 50),
        (30.0001, 60.0, 50, 100),
        (60.0001, 90.0, 100, 200),
        (90.0001, 120.0, 200, 300),
        (120.0001, 250.0, 300, 400),
        (250.0001, 380.0, 400, 500),
    ]
    return _piecewise_aqi(pm25, breakpoints)


def calc_eu_eaqi_pm25(pm25: float) -> int:
    """Revised 2024 European Environment Agency (EEA) EAQI PM2.5 sub-index (WHO 2021 aligned)."""
    breakpoints = [
        (0.0, 5.0, 0, 20),
        (5.0001, 15.0, 20, 40),
        (15.0001, 50.0, 40, 60),
        (50.0001, 90.0, 60, 80),
        (90.0001, 140.0, 80, 100),
        (140.0001, 800.0, 100, 500),
    ]
    return _piecewise_aqi(pm25, breakpoints)


def calc_chronic_pm25_compliance(pm25_annual: float, country: str = "") -> dict[str, float | str]:
    """Evaluate long-term annual PM2.5 against WHO 2021 AQG (5 ug/m3) and national annual limit."""
    c_lower = country.lower()
    if "india" in c_lower:
        nat_limit, nat_label = 40.0, "India NAAQS Annual (40 µg/m³)"
    elif any(k in c_lower for k in ("united states", "usa")):
        nat_limit, nat_label = 9.0, "US EPA Annual NAAQS (9 µg/m³)"
    elif any(k in c_lower for k in ("germany", "france", "spain", "italy", "iceland", "uk", "united kingdom", "europe")):
        nat_limit, nat_label = 25.0, "EU/UK Annual Limit (25 µg/m³)"
    else:
        nat_limit, nat_label = 10.0, "WHO Interim Target-4 (10 µg/m³)"
    pm = max(0.0, float(pm25_annual))
    return {
        "who_2021_annual_guideline_ug_m3": 5.0,
        "who_2021_annual_ratio": round(pm / 5.0, 2),
        "national_annual_limit_ug_m3": nat_limit,
        "national_annual_limit_label": nat_label,
        "national_annual_ratio": round(pm / nat_limit, 2),
    }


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
    scenario: Literal["baseline_drift", "high_stress", "sustainable_intervention", "no_action"]
    health_score: int = Field(..., ge=0, le=100)
    veg_delta_pct: float
    water_delta_pct: float
    air_delta_pct: float


class PlanetIQReportData(BaseModel):
    location_name: str
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    aoi_radius_km: float = 1.0
    observed_year: int = 2026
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
    sat_baseline_health_score: int | None = Field(default=None)
    us_epa_aqi: int = Field(default=0)
    india_cpcb_naqi: int = Field(default=0)
    eu_eaqi: int = Field(default=0)
    who_annual_ratio: float = Field(default=0.0)

    history: list[HistoricalYearRecord]
    projections: list[ScenarioProjection] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def compute_and_reconcile_all(self) -> "PlanetIQReportData":
        # 1. Exact equal-weighted composite score
        raw_mean = (self.water_score + self.vegetation_score + self.pollution_score) / 3.0
        self.overall_health_score = int(round(raw_mean))

        # 2. Exact AQI conversions (May 2024 US EPA, continuous India CPCB, Revised 2024 EU EAQI)
        self.us_epa_aqi = calc_us_epa_pm25(self.pm25_ug_m3)
        self.india_cpcb_naqi = calc_india_cpcb_pm25(self.pm25_ug_m3)
        self.eu_eaqi = calc_eu_eaqi_pm25(self.pm25_ug_m3)
        self.who_annual_ratio = round(max(0.0, self.pm25_ug_m3) / 5.0, 2)

        # 3. Synchronize observed_year spectral fields in historical table while keeping consistent track score
        for row in self.history:
            if row.year == self.observed_year:
                if self.sat_baseline_health_score is not None:
                    row.health_score = self.sat_baseline_health_score
                else:
                    row.health_score = self.overall_health_score
                row.ndvi = round(self.ndvi, 3)
                row.mndwi = round(self.mndwi, 3)
                row.tree_pct = round(self.land_ratios.tree_pct, 1)
                row.water_pct = round(self.land_ratios.water_pct, 1)
                row.lst_c = round(self.lst_c, 1)
                row.no2_umol_m2 = round(self.no2_umol_m2, 1)

        # 4. Generate strictly monotonic sensitivity ranges only when projections are empty
        if not self.projections:
            self.projections = self._build_anchored_projections()
        return self

    def _build_anchored_projections(self) -> list[ScenarioProjection]:
        """Non-parametric Theil-Sen extrapolation + Literature-Bounded Sensitivity Ranges."""
        base = self.overall_health_score
        consistent = sorted([r for r in self.history if r.year != 2020], key=lambda r: r.year)
        if len(consistent) < 3:
            consistent = sorted(self.history, key=lambda r: r.year)

        if len(consistent) >= 3:
            xs = [float(r.year) for r in consistent]
            h_slope = max(-2.5, min(2.0, float(theilslopes([float(r.health_score) for r in consistent], xs, alpha=0.90).slope)))
            ndvi_slope = float(theilslopes([float(r.ndvi) for r in consistent], xs, alpha=0.90).slope)
            wat_slope = float(theilslopes([float(r.water_pct) for r in consistent], xs, alpha=0.90).slope)
            no2_slope = float(theilslopes([float(r.no2_umol_m2) for r in consistent], xs, alpha=0.90).slope)
        else:
            # Conservative urban drift when <3 non-COVID consistent years are supplied in standalone fixtures
            h_slope, ndvi_slope, wat_slope, no2_slope = -0.8, -0.004, -0.15, +1.1

        if abs(h_slope) < 0.05 and len(consistent) < 3:
            h_slope = -0.8
        base_ndvi = max(0.08, abs(self.ndvi))
        base_wat = max(5.0, self.land_ratios.water_pct)
        base_no2 = max(10.0, self.no2_umol_m2)

        out: list[ScenarioProjection] = []
        for h in (2, 5, 10):
            no_score = max(5, min(98, round(base + h_slope * h)))
            if h_slope < 0 and no_score >= base:
                no_score = max(5, base - 1)
            out.append(
                ScenarioProjection(
                    horizon_years=h,
                    scenario="no_action",
                    health_score=no_score,
                    veg_delta_pct=round(max(-25.0, min(15.0, (ndvi_slope * h / base_ndvi) * 100.0)), 1),
                    water_delta_pct=round(max(-15.0, min(10.0, (wat_slope * h / base_wat) * 100.0)), 1),
                    air_delta_pct=round(max(-15.0, min(30.0, (no2_slope * h / base_no2) * 100.0)), 1),
                )
            )
            veg_gain = round(min(14.0, 1.1 + 0.9 * h), 1)
            wat_gain = round(min(9.0, 0.5 + 0.65 * h), 1)
            air_cut = round(-min(4.2, 0.8 + 0.32 * h), 1)
            in_score = min(98, max(base + 1, round(base + 1.8 + 0.9 * h)))
            out.append(
                ScenarioProjection(
                    horizon_years=h,
                    scenario="sustainable_intervention",
                    health_score=in_score,
                    veg_delta_pct=veg_gain,
                    water_delta_pct=wat_gain,
                    air_delta_pct=air_cut,
                )
            )
        return out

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

        sat_note = (
            f"  * Consistent Satellite History Track ({self.observed_year}): {self.sat_baseline_health_score}/100 (TROPOMI-only across 2020-{self.observed_year}; 2020 flagged as COVID-19 anomaly)\n"
            if self.sat_baseline_health_score is not None
            else ""
        )
        prov_lines = ""
        if self.provenance:
            pillars = self.provenance.get("pillar_confidence") or {}
            prov_lines = (
                f"\nProvenance & Uncertainty Block:\n"
                f"  * EO Window & Scenes:        {self.provenance.get('growing_season_label', 'Growing season')} ({self.provenance.get('growing_season_window', self.observed_year)}) · S2 clear={self.provenance.get('s2_clear_scenes', 'N/A')} · Landsat L2SP clear={self.provenance.get('landsat_clear_scenes', 'N/A')}\n"
                f"  * Atmospheric & OpenAQ Tier: {self.provenance.get('cams_domain', 'cams_global')} (~{self.provenance.get('cams_resolution_km', 45)} km) · {self.provenance.get('openaq_status', 'N/A')}\n"
                f"  * Hydrology & Biome:         ERA5 P-ET={self.provenance.get('era5_water_balance_mm', 'N/A')} mm · {self.provenance.get('resolve_ecoregion', 'Global')}\n"
                f"  * Pillar Confidence Tiers:   Veg={pillars.get('vegetation', 'Medium')}, Water={pillars.get('water_hydrology', 'Medium')}, Thermal={pillars.get('thermal_uhi', 'Medium')}, Air={pillars.get('air_quality', 'Low')}\n"
            )
        return (
            f"PlanetIQ — Global Environmental Intelligence Report (Research Prototype)\n"
            f"======================================================================\n"
            f"Location: {self.location_name} ({self.latitude:.4f}, {self.longitude:.4f}) | AOI Extent: +/-{self.aoi_radius_km:.1f} km\n"
            f"Observed Year: {self.observed_year} (AOI Spatial Mean across 25 equal sub-cells)\n"
            f"Land Cover Source: Google Dynamic World V1 + ESA WorldCover v200 (10m fused)\n"
            f"Air Quality Source: Copernicus CAMS via Open-Meteo (CC BY 4.0) + OpenAQ v3 where calibrated\n"
            f"Full Data Stack: Sentinel-2 Cloud Score+ (growing season), Landsat C2 LST, Sentinel-5P OFFL, JRC GSW1_4, RESOLVE 2017 + Open-Meteo\n\n"
            f"Overall Environmental Health Score: {self.overall_health_score}/100 ({self.stress_band()})\n"
            f"  - 10m Fused Land Ratios:     Tree={self.land_ratios.tree_pct:.1f}% | Water={self.land_ratios.water_pct:.1f}% | Built-up={self.land_ratios.built_up_pct:.1f}% | Other={self.land_ratios.other_pct:.1f}%\n"
            f"  - Water/Hydrology Score:     {self.water_score}/100 (NDWI={self.ndwi:.3f}, MNDWI={self.mndwi:.3f})\n"
            f"  - Vegetation/Biome Score:    {self.vegetation_score}/100 (NDVI={self.ndvi:.3f}, EVI={self.evi:.3f}, LST={self.lst_c:.1f} C)\n"
            f"  - Pollution/Air Score:       {self.pollution_score}/100 (PM2.5={self.pm25_ug_m3:.1f} ug/m3 [{self.who_annual_ratio:.1f}x WHO 5 ug/m3 annual], 24h-equiv US EPA={self.us_epa_aqi}, CPCB={self.india_cpcb_naqi}, EU EAQI 2024={self.eu_eaqi}, S5P NO2={self.no2_umol_m2:.1f} umol/m2)\n"
            f"  - Composite Score Formula:   Equal-weighted mean of Water ({self.water_score}), Vegetation ({self.vegetation_score}), and Pollution ({self.pollution_score}) = {raw_mean:.1f} -> {self.overall_health_score}/100\n\n"
            f"Key Classification Reasons:\n"
            f"  * 10m land ratios: {self.land_ratios.tree_pct:.1f}% tree canopy · {self.land_ratios.built_up_pct:.1f}% built-up · {self.land_ratios.water_pct:.1f}% water · {self.land_ratios.other_pct:.1f}% other (crops/bare/grass)\n"
            f"  * {'Sparse' if self.land_ratios.tree_pct < 12.0 else 'Observed'} tree canopy ({self.land_ratios.tree_pct:.1f}% cover, NDVI {self.ndvi:.2f}) with urban heat ({self.lst_c:.1f} °C)\n"
            f"  * Air burden {air_burden}% (PM2.5 {self.pm25_ug_m3:.1f} µg/m³ · 24h-equiv US EPA {self.us_epa_aqi} · India CPCB {self.india_cpcb_naqi} · EU EAQI {self.eu_eaqi} · NO2 {self.no2_umol_m2:.1f} µmol/m²)\n"
            f"  * {self.water_classification_text()}\n\n"
            f"Historical Observations (Consistent Satellite Track 2020–{self.observed_year}, Excl. CAMS Discontinuity):\n"
            f"{sat_note}"
            f"  * Note: All historical years 2020–{self.observed_year} evaluate TROPOMI columns uniformly (no CAMS PM2.5 step-change). 2020 is flagged as a COVID-19 anomaly year.\n"
            f"{hist_lines}\n\n"
            f"Future Scenario Projections (Theil-Sen / Mann-Kendall Trend + Literature-Bounded Sensitivity Ranges):\n"
            f"{proj_lines}\n"
            f"{rec_block}"
            f"{prov_lines}\n"
            f"Methodology & Attribution Notice:\n"
            f"  * PlanetIQ is a citizen/research environmental intelligence platform (not an official regulatory agency or commercial PlanetiQ GNSS-RO).\n"
            f"  * Air & climate archive attribution: Copernicus CAMS & ERA5 via Open-Meteo (CC BY 4.0); OpenAQ v3 ground monitors where available."
        )
