# PlanetIQ Scientific & Geospatial Guardrails

Every future modification to PlanetIQ's satellite ingestion, air quality calibration, scoring engine, forecasting, UI, or PDF report generation MUST strictly enforce the following invariants:

1. **Zero Cross-Year Methodology Mixing:**
   - Never inject Copernicus CAMS surface PM2.5 or static baselines (such as `projects/meta-forest-monitoring-okw37/assets/CanopyHeight`, a static 2018–2020 mosaic) into only part of the multi-year (`2020–2025`) historical series.
   - Evaluate multi-year composite Health Scores uniformly on `consistent_satellite_2020_2025` (Sentinel-2 + Landsat + Sentinel-5P OFFL) and explicitly flag `2020` (`is_covid_anomaly = True`) so lockdown drops are excluded from default trend fits.

2. **Mandatory Biome, Rural UHI & ERA5-Land Hydrology Normalization:**
   - Never judge NDVI, EVI, tree canopy, or raw surface temperature against fixed global cutoffs. Anchor every AOI to its deterministic Köppen-Geiger climate class (Beck et al. rules from ERA5-Land monthly T/P) and `RESOLVE/ECOREGIONS/2017` biome, and score heat via rural non-urban buffer `ΔLST`.
   - Mask ocean/marine pixels, suppress building/canopy shadow false-positive water, skip Landsat L2SR-only scenes (`PROCESSING_LEVEL == "L2SP"` required for `ST_B10`), and compute ERA5-Land water balance strictly as `P_mm = total_precipitation_sum * 1000` minus `ET_mm = max(0, -total_evaporation_sum * 1000)` (accounting for ERA5-Land's negative sign for outgoing evaporation).

3. **Mandatory 2024–2025 Regulatory AQI & Chronic Exposure Separation:**
   - Use deterministic piecewise-linear breakpoints: May 2024 US EPA PM2.5, official continuous India CPCB NAQI (`30–60 -> 50–100`, `60–90 -> 100–200`, `250–380 -> 400–500`), and Revised 2024 EEA EU EAQI (`0–5, 5–15, 15–50, 50–90, 90–140, >140`).
   - Always report annual PM2.5 exposure as ratios against the WHO 2021 guideline (`5.0 µg/m³`) and national annual standards (`40.0 µg/m³` in India), and label annual-derived AQIs explicitly as `"24h-equivalent"`.

4. **Mandatory Ground Calibration Provenance, Confidence Tiers & Honest Forecasts:**
   - Never pull winter-weighted rolling `past_days` windows for annual Open-Meteo CAMS averages; fetch full calendar years (`start_date`/`end_date`), stay within OpenAQ v3 `/v3/locations` limits (`radius <= 25000` m or `bbox` for `<= 50` km), and assign strict Confidence Tiers (`High`: station `<= 15 km` with `>= 75%` coverage; `Medium`: station `15–50 km` `>= 75%` or `cams_europe` 11 km; `Low`: uncalibrated `cams_global` 45 km only).
   - Never reintroduce `1 - exp(-kt)` trend multipliers or tie micro-AOI tree planting to regional airshed PM2.5 cuts; display Open-Meteo / Copernicus CAMS `CC BY 4.0` attribution in both UI and PDF reports.

5. **Mandatory Backtested, Damped & CMIP6-Coupled Decadal Projections:**
   - Never fit raw linear slopes for 5–10 year decadal horizons from fewer than 10 years (`< 10y`) of historical data; always use the 20-year MODIS (`MOD13Q1`, `MOD11A2`) + ERA5-Land secular backbone anchored at `t = 0` to 10m/30m observations, apply damped drift (`phi` in `[0.80, 0.92]`), and couple verified `NASA/GDDP-CMIP6` (`historical`, `ssp245`, `ssp585`) multi-model delta forcing.
   - Maintain strict monotonic 3-track additive ordering (`sustainable_intervention >= baseline_drift >= high_stress`) at `+2y`, `+5y`, and `+10y`, quantify empirical error via leakage-free rolling-origin hindcast MAE/RMSE and split-conformal 80%/90% intervals (`width_10y >= width_5y >= width_2y`), and surface an honest Reliability Badge (`High`/`Medium`/`Low`) — never claim "100% accuracy" in UI or report copy.
