"""Free Air Quality (Open-Meteo CAMS, optional WAQI/OpenAQ stations, US EPA AQI & India CPCB NAQI) & Climate Archive."""
from datetime import date, datetime, timezone
import math
import time
import httpx
from pydantic import BaseModel
from app.config import settings
from app.services.scoring_engine import calc_chronic_pm25_compliance

OPEN_METEO_AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
NASA_POWER_DAILY_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
OPENAQ_LOCATIONS_URL = "https://api.openaq.org/v3/locations"

_AQ_CACHE: dict[str, tuple[float, "GroundAirQuality"]] = {}
_AQ_CACHE_TTL_SEC = 1800.0


def _piecewise_aqi(val: float, breakpoints: list[tuple[float, float, int, int]]) -> float:
    """Compute piecewise linear AQI sub-index using standard environmental breakpoints."""
    v = max(0.0, float(val))
    for bp_lo, bp_hi, i_lo, i_hi in breakpoints:
        if v <= bp_hi:
            if v < bp_lo:
                v = bp_lo
            span = max(1e-9, bp_hi - bp_lo)
            return ((i_hi - i_lo) / span) * (v - bp_lo) + i_lo
    return float(breakpoints[-1][3])


def compute_us_epa_aqi(
    pm2_5: float,
    pm10: float = 0.0,
    no2_ugm3: float = 0.0,
    so2_ugm3: float = 0.0,
    co_ugm3: float = 0.0,
) -> float:
    """Compute official US EPA AQI (0-500) using 2024 PM2.5, PM10, NO2, SO2, and CO breakpoints."""
    # US EPA 2024 PM2.5 rule truncates to 0.1 ug/m3 prior to lookup
    pm25_trunc = math.floor(max(0.0, float(pm2_5)) * 10.0 + 1e-9) / 10.0
    pm25_bp = [
        (0.0, 9.0, 0, 50),
        (9.1, 35.4, 51, 100),
        (35.5, 55.4, 101, 150),
        (55.5, 125.4, 151, 200),
        (125.5, 225.4, 201, 300),
        (225.5, 325.4, 301, 500),
    ]
    pm10_trunc = math.floor(max(0.0, float(pm10)))
    pm10_bp = [
        (0.0, 54.0, 0, 50),
        (55.0, 154.0, 51, 100),
        (155.0, 254.0, 101, 150),
        (255.0, 354.0, 151, 200),
        (355.0, 424.0, 201, 300),
        (425.0, 604.0, 301, 500),
    ]
    # Convert ug/m3 at standard pressure/temp: NO2 ppb ~= ugm3/1.88, SO2 ppb ~= ugm3/2.62, CO ppm ~= ugm3/1145
    no2_ppb = max(0.0, no2_ugm3 / 1.88)
    so2_ppb = max(0.0, so2_ugm3 / 2.62)
    co_ppm = max(0.0, co_ugm3 / 1145.0)
    no2_bp = [(0.0, 53.0, 0, 50), (54.0, 100.0, 51, 100), (101.0, 360.0, 101, 150), (361.0, 649.0, 151, 200)]
    so2_bp = [(0.0, 35.0, 0, 50), (36.0, 75.0, 51, 100), (76.0, 185.0, 101, 150), (186.0, 304.0, 151, 200)]
    co_bp = [(0.0, 4.4, 0, 50), (4.5, 9.4, 51, 100), (9.5, 12.4, 101, 150), (12.5, 15.4, 151, 200)]

    sub_indices = [
        _piecewise_aqi(pm25_trunc, pm25_bp),
        _piecewise_aqi(pm10_trunc, pm10_bp),
        _piecewise_aqi(no2_ppb, no2_bp),
        _piecewise_aqi(so2_ppb, so2_bp),
        _piecewise_aqi(co_ppm, co_bp),
    ]
    return round(min(500.0, max(sub_indices)), 0)


def compute_india_cpcb_naqi(
    pm2_5: float,
    pm10: float = 0.0,
    no2_ugm3: float = 0.0,
    so2_ugm3: float = 0.0,
    co_ugm3: float = 0.0,
) -> float:
    """Compute official India CPCB National Air Quality Index (NAQI, 0-500) via continuous interpolation."""
    pm25_bp = [
        (0.0, 30.0, 0, 50),
        (30.0, 60.0, 50, 100),
        (60.0, 90.0, 100, 200),
        (90.0, 120.0, 200, 300),
        (120.0, 250.0, 300, 400),
        (250.0, 380.0, 400, 500),
    ]
    pm10_bp = [
        (0.0, 50.0, 0, 50),
        (50.0, 100.0, 50, 100),
        (100.0, 250.0, 100, 200),
        (250.0, 350.0, 200, 300),
        (350.0, 430.0, 300, 400),
        (430.0, 510.0, 400, 500),
    ]
    no2_bp = [
        (0.0, 40.0, 0, 50),
        (40.0, 80.0, 50, 100),
        (80.0, 180.0, 100, 200),
        (180.0, 280.0, 200, 300),
        (280.0, 400.0, 300, 400),
        (400.0, 520.0, 400, 500),
    ]
    so2_bp = [
        (0.0, 40.0, 0, 50),
        (40.0, 80.0, 50, 100),
        (80.0, 380.0, 100, 200),
        (380.0, 800.0, 200, 300),
        (800.0, 1600.0, 300, 400),
        (1600.0, 2400.0, 400, 500),
    ]
    co_mgm3 = max(0.0, co_ugm3 / 1000.0)
    co_bp = [
        (0.0, 1.0, 0, 50),
        (1.0, 2.0, 50, 100),
        (2.0, 10.0, 100, 200),
        (10.0, 17.0, 200, 300),
        (17.0, 34.0, 300, 400),
        (34.0, 51.0, 400, 500),
    ]
    sub_indices = [
        _piecewise_aqi(pm2_5, pm25_bp),
        _piecewise_aqi(pm10, pm10_bp),
        _piecewise_aqi(no2_ugm3, no2_bp),
        _piecewise_aqi(so2_ugm3, so2_bp),
        _piecewise_aqi(co_mgm3, co_bp),
    ]
    return round(min(500.0, max(sub_indices)), 0)


def compute_eu_eaqi(
    pm2_5: float,
    pm10: float = 0.0,
    no2_ugm3: float = 0.0,
    so2_ugm3: float = 0.0,
) -> float:
    """Compute Revised 2024 European Air Quality Index (EU EAQI) using WHO 2021-aligned EEA bands."""
    pm25_bp = [
        (0.0, 5.0, 0, 20),
        (5.0, 15.0, 20, 40),
        (15.0, 50.0, 40, 60),
        (50.0, 90.0, 60, 80),
        (90.0, 140.0, 80, 100),
        (140.0, 800.0, 100, 500),
    ]
    pm10_bp = [
        (0.0, 15.0, 0, 20),
        (15.0, 45.0, 20, 40),
        (45.0, 120.0, 40, 60),
        (120.0, 195.0, 60, 80),
        (195.0, 270.0, 80, 100),
        (270.0, 1200.0, 100, 500),
    ]
    no2_bp = [
        (0.0, 40.0, 0, 20),
        (40.0, 90.0, 20, 40),
        (90.0, 120.0, 40, 60),
        (120.0, 230.0, 60, 80),
        (230.0, 340.0, 80, 100),
        (340.0, 1000.0, 100, 500),
    ]
    so2_bp = [
        (0.0, 100.0, 0, 20),
        (100.0, 200.0, 20, 40),
        (200.0, 350.0, 40, 60),
        (350.0, 500.0, 60, 80),
        (500.0, 750.0, 80, 100),
        (750.0, 1250.0, 100, 500),
    ]
    sub_indices = [
        _piecewise_aqi(pm2_5, pm25_bp),
        _piecewise_aqi(pm10, pm10_bp),
        _piecewise_aqi(no2_ugm3, no2_bp),
        _piecewise_aqi(so2_ugm3, so2_bp),
    ]
    return round(min(500.0, max(sub_indices)), 0)


def eu_eaqi_category(eu_aqi: float) -> str:
    if eu_aqi <= 20:
        return "Good (EU EAQI)"
    if eu_aqi <= 40:
        return "Fair (EU EAQI)"
    if eu_aqi <= 60:
        return "Moderate (EU EAQI)"
    if eu_aqi <= 80:
        return "Poor (EU EAQI)"
    if eu_aqi <= 100:
        return "Very Poor (EU EAQI)"
    return "Extremely Poor (EU EAQI)"


def _epa_category(us_aqi: float) -> str:
    if us_aqi <= 50:
        return "Good (US EPA)"
    if us_aqi <= 100:
        return "Moderate (US EPA)"
    if us_aqi <= 150:
        return "Unhealthy for Sensitive Groups (US EPA)"
    if us_aqi <= 200:
        return "Unhealthy (US EPA)"
    if us_aqi <= 300:
        return "Very Unhealthy (US EPA)"
    return "Hazardous (US EPA)"


class GroundAirQuality(BaseModel):
    """Full-year or ground-calibrated surface air quality observations + provenance metadata."""

    pm2_5: float = 18.0
    pm10: float = 30.0
    european_aqi: float = 45.0
    eu_eaqi_category: str = "Moderate (EU EAQI)"
    us_epa_aqi: float = 65.0
    india_cpcb_naqi: float = 40.0
    aqi_category: str = "Moderate (US EPA)"
    aqi_basis: str = "24h-equivalent from full-year mean"
    nitrogen_dioxide: float = 20.0
    sulphur_dioxide: float = 8.0
    carbon_monoxide: float = 300.0
    observed_time: str = ""
    averaging_period: str = "Full calendar-year Copernicus CAMS hourly mean"
    source_label: str = "Open-Meteo Copernicus CAMS (CC BY 4.0)"
    cams_domain: str = "cams_global"
    cams_resolution_km: float = 45.0
    cams_snapped_lat: float | None = None
    cams_snapped_lon: float | None = None
    openaq_station_name: str = ""
    openaq_distance_km: float | None = None
    openaq_coverage_pct: float | None = None
    openaq_status: str = "Not queried"
    aq_confidence_tier: str = "Low"
    who_2021_annual_ratio: float = 0.0
    national_annual_limit_ug_m3: float = 10.0
    national_annual_limit_label: str = "WHO Interim Target-4 (10 µg/m³)"
    national_annual_ratio: float = 0.0
    attribution: str = "Copernicus CAMS via Open-Meteo (CC BY 4.0); OpenAQ v3 where available"


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def _bbox_around_km(lat: float, lon: float, radius_km: float) -> str:
    """Return minLon,minLat,maxLon,maxLat bbox around (lat, lon) to avoid OpenAQ v3 radius=25000m cap."""
    d_lat = radius_km / 111.32
    cos_lat = max(0.15, math.cos(math.radians(lat)))
    d_lon = radius_km / (111.32 * cos_lat)
    min_lon = max(-180.0, lon - d_lon)
    max_lon = min(180.0, lon + d_lon)
    min_lat = max(-90.0, lat - d_lat)
    max_lat = min(90.0, lat + d_lat)
    return f"{min_lon:.5f},{min_lat:.5f},{max_lon:.5f},{max_lat:.5f}"


def _infer_cams_domain(lat: float, lon: float) -> tuple[str, float]:
    """Identify whether Open-Meteo routes coordinates to CAMS Europe (0.1 deg) or CAMS Global (0.4 deg)."""
    if 30.0 <= lat <= 72.0 and -25.0 <= lon <= 45.0:
        return "cams_europe", 11.0
    return "cams_global", 45.0


def fuse_openaq_with_cams(
    cams_pm25: float,
    stations: list[dict],
    cams_domain: str = "cams_global",
) -> tuple[float, str, float | None, float | None, str]:
    """
    Apply distance-weighted bias correction (STARQ-style) to CAMS prior using verified
    ground stations meeting >= 75% temporal completeness within 50 km.
    Confidence Tiers:
      - High:   ground station <= 15 km with >= 75% annual daily coverage
      - Medium: ground bias-corrected 15-50 km OR CAMS Europe (0.1 deg / 11 km)
      - Low:    uncalibrated CAMS Global (0.4 deg / 45 km) only
    """
    default_tier = "Medium" if cams_domain == "cams_europe" else "Low"
    valid = [
        s
        for s in stations
        if float(s.get("coverage_pct") or 0.0) >= 75.0
        and float(s.get("pm25_mean") or -1.0) >= 0.0
        and float(s.get("distance_km") or 999.0) <= 50.0
    ]
    if not valid:
        return round(cams_pm25, 2), "", None, None, default_tier

    valid.sort(key=lambda s: float(s.get("distance_km") or 999.0))
    nearest = valid[0]
    nearest_dist = round(float(nearest.get("distance_km") or 0.0), 2)
    nearest_name = str(nearest.get("name") or "OpenAQ Station")
    nearest_cov = round(float(nearest.get("coverage_pct") or 0.0), 1)

    weights = [1.0 / (float(s["distance_km"]) + 1.0) for s in valid]
    station_idw = sum(w * float(s["pm25_mean"]) for w, s in zip(weights, valid)) / max(1e-9, sum(weights))
    # Distance-decayed CAMS fusion: <=15 km tracks station tightly; 15-50 km blends with CAMS prior
    alpha = max(0.30, min(0.92, math.exp(-nearest_dist / 28.0)))
    calibrated = alpha * station_idw + (1.0 - alpha) * cams_pm25
    tier = "High" if nearest_dist <= 15.0 else "Medium"
    return round(calibrated, 2), nearest_name, nearest_dist, nearest_cov, tier


async def _fetch_openaq_stations(
    lat: float,
    lon: float,
    start_iso: str,
    end_iso: str,
    expected_days: int,
    max_radius_km: float = 50.0,
) -> tuple[list[dict], str]:
    """
    Query OpenAQ v3 PM2.5 stations using `radius` (<=25 km) or `bbox` (25-50 km, avoiding the 422
    radius=25000m API limit) and check >=75% daily completeness via /sensors/{id}/days with /years fallback.
    """
    if not settings.openaq_api_key.strip():
        return [], "OPENAQ_API_KEY not configured (using CAMS prior)"
    headers = {"X-API-Key": settings.openaq_api_key.strip(), "User-Agent": "PlanetIQ/2.0"}
    target_year = int(start_iso[:4])
    try:
        async with httpx.AsyncClient(timeout=12.0, headers=headers) as client:
            if max_radius_km <= 25.0:
                loc_params = {
                    "coordinates": f"{lat:.5f},{lon:.5f}",
                    "radius": int(max_radius_km * 1000),
                    "parameters_id": 2,
                    "limit": 10,
                }
            else:
                loc_params = {
                    "bbox": _bbox_around_km(lat, lon, max_radius_km),
                    "parameters_id": 2,
                    "limit": 12,
                }
            resp = await client.get(OPENAQ_LOCATIONS_URL, params=loc_params)
            if resp.status_code == 401:
                return [], "OpenAQ API key unauthorized (401)"
            if resp.status_code != 200:
                return [], f"OpenAQ HTTP {resp.status_code}"
            locs = resp.json().get("results") or []
            stations: list[dict] = []
            for loc in locs[:8]:
                coords = loc.get("coordinates") or {}
                slat = coords.get("latitude")
                slon = coords.get("longitude")
                if slat is None or slon is None:
                    continue
                dist_km = _haversine_km(lat, lon, float(slat), float(slon))
                if dist_km > max_radius_km:
                    continue
                pm25_sensor = next(
                    (s for s in (loc.get("sensors") or []) if ((s.get("parameter") or {}).get("name") == "pm25")),
                    None,
                )
                if not pm25_sensor:
                    continue
                sid = pm25_sensor.get("id")
                vals: list[float] = []
                cov_pct = 0.0
                d_resp = await client.get(
                    f"https://api.openaq.org/v3/sensors/{sid}/days",
                    params={"datetime_from": start_iso, "datetime_to": end_iso, "limit": 366},
                )
                if d_resp.status_code == 200:
                    days = d_resp.json().get("results") or []
                    vals = [
                        float((d.get("summary") or {}).get("avg") if (d.get("summary") or {}).get("avg") is not None else d.get("value"))
                        for d in days
                        if ((d.get("summary") or {}).get("avg") is not None or d.get("value") is not None)
                    ]
                    cov_pct = min(100.0, (len(vals) / max(1, expected_days)) * 100.0)
                if not vals:
                    y_resp = await client.get(f"https://api.openaq.org/v3/sensors/{sid}/years", params={"limit": 10})
                    if y_resp.status_code == 200:
                        for y_row in (y_resp.json().get("results") or []):
                            p_from = str(((y_row.get("period") or {}).get("datetimeFrom") or {}).get("utc") or "")
                            if p_from.startswith(str(target_year)):
                                avg_y = (y_row.get("summary") or {}).get("avg") or y_row.get("value")
                                cov_obj = y_row.get("coverage") or {}
                                obs_cnt = float(cov_obj.get("observedCount") or 0.0)
                                exp_cnt = float(cov_obj.get("expectedCount") or expected_days)
                                cov_pct = min(100.0, float(cov_obj.get("percentComplete") or (obs_cnt / max(1.0, exp_cnt) * 100.0)))
                                if avg_y is not None:
                                    vals = [float(avg_y)]
                                break
                if not vals:
                    continue
                stations.append({
                    "name": str(loc.get("name") or f"OpenAQ #{loc.get('id')}"),
                    "distance_km": dist_km,
                    "coverage_pct": cov_pct,
                    "pm25_mean": sum(vals) / len(vals),
                })
            if not stations:
                return [], f"No OpenAQ PM2.5 monitors within {max_radius_km:.0f} km"
            qualified = [s for s in stations if s["coverage_pct"] >= 75.0]
            if not qualified:
                best = max(stations, key=lambda s: s["coverage_pct"])
                return stations, f"Nearest OpenAQ '{best['name']}' has {best['coverage_pct']:.0f}% coverage (<75% required)"
            return stations, f"Calibrated against {len(qualified)} OpenAQ monitor(s) >=75% coverage (bbox <={max_radius_km:.0f} km)"
    except Exception as exc:  # noqa: BLE001
        return [], f"OpenAQ lookup unavailable ({exc.__class__.__name__})"


async def _fetch_waqi_station(lat: float, lon: float) -> dict | None:
    """Optionally fetch physical air-quality station telemetry from WAQI when WAQI_TOKEN is set."""
    if not settings.waqi_token:
        return None
    try:
        url = f"https://api.waqi.info/feed/geo:{lat:.5f};{lon:.5f}/"
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.get(url, params={"token": settings.waqi_token})
            if resp.status_code != 200:
                return None
            payload = resp.json()
            if payload.get("status") != "ok":
                return None
            return payload.get("data") or None
    except Exception:  # noqa: BLE001
        return None


async def fetch_ground_air_quality(
    lat: float,
    lon: float,
    target_year: int = 2026,
    country: str = "",
) -> GroundAirQuality:
    """
    Fetch full-year Copernicus CAMS pollutant series (avoiding winter rolling bias), fuse with verified
    OpenAQ v3 ground stations meeting >=75% completeness, log exact CAMS grid domain/coords, and compute
    May 2024 US EPA, continuous India CPCB, Revised 2024 EU EAQI (24h-equivalent), and chronic WHO ratios.
    """
    cache_key = f"{round(lat, 3)}|{round(lon, 3)}|{target_year}|{country.lower()}"
    now_mono = time.monotonic()
    cached = _AQ_CACHE.get(cache_key)
    if cached and (now_mono - cached[0]) < _AQ_CACHE_TTL_SEC:
        return cached[1]

    today = datetime.now(timezone.utc).date()
    arch_year = min(target_year, today.year)
    start_dt = date(arch_year, 1, 1)
    end_dt = min(date(arch_year, 12, 31), today)
    if (end_dt - start_dt).days < 60:
        arch_year = max(2023, today.year - 1)
        start_dt = date(arch_year, 1, 1)
        end_dt = date(arch_year, 12, 31)

    expected_days = max(1, (end_dt - start_dt).days + 1)
    cams_domain, cams_res_km = _infer_cams_domain(lat, lon)
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide",
        "start_date": start_dt.isoformat(),
        "end_date": end_dt.isoformat(),
        "domains": cams_domain if cams_domain == "cams_europe" else "auto",
    }
    try:
        async with httpx.AsyncClient(timeout=16.0) as client:
            resp = await client.get(OPEN_METEO_AQ_URL, params=params)
            if resp.status_code != 200 and params["domains"] != "auto":
                params["domains"] = "auto"
                resp = await client.get(OPEN_METEO_AQ_URL, params=params)
            resp.raise_for_status()
            payload = resp.json()

        snapped_lat = float(payload.get("latitude")) if payload.get("latitude") is not None else None
        snapped_lon = float(payload.get("longitude")) if payload.get("longitude") is not None else None
        hourly = payload.get("hourly") or {}

        def _mean(field: str, default: float) -> float:
            vals = [float(v) for v in (hourly.get(field) or []) if v is not None]
            return round(sum(vals) / len(vals), 2) if vals else default

        cams_pm25 = _mean("pm2_5", 18.0)
        pm10 = _mean("pm10", 30.0)
        no2 = _mean("nitrogen_dioxide", 20.0)
        so2 = _mean("sulphur_dioxide", 8.0)
        co = _mean("carbon_monoxide", 300.0)
        pm25 = cams_pm25

        stations, openaq_status = await _fetch_openaq_stations(
            lat, lon, f"{start_dt.isoformat()}T00:00:00Z", f"{end_dt.isoformat()}T23:59:59Z", expected_days, max_radius_km=50.0
        )
        cal_pm25, st_name, st_dist, st_cov, tier = fuse_openaq_with_cams(cams_pm25, stations, cams_domain=cams_domain)
        if st_name:
            pm25 = cal_pm25
            source_label = f"OpenAQ ({st_name}, {st_dist} km, {st_cov}% days) + Copernicus CAMS ({cams_domain}) · CC BY 4.0"
        elif cams_domain == "cams_europe":
            tier = "Medium"
            source_label = "Open-Meteo Copernicus CAMS Europe (0.1° / 11 km) · CC BY 4.0"
        else:
            source_label = "Open-Meteo Copernicus CAMS Global (0.4° / 45 km) · CC BY 4.0"

        avg_period = f"Full-year {arch_year} calendar mean ({start_dt.isoformat()} to {end_dt.isoformat()})"
        obs_time = end_dt.isoformat()

        waqi = await _fetch_waqi_station(lat, lon)
        if waqi and not st_name:
            station_name = str((waqi.get("city") or {}).get("name") or "WAQI Ground Station")
            source_label = f"CAMS ({cams_domain}) + WAQI snapshot ref ({station_name}) · CC BY 4.0"

        us_epa = compute_us_epa_aqi(pm25, pm10, no2, so2, co)
        cpcb_naqi = compute_india_cpcb_naqi(pm25, pm10, no2, so2, co)
        eu_aqi = compute_eu_eaqi(pm25, pm10, no2, so2)
        chronic = calc_chronic_pm25_compliance(pm25, country=country)

        result = GroundAirQuality(
            pm2_5=pm25,
            pm10=pm10,
            european_aqi=eu_aqi,
            eu_eaqi_category=eu_eaqi_category(eu_aqi),
            us_epa_aqi=us_epa,
            india_cpcb_naqi=cpcb_naqi,
            aqi_category=_epa_category(us_epa),
            aqi_basis=f"24h-equivalent computed from {arch_year} annual mean",
            nitrogen_dioxide=no2,
            sulphur_dioxide=so2,
            carbon_monoxide=co,
            observed_time=obs_time,
            averaging_period=avg_period,
            source_label=source_label,
            cams_domain=cams_domain,
            cams_resolution_km=cams_res_km,
            cams_snapped_lat=snapped_lat,
            cams_snapped_lon=snapped_lon,
            openaq_station_name=st_name,
            openaq_distance_km=st_dist,
            openaq_coverage_pct=st_cov,
            openaq_status=openaq_status,
            aq_confidence_tier=tier,
            who_2021_annual_ratio=float(chronic["who_2021_annual_ratio"]),
            national_annual_limit_ug_m3=float(chronic["national_annual_limit_ug_m3"]),
            national_annual_limit_label=str(chronic["national_annual_limit_label"]),
            national_annual_ratio=float(chronic["national_annual_ratio"]),
        )
        _AQ_CACHE[cache_key] = (now_mono, result)
        return result
    except Exception:  # noqa: BLE001
        return GroundAirQuality(
            averaging_period="Fallback (Open-Meteo CAMS unreachable)",
            aq_confidence_tier="Low",
            openaq_status="Unavailable",
        )


def _extraterrestrial_radiation_mm_day(lat_deg: float, day_of_year: int) -> float:
    """FAO-56 daily extraterrestrial radiation Ra expressed in equivalent water evaporation (mm/day)."""
    phi = math.radians(max(-66.0, min(66.0, lat_deg)))
    dr = 1.0 + 0.033 * math.cos(2.0 * math.pi * day_of_year / 365.0)
    delta = 0.409 * math.sin(2.0 * math.pi * day_of_year / 365.0 - 1.39)
    ws_arg = max(-1.0, min(1.0, -math.tan(phi) * math.tan(delta)))
    ws = math.acos(ws_arg)
    gsc = 0.0820
    ra_mj = (
        (24.0 * 60.0 / math.pi)
        * gsc
        * dr
        * (ws * math.sin(phi) * math.sin(delta) + math.cos(phi) * math.cos(delta) * math.sin(ws))
    )
    return max(0.5, ra_mj * 0.408)  # 1 MJ m-2 day-1 = 0.408 mm day-1


async def fetch_historical_climate_archive(
    lat: float,
    lon: float,
    start_year: int = 2018,
    end_year: int = 2026,
) -> dict[int, tuple[float, float, float]]:
    """
    Fetch daily weather from Open-Meteo ERA5 Historical Archive and return per year:
        {year: (mean_air_temp_c, total_rainfall_mm, annual_hargreaves_pet_mm)}
    """
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": f"{start_year}-01-01",
        "end_date": f"{end_year}-12-31",
        "daily": "temperature_2m_mean,temperature_2m_max,temperature_2m_min,precipitation_sum",
        "timezone": "UTC",
    }
    try:
        async with httpx.AsyncClient(timeout=18.0) as client:
            resp = await client.get(OPEN_METEO_ARCHIVE_URL, params=params)
            resp.raise_for_status()
            daily = resp.json().get("daily") or {}
        times = daily.get("time") or []
        tmeans = daily.get("temperature_2m_mean") or []
        tmaxs = daily.get("temperature_2m_max") or []
        tmins = daily.get("temperature_2m_min") or []
        precs = daily.get("precipitation_sum") or []

        buckets: dict[int, dict[str, list[float]]] = {}
        for idx, dt_str in enumerate(times):
            yr = int(str(dt_str)[:4])
            mo = int(str(dt_str)[5:7])
            dy = int(str(dt_str)[8:10])
            doy = (mo - 1) * 30 + dy
            bucket = buckets.setdefault(yr, {"temps": [], "precs": [], "pets": []})
            tm = tmeans[idx] if idx < len(tmeans) else None
            tx = tmaxs[idx] if idx < len(tmaxs) else None
            tn = tmins[idx] if idx < len(tmins) else None
            pr = precs[idx] if idx < len(precs) else None

            if tm is not None:
                bucket["temps"].append(float(tm))
            if pr is not None:
                bucket["precs"].append(float(pr))
            if tm is not None and tx is not None and tn is not None:
                trange = max(0.5, float(tx) - float(tn))
                ra_mm = _extraterrestrial_radiation_mm_day(lat, min(365, max(1, doy)))
                et0 = max(0.0, 0.0023 * (float(tm) + 17.8) * math.sqrt(trange) * ra_mm)
                bucket["pets"].append(et0)

        out: dict[int, tuple[float, float, float]] = {}
        for yr, vals in buckets.items():
            mean_temp = sum(vals["temps"]) / len(vals["temps"]) if vals["temps"] else 0.0
            total_rain = sum(vals["precs"]) if vals["precs"] else 0.0
            total_pet = sum(vals["pets"]) if vals["pets"] else max(400.0, mean_temp * 48.0)
            out[yr] = (round(mean_temp, 1), round(total_rain, 1), round(total_pet, 1))
        return out
    except Exception:  # noqa: BLE001
        return {}


async def fetch_nasa_power_climatology(lat: float, lon: float) -> dict[str, float]:
    """Fetch NASA POWER 20-year climatology (T2M deg C, PRECTOTCORR mm/day, GWETTOP soil wetness 0-1)."""
    url = "https://power.larc.nasa.gov/api/temporal/climatology/point"
    params = {
        "parameters": "T2M,PRECTOTCORR,GWETTOP",
        "community": "AG",
        "longitude": round(lon, 4),
        "latitude": round(lat, 4),
        "format": "JSON",
    }
    try:
        async with httpx.AsyncClient(timeout=12.0) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            param = (resp.json().get("properties") or {}).get("parameter") or {}
        t2m_ann = float((param.get("T2M") or {}).get("ANN", 0.0))
        prec_ann = float((param.get("PRECTOTCORR") or {}).get("ANN", 0.0)) * 365.25
        soil_ann = float((param.get("GWETTOP") or {}).get("ANN", 0.0))
        return {
            "baseline_temp_c": round(t2m_ann, 2),
            "baseline_rain_mm": round(prec_ann, 1),
            "soil_wetness_index": round(max(0.0, min(1.0, soil_ann)), 3),
        }
    except Exception:  # noqa: BLE001
        return {}
