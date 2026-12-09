"""Free Open-Meteo Air Quality (30-day CAMS mean) & Historical Climate Archive with Hargreaves PET."""
import math
import httpx
from pydantic import BaseModel

OPEN_METEO_AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


class GroundAirQuality(BaseModel):
    """30-day representative + latest ground-level CAMS air quality observations (zero API key)."""

    pm2_5: float = 18.0
    pm10: float = 30.0
    european_aqi: float = 45.0
    nitrogen_dioxide: float = 20.0
    sulphur_dioxide: float = 8.0
    carbon_monoxide: float = 300.0
    observed_time: str = ""
    averaging_period: str = "30-day CAMS hourly mean"


async def fetch_ground_air_quality(lat: float, lon: float) -> GroundAirQuality:
    """Fetch 30-day hourly Copernicus CAMS PM2.5, PM10, NO2, SO2, CO, and European AQI means."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,european_aqi",
        "hourly": "pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,european_aqi",
        "past_days": 30,
        "forecast_days": 1,
    }
    try:
        async with httpx.AsyncClient(timeout=12.0) as client:
            resp = await client.get(OPEN_METEO_AQ_URL, params=params)
            resp.raise_for_status()
            payload = resp.json()
            cur = payload.get("current") or {}
            hourly = payload.get("hourly") or {}

        def _mean_or_cur(field: str, default: float) -> float:
            vals = [float(v) for v in (hourly.get(field) or []) if v is not None]
            if vals:
                return round(sum(vals) / len(vals), 2)
            cur_v = cur.get(field)
            return float(cur_v) if cur_v is not None else default

        return GroundAirQuality(
            pm2_5=_mean_or_cur("pm2_5", 18.0),
            pm10=_mean_or_cur("pm10", 30.0),
            european_aqi=_mean_or_cur("european_aqi", 45.0),
            nitrogen_dioxide=_mean_or_cur("nitrogen_dioxide", 20.0),
            sulphur_dioxide=_mean_or_cur("sulphur_dioxide", 8.0),
            carbon_monoxide=_mean_or_cur("carbon_monoxide", 300.0),
            observed_time=str(cur.get("time") or ""),
            averaging_period="30-day Copernicus CAMS hourly mean",
        )
    except Exception:  # noqa: BLE001
        return GroundAirQuality(averaging_period="Fallback (Open-Meteo CAMS unreachable)")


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
    end_year: int = 2025,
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
