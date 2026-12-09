"""OpenStreetMap Nominatim and Overpass API client (100% free, no API key)."""
import httpx
from app.config import settings
from app.schemas import OsmContext, SearchResult

NOMINATIM_BASE = "https://nominatim.openstreetmap.org"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"


async def search_locations(query: str, limit: int = 8) -> list[SearchResult]:
    """Search any city, neighbourhood, street, or area worldwide via OSM Nominatim."""
    headers = {"User-Agent": settings.nominatim_user_agent, "Accept-Language": "en"}
    params = {"q": query, "format": "jsonv2", "addressdetails": 1, "limit": limit}
    async with httpx.AsyncClient(timeout=12.0, headers=headers) as client:
        resp = await client.get(f"{NOMINATIM_BASE}/search", params=params)
        resp.raise_for_status()
        rows = resp.json()

    results: list[SearchResult] = []
    for row in rows:
        addr = row.get("address") or {}
        short_name = row.get("name") or row.get("display_name", "").split(",")[0].strip()
        bbox_raw = row.get("boundingbox") or []
        bbox = [float(x) for x in bbox_raw] if len(bbox_raw) == 4 else []
        results.append(
            SearchResult(
                name=short_name,
                display_name=row.get("display_name", short_name),
                lat=float(row["lat"]),
                lon=float(row["lon"]),
                country=addr.get("country", ""),
                category=row.get("type", ""),
                boundingbox=bbox,
            )
        )
    return results


async def reverse_geocode(lat: float, lon: float) -> SearchResult:
    """Resolve clicked map coordinates to a human-readable OSM place name."""
    headers = {"User-Agent": settings.nominatim_user_agent, "Accept-Language": "en"}
    params = {"lat": lat, "lon": lon, "format": "jsonv2", "addressdetails": 1, "zoom": 14}
    try:
        async with httpx.AsyncClient(timeout=10.0, headers=headers) as client:
            resp = await client.get(f"{NOMINATIM_BASE}/reverse", params=params)
            resp.raise_for_status()
            row = resp.json()
        addr = row.get("address") or {}
        name = (
            addr.get("suburb")
            or addr.get("neighbourhood")
            or addr.get("city_district")
            or addr.get("city")
            or addr.get("town")
            or addr.get("village")
            or row.get("name")
            or f"{lat:.4f}, {lon:.4f}"
        )
        return SearchResult(
            name=name,
            display_name=row.get("display_name", f"{name} ({lat:.4f}, {lon:.4f})"),
            lat=lat,
            lon=lon,
            country=addr.get("country", ""),
            category=row.get("type", "coordinate"),
        )
    except Exception:  # noqa: BLE001
        return SearchResult(
            name=f"Area {lat:.3f}, {lon:.3f}",
            display_name=f"Coordinates {lat:.4f}, {lon:.4f}",
            lat=lat,
            lon=lon,
        )


async def fetch_osm_context(lat: float, lon: float, radius_m: int = 1500) -> OsmContext:
    """Count nearby OSM water bodies, green spaces, roads, and buildings via Overpass."""
    query = f"""
    [out:json][timeout:12];
    (
      way["natural"="water"](around:{radius_m},{lat},{lon});
      way["waterway"](around:{radius_m},{lat},{lon});
      way["leisure"="park"](around:{radius_m},{lat},{lon});
      way["landuse"~"forest|grass|meadow|recreation_ground"](around:{radius_m},{lat},{lon});
      way["highway"~"primary|secondary|trunk|motorway"](around:{radius_m},{lat},{lon});
      way["building"](around:{min(radius_m, 700)},{lat},{lon});
    );
    out tags;
    """
    try:
        headers = {"User-Agent": settings.nominatim_user_agent}
        async with httpx.AsyncClient(timeout=12.0, headers=headers) as client:
            resp = await client.post(OVERPASS_URL, data={"data": query})
            resp.raise_for_status()
            elements = resp.json().get("elements", [])
    except Exception:  # noqa: BLE001
        return OsmContext(water_features=0, green_features=0, major_roads=0, buildings_sampled=0)

    water = green = roads = buildings = 0
    for el in elements:
        tags = el.get("tags") or {}
        if tags.get("natural") == "water" or "waterway" in tags:
            water += 1
        elif tags.get("leisure") == "park" or tags.get("landuse") in {"forest", "grass", "meadow", "recreation_ground"}:
            green += 1
        elif "highway" in tags:
            roads += 1
        elif "building" in tags:
            buildings += 1
    return OsmContext(
        water_features=water,
        green_features=green,
        major_roads=roads,
        buildings_sampled=buildings,
    )
