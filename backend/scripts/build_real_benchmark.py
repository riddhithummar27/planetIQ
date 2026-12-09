"""Collect real GEE + Open-Meteo multi-biome benchmark observations for 24 documented global sites."""
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.engine.pipeline import run_scientific_pipeline  # noqa: E402

BENCHMARK_SITES = [
    # Expert-documented protected/low-stress ecosystems (GREEN reference)
    {"site": "Silent Valley National Park, India", "lat": 11.13, "lon": 76.43, "reference_class": "GREEN", "rationale": "IUCN Cat II protected Western Ghats evergreen rainforest"},
    {"site": "Adolpho Ducke Reserve, Manaus, Brazil", "lat": -2.93, "lon": -59.97, "reference_class": "GREEN", "rationale": "Primary protected Amazon rainforest reserve"},
    {"site": "Sinharaja Forest Reserve, Sri Lanka", "lat": 6.41, "lon": 80.42, "reference_class": "GREEN", "rationale": "UNESCO protected tropical rainforest"},
    {"site": "Yellowstone Interior, USA", "lat": 44.43, "lon": -110.59, "reference_class": "GREEN", "rationale": "Protected temperate montane ecosystem"},
    {"site": "Banff Valley Wilderness, Canada", "lat": 51.49, "lon": -115.93, "reference_class": "GREEN", "rationale": "Protected alpine/boreal conservation area"},
    {"site": "Sundarbans Reserve, West Bengal", "lat": 21.95, "lon": 88.88, "reference_class": "GREEN", "rationale": "UNESCO protected mangrove estuary"},
    {"site": "Zurich Sihlwald Greenbelt, Switzerland", "lat": 47.27, "lon": 8.55, "reference_class": "GREEN", "rationale": "Protected European temperate woodland"},
    {"site": "Bukit Timah Reserve, Singapore", "lat": 1.35, "lon": 103.78, "reference_class": "GREEN", "rationale": "Primary tropical forest nature reserve"},
    # Mixed urban/suburban transitional environments (YELLOW reference)
    {"site": "Pune Baner Fringe, India", "lat": 18.56, "lon": 73.78, "reference_class": "YELLOW", "rationale": "Growing suburban metro bordering hills"},
    {"site": "Mysuru Lake Belt, India", "lat": 12.30, "lon": 76.64, "reference_class": "YELLOW", "rationale": "Medium-density urban matrix with parks/lakes"},
    {"site": "Austin Greenbelt Metro, USA", "lat": 30.27, "lon": -97.74, "reference_class": "YELLOW", "rationale": "Suburban/urban corridor with riparian parks"},
    {"site": "Lyon Confluence, France", "lat": 45.75, "lon": 4.82, "reference_class": "YELLOW", "rationale": "European temperate urban river confluence"},
    {"site": "Kochi Estuary Metro, India", "lat": 9.93, "lon": 76.27, "reference_class": "YELLOW", "rationale": "Tropical coastal mixed built/water city"},
    {"site": "Thiruvananthapuram Metro, India", "lat": 8.52, "lon": 76.94, "reference_class": "YELLOW", "rationale": "Tropical vegetated urban center"},
    {"site": "Chiang Mai Basin, Thailand", "lat": 18.79, "lon": 98.98, "reference_class": "YELLOW", "rationale": "Valley urban area with seasonal haze cycles"},
    {"site": "Nairobi Karura Fringe, Kenya", "lat": -1.24, "lon": 36.82, "reference_class": "YELLOW", "rationale": "Highland urban fringe adjacent to forest reserve"},
    # Documented high air-pollution / impervious / thermal stress urban-industrial zones (RED reference)
    {"site": "Anand Vihar, Delhi, India", "lat": 28.65, "lon": 77.31, "reference_class": "RED", "rationale": "CPCB documented severe PM2.5/NO2 hotspot"},
    {"site": "Kanpur Industrial Corridor, India", "lat": 26.45, "lon": 80.33, "reference_class": "RED", "rationale": "WHO/CPCB documented industrial particulate hotspot"},
    {"site": "Bhiwadi Industrial Zone, India", "lat": 28.21, "lon": 76.86, "reference_class": "RED", "rationale": "Documented high PM2.5/PM10 industrial belt"},
    {"site": "Lahore Core, Pakistan", "lat": 31.52, "lon": 74.35, "reference_class": "RED", "rationale": "Documented extreme particulate & NO2 urban core"},
    {"site": "Dhaka Tejgaon Core, Bangladesh", "lat": 23.76, "lon": 90.40, "reference_class": "RED", "rationale": "Dense industrial/urban core with severe AQ stress"},
    {"site": "Cairo Shoubra Industrial, Egypt", "lat": 30.10, "lon": 31.25, "reference_class": "RED", "rationale": "Arid dense urban/industrial NO2 + aerosol stress"},
    {"site": "Jakarta North-East Core, Indonesia", "lat": -6.18, "lon": 106.88, "reference_class": "RED", "rationale": "High-density impervious coastal megacity"},
    {"site": "Faridabad Industrial Sector, India", "lat": 28.41, "lon": 77.31, "reference_class": "RED", "rationale": "NCR industrial impervious + particulate belt"},
]


async def _collect_site(sem: asyncio.Semaphore, idx: int, total: int, site: dict) -> dict:
    async with sem:
        print(f"[{idx}/{total}] Fetching real GEE + Open-Meteo data for {site['site']}...", flush=True)
        res = await run_scientific_pipeline(
            lat=site["lat"],
            lon=site["lon"],
            city=site["site"],
            radius_km=2.5,
            grid_size=2,
            resolution_m=60,
            year=2025,
            mode="real",
        )
        iv = res["indicator_values"]
        veg = iv["vegetation"]
        wat = iv["water"]
        air = iv["air"]
        clim = iv["climate"]
        land = iv["landuse"]
        pb = air["pollutant_breakdown"]

        rec = {
            "site": site["site"],
            "lat": site["lat"],
            "lon": site["lon"],
            "reference_class": site["reference_class"],
            "rationale": site["rationale"],
            "biome": res["coordinates_or_polygon"]["biome_reference"],
            "rule_ehi": res["ehi"],
            "rule_classification": res["classification"],
            "features": {
                "ndvi": veg["ndvi_mean"],
                "evi": veg["evi_mean"],
                "vegetation_coverage_pct": veg["vegetation_coverage_pct"],
                "tree_canopy_pct": veg["tree_canopy_pct"],
                "ndwi": wat["ndwi_mean"],
                "mndwi": wat["mndwi_mean"],
                "water_coverage_pct": wat["water_coverage_pct"],
                "s5p_no2_umol_m2": pb["s5p_no2"]["measured"],
                "s5p_so2_umol_m2": pb["s5p_so2"]["measured"],
                "s5p_co_mmol_m2": pb["s5p_co"]["measured"],
                "s5p_aerosol_index": pb["s5p_aerosol"]["measured"],
                "pm25": pb["pm25"]["measured"],
                "lst_c": clim["lst_c"],
                "temp_anomaly_c": clim["temp_anomaly_c"] if clim["temp_anomaly_c"] is not None else 0.0,
                "rainfall_anomaly_pct": clim["rainfall_anomaly_pct"] if clim["rainfall_anomaly_pct"] is not None else 0.0,
                "built_up_ratio_pct": land["built_up_ratio_pct"],
                "historical_ehi_change": res["history"]["historical_ehi_change"] if res["history"]["historical_ehi_change"] is not None else 0.0,
            },
        }
        print(
            f"  -> {site['site']}: EHI={res['ehi']} ({res['classification']}) vs ref={site['reference_class']} | "
            f"NDVI={veg['ndvi_mean']} Tree={veg['tree_canopy_pct']}% PM2.5={pb['pm25']['measured']}",
            flush=True,
        )
        return rec


async def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "data" / "verified_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(4)
    tasks = [
        _collect_site(sem, idx, len(BENCHMARK_SITES), site)
        for idx, site in enumerate(BENCHMARK_SITES, start=1)
    ]
    records = await asyncio.gather(*tasks)
    out_path.write_text(json.dumps({"sites": records}, indent=2), encoding="utf-8")
    print(f"Saved {len(records)} real multi-biome benchmark records to {out_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
