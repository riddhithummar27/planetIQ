"""Live free internet researcher for government schemes, environmental blogs, local policy news, and OpenAlex papers."""
from __future__ import annotations
import asyncio
import time
import urllib.parse
import xml.etree.ElementTree as ET
from typing import Literal
import httpx
from pydantic import BaseModel

GNEWS_RSS_URL = "https://news.google.com/rss/search"
OPENALEX_WORKS_URL = "https://api.openalex.org/works"

_CACHE: dict[str, tuple[float, "PolicyResearchSummary"]] = {}
_CACHE_TTL_SEC = 1800.0  # 30 minutes


class PolicyArticle(BaseModel):
    """A retrieved real-world scheme, news report, environmental blog, or scientific paper."""

    title: str
    source: str
    url: str
    published_date: str
    category: Literal["government_scheme", "environmental_blog", "local_news", "scientific_research"]
    domain_tag: Literal["Vegetation", "Water", "Air", "Climate", "Multi-Domain"]
    signal_type: Literal["upcoming_scheme", "risk_alert", "research_insight"]
    summary_note: str


class PolicyResearchSummary(BaseModel):
    """Aggregated web intelligence explaining policy momentum, upcoming schemes, and evidence blogs."""

    location_name: str
    region_query: str
    total_sources_analyzed: int
    schemes_found: int
    blogs_found: int
    research_papers_found: int
    risk_signals_found: int
    policy_momentum_score: float  # 0-100 empirical policy/research activity indicator
    domain_coverage: dict[str, int]
    synthesis: list[str]
    articles: list[PolicyArticle]
    fetched_from: str = "Live Google News RSS (Gov/PIB/Local/Blogs) + OpenAlex Scientific Works API"
    caveat: str = (
        "Fetched live from public internet RSS & scholarly archives. Reflects published programs and reporting, "
        "which inform Scenario B (Sustainable Intervention) assumptions without guaranteeing policy execution."
    )


def _classify_domain(text: str) -> Literal["Vegetation", "Water", "Air", "Climate", "Multi-Domain"]:
    t = text.lower()
    hits = []
    if any(k in t for k in ("tree", "forest", "plantation", "green cover", "canopy", "mangrove", "afforestation", "park", "nagar van")):
        hits.append("Vegetation")
    if any(k in t for k in ("water", "river", "lake", "flood", "wetland", "rain", "drought", "amrut", "tapi", "watershed")):
        hits.append("Water")
    if any(k in t for k in ("air", "pollution", "pm2.5", "aqi", "smog", "no2", "emission", "ncap", "clean air", "ev ", "electric bus")):
        hits.append("Air")
    if any(k in t for k in ("heat", "temperature", "climate", "warming", "heatwave", "solar", "net zero")):
        hits.append("Climate")
    if len(hits) == 1:
        return hits[0]  # type: ignore[return-value]
    return "Multi-Domain" if hits else "Multi-Domain"


def _classify_signal(text: str) -> Literal["upcoming_scheme", "risk_alert", "research_insight"]:
    t = text.lower()
    if any(
        k in t
        for k in (
            "scheme", "mission", "plan", "action plan", "target", "launch", "budget",
            "crore", "billion", "million", "approve", "initiative", "campaign",
            "drive", "electric", "solar", "rejuvenation", "plantation", "upcoming", "2026", "2030",
        )
    ):
        return "upcoming_scheme"
    if any(k in t for k in ("spike", "indict", "crisis", "warning", "severe", "hazardous", "loss", "shrink", "flood", "smog", "pollut")):
        return "risk_alert"
    return "research_insight"


def _extract_region_country(display_name: str, country: str) -> tuple[str, str]:
    parts = [p.strip() for p in (display_name or "").split(",") if p.strip()]
    resolved_country = country.strip() or (parts[-1] if len(parts) >= 2 else "")
    city_or_district = parts[-3] if len(parts) >= 4 else (parts[0] if parts else display_name)
    return city_or_district, resolved_country


def _clean_title(raw_title: str, source_name: str) -> str:
    if source_name and raw_title.endswith(f" - {source_name}"):
        return raw_title[: -(len(source_name) + 3)].strip()
    return raw_title.strip()


async def _fetch_gnews_rss(
    client: httpx.AsyncClient,
    query: str,
    category: Literal["government_scheme", "environmental_blog", "local_news"],
    limit: int = 8,
    gl: str = "IN",
) -> list[PolicyArticle]:
    try:
        lang = f"en-{gl}" if gl in {"IN", "US", "GB"} else "en-US"
        ceid = f"{gl}:en" if gl in {"IN", "US", "GB"} else "US:en"
        resp = await client.get(
            GNEWS_RSS_URL,
            params={"q": query, "hl": lang, "gl": gl, "ceid": ceid},
        )
        if resp.status_code != 200 or "<rss" not in resp.text:
            return []
        root = ET.fromstring(resp.text)
        items = root.findall(".//item")
        out: list[PolicyArticle] = []
        for it in items[:limit]:
            raw_title = (it.findtext("title") or "").strip()
            link = (it.findtext("link") or "").strip()
            pub_date = (it.findtext("pubDate") or "").strip()[:16]
            src_el = it.find("source")
            source = (src_el.text or "Web News").strip() if src_el is not None else "Web News"
            title = _clean_title(raw_title, source)
            if not title or not link:
                continue
            domain_tag = _classify_domain(title)
            signal = _classify_signal(title)
            if category == "government_scheme" and signal == "research_insight":
                signal = "upcoming_scheme"
            note = (
                f"Matched {domain_tag.lower()} policy/scheme reporting from {source}."
                if category == "government_scheme"
                else f"Analysis/blog coverage from {source} ({domain_tag.lower()})."
            )
            out.append(
                PolicyArticle(
                    title=title,
                    source=source,
                    url=link,
                    published_date=pub_date,
                    category=category,
                    domain_tag=domain_tag,
                    signal_type=signal,
                    summary_note=note,
                )
            )
        return out
    except Exception:  # noqa: BLE001
        return []


async def _fetch_openalex_papers(client: httpx.AsyncClient, query: str, limit: int = 4) -> list[PolicyArticle]:
    try:
        resp = await client.get(
            OPENALEX_WORKS_URL,
            params={"search": query, "per-page": limit, "sort": "cited_by_count:desc"},
        )
        if resp.status_code != 200:
            return []
        results = resp.json().get("results") or []
        out: list[PolicyArticle] = []
        for work in results:
            title = (work.get("title") or "").strip()
            if not title:
                continue
            yr = str(work.get("publication_year") or "")
            cites = int(work.get("cited_by_count") or 0)
            oa = (work.get("open_access") or {}).get("oa_url")
            doi = work.get("doi") or f"https://openalex.org/{work.get('id', '').split('/')[-1]}"
            url = str(oa or doi)
            domain_tag = _classify_domain(title)
            out.append(
                PolicyArticle(
                    title=title,
                    source=f"OpenAlex Paper ({cites} citations)",
                    url=url,
                    published_date=yr,
                    category="scientific_research",
                    domain_tag=domain_tag,
                    signal_type="research_insight",
                    summary_note=f"Peer-reviewed urban/environmental study ({yr}, {cites} citations).",
                )
            )
        return out
    except Exception:  # noqa: BLE001
        return []


async def research_policies_and_blogs(
    *,
    location_name: str,
    display_name: str = "",
    country: str = "",
    water_score: int = 50,
    vegetation_score: int = 50,
    pollution_score: int = 50,
) -> PolicyResearchSummary:
    """
    Search live free internet sources for government schemes, environmental blogs, local policy updates,
    and peer-reviewed research tailored to the location's active stressors.
    """
    cache_key = f"{location_name.lower().strip()}|{country.lower().strip()}"
    now = time.monotonic()
    cached = _CACHE.get(cache_key)
    if cached and (now - cached[0]) < _CACHE_TTL_SEC:
        return cached[1]

    city_or_district, resolved_country = _extract_region_country(display_name or location_name, country)
    geo_anchor = f"{city_or_district} {resolved_country}".strip()
    country_anchor = resolved_country or city_or_district
    gl = "IN" if "india" in (display_name + " " + resolved_country).lower() else "US"

    # Focus blog/policy queries toward the weakest environmental dimension too
    weak_terms = []
    if pollution_score < 60:
        weak_terms.append('"air quality" OR pollution OR NCAP OR "clean air"')
    if vegetation_score < 60:
        weak_terms.append('"tree plantation" OR "green cover" OR urban forest')
    if water_score < 60:
        weak_terms.append('"water conservation" OR river OR flood OR lake')
    focus_clause = " OR ".join(weak_terms) if weak_terms else '"climate action" OR green OR water OR clean air'

    q_schemes = f"{country_anchor} government scheme OR mission environment ({focus_clause}) 2026 OR 2027 OR 2030"
    q_local = f"{city_or_district} (environment OR tree OR river OR air quality OR heat OR pollution OR green) 2025 OR 2026"
    q_blogs = f'(Mongabay OR "Down To Earth" OR WRI OR UNEP OR "Carbon Brief") {country_anchor} ({focus_clause})'
    q_scholar = f"{city_or_district} urban air quality green cover heat environmental"

    async with httpx.AsyncClient(
        timeout=12.0,
        follow_redirects=True,
        headers={"User-Agent": "PlanetIQ-Policy-Researcher/1.0"},
    ) as client:
        gov_items, local_items, blog_items, paper_items = await asyncio.gather(
            _fetch_gnews_rss(client, q_schemes, "government_scheme", limit=7, gl=gl),
            _fetch_gnews_rss(client, q_local, "local_news", limit=6, gl=gl),
            _fetch_gnews_rss(client, q_blogs, "environmental_blog", limit=6, gl=gl),
            _fetch_openalex_papers(client, q_scholar, limit=4),
        )

    # Deduplicate by normalized URL / title prefix while preserving category diversity
    seen_titles: set[str] = set()
    merged: list[PolicyArticle] = []
    for item in gov_items + blog_items + local_items + paper_items:
        norm = item.title.lower()[:65]
        if norm in seen_titles:
            continue
        seen_titles.add(norm)
        merged.append(item)

    domain_cov = {"Vegetation": 0, "Water": 0, "Air": 0, "Climate": 0, "Multi-Domain": 0}
    schemes_cnt = 0
    blogs_cnt = 0
    papers_cnt = 0
    risk_cnt = 0
    for art in merged:
        domain_cov[art.domain_tag] = domain_cov.get(art.domain_tag, 0) + 1
        if art.category == "government_scheme" or art.signal_type == "upcoming_scheme":
            schemes_cnt += 1
        if art.category == "environmental_blog":
            blogs_cnt += 1
        if art.category == "scientific_research":
            papers_cnt += 1
        if art.signal_type == "risk_alert":
            risk_cnt += 1

    # Empirical policy activity index (0-100) reflecting retrieved schemes, domain breadth & research
    active_domains = sum(1 for k, v in domain_cov.items() if k != "Multi-Domain" and v > 0)
    momentum = min(96.0, schemes_cnt * 7.5 + blogs_cnt * 4.5 + papers_cnt * 5.0 + active_domains * 2.5)
    if risk_cnt > schemes_cnt:
        momentum = max(15.0, momentum - (risk_cnt - schemes_cnt) * 3.0)

    synthesis: list[str] = []
    if merged:
        synthesis.append(
            f"Analyzed {len(merged)} live web sources around {geo_anchor}: {schemes_cnt} government schemes/initiatives, "
            f"{blogs_cnt} environmental blog reports, {papers_cnt} OpenAlex studies, and {risk_cnt} risk warnings."
        )
        top_domains = sorted(((k, v) for k, v in domain_cov.items() if k != "Multi-Domain" and v > 0), key=lambda x: -x[1])
        if top_domains:
            synthesis.append(
                "Dominant policy & research focus areas: " + ", ".join(f"{k} ({v})" for k, v in top_domains) + "."
            )
        if schemes_cnt >= 3:
            synthesis.append(
                f"Active policy momentum detected ({momentum:.0f}/100): Scenario B incorporates stronger intervention assumptions anchored by active {country_anchor} programs."
            )
        else:
            synthesis.append(
                f"Limited upcoming scheme coverage indexed for {city_or_district}; Scenario B remains conservative and requires local municipal action."
            )
    else:
        synthesis.append(
            f"No live web scheme or blog results retrieved for {geo_anchor} (offline or search empty); Scenario B uses baseline counterfactual assumptions only."
        )

    summary = PolicyResearchSummary(
        location_name=location_name,
        region_query=geo_anchor,
        total_sources_analyzed=len(merged),
        schemes_found=schemes_cnt,
        blogs_found=blogs_cnt,
        research_papers_found=papers_cnt,
        risk_signals_found=risk_cnt,
        policy_momentum_score=round(momentum, 1),
        domain_coverage=domain_cov,
        synthesis=synthesis,
        articles=merged[:18],
    )
    _CACHE[cache_key] = (now, summary)
    return summary


def build_google_news_search_url(query: str) -> str:
    return f"https://news.google.com/search?q={urllib.parse.quote_plus(query)}"
