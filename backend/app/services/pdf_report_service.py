"""Publication-grade PDF report generator with satellite AOI imagery, charts, and web research."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
import math
import os
from pathlib import Path
import tempfile
from typing import Any
from xml.sax.saxutils import escape

import httpx
from PIL import Image as PILImage

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "planetiq_mpl"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import mm  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.pdfgen import canvas  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app.schemas import AnalysisResponse, BacktestSummary, ForecastMetricDelta  # noqa: E402
from app.services.policy_research_service import PolicyResearchSummary  # noqa: E402
from app.services.scoring_engine import PlanetIQReportData  # noqa: E402

# ---------------------------------------------------------------------------
# Color Palette & Font Registration
# ---------------------------------------------------------------------------

NAVY = colors.HexColor("#0f172a")
SLATE_DARK = colors.HexColor("#1e293b")
SLATE = colors.HexColor("#475569")
SLATE_MUTED = colors.HexColor("#64748b")
BORDER = colors.HexColor("#cbd5e1")
SURFACE = colors.HexColor("#f8fafc")
SURFACE_ALT = colors.HexColor("#f1f5f9")
EMERALD = colors.HexColor("#059669")
EMERALD_BG = colors.HexColor("#ecfdf5")
AMBER = colors.HexColor("#d97706")
AMBER_BG = colors.HexColor("#fffbeb")
RED = colors.HexColor("#dc2626")
RED_BG = colors.HexColor("#fef2f2")
BLUE = colors.HexColor("#0284c7")
BLUE_BG = colors.HexColor("#f0f9ff")
WHITE = colors.white

_FONTS_REGISTERED = False


def _register_fonts() -> None:
    """Register Unicode-complete DejaVu Sans, Serif, and Mono fonts bundled with Matplotlib."""
    global _FONTS_REGISTERED
    if _FONTS_REGISTERED:
        return
    ttf_dir = Path(matplotlib.__file__).resolve().parent / "mpl-data" / "fonts" / "ttf"
    mapping = {
        "PIQ-Sans": ttf_dir / "DejaVuSans.ttf",
        "PIQ-SansBold": ttf_dir / "DejaVuSans-Bold.ttf",
        "PIQ-SansItalic": ttf_dir / "DejaVuSans-Oblique.ttf",
        "PIQ-SansBoldItalic": ttf_dir / "DejaVuSans-BoldOblique.ttf",
        "PIQ-Serif": ttf_dir / "DejaVuSerif.ttf",
        "PIQ-SerifBold": ttf_dir / "DejaVuSerif-Bold.ttf",
        "PIQ-SerifItalic": ttf_dir / "DejaVuSerif-Italic.ttf",
        "PIQ-SerifBoldItalic": ttf_dir / "DejaVuSerif-BoldItalic.ttf",
        "PIQ-Mono": ttf_dir / "DejaVuSansMono.ttf",
        "PIQ-MonoBold": ttf_dir / "DejaVuSansMono-Bold.ttf",
    }
    for name, path in mapping.items():
        if path.exists():
            pdfmetrics.registerFont(TTFont(name, str(path)))
    pdfmetrics.registerFontFamily(
        "PIQ-Sans",
        normal="PIQ-Sans",
        bold="PIQ-SansBold",
        italic="PIQ-SansItalic",
        boldItalic="PIQ-SansBoldItalic",
    )
    pdfmetrics.registerFontFamily(
        "PIQ-Serif",
        normal="PIQ-Serif",
        bold="PIQ-SerifBold",
        italic="PIQ-SerifItalic",
        boldItalic="PIQ-SerifBoldItalic",
    )
    _FONTS_REGISTERED = True


def _esc(val: Any) -> str:
    return escape(str(val or ""), {'"': "&quot;", "'": "&#39;"})


def _stress_palette(level: str) -> tuple[colors.Color, colors.Color, str]:
    lv = (level or "").lower()
    if "green" in lv:
        return EMERALD, EMERALD_BG, "#10b981"
    if "yellow" in lv or "moderate" in lv:
        return AMBER, AMBER_BG, "#f59e0b"
    return RED, RED_BG, "#ef4444"


# ---------------------------------------------------------------------------
# Web Mercator Satellite Basemap + AOI 5x5 Stress Grid Renderer
# ---------------------------------------------------------------------------


def _lon_to_tile_x(lon: float, zoom: int) -> float:
    return (lon + 180.0) / 360.0 * (2**zoom)


def _lat_to_tile_y(lat: float, zoom: int) -> float:
    lat_rad = math.radians(max(-85.0, min(85.0, lat)))
    return (1.0 - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi) / 2.0 * (2**zoom)


def _fetch_satellite_mosaic(
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    zoom: int,
) -> PILImage.Image | None:
    """Fetch Esri World Imagery tiles covering bbox and crop pixel-aligned to the AOI."""
    tx0 = _lon_to_tile_x(min_lon, zoom)
    tx1 = _lon_to_tile_x(max_lon, zoom)
    ty0 = _lat_to_tile_y(max_lat, zoom)
    ty1 = _lat_to_tile_y(min_lat, zoom)

    x_start, x_end = int(math.floor(tx0)), int(math.floor(tx1))
    y_start, y_end = int(math.floor(ty0)), int(math.floor(ty1))
    if (x_end - x_start + 1) * (y_end - y_start + 1) > 16:
        return None

    tile_size = 256
    mosaic = PILImage.new("RGB", ((x_end - x_start + 1) * tile_size, (y_end - y_start + 1) * tile_size), (17, 24, 39))

    def _get_tile(coords: tuple[int, int]) -> tuple[int, int, PILImage.Image | None]:
        tx, ty = coords
        url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{zoom}/{ty}/{tx}"
        try:
            with httpx.Client(timeout=4.5, headers={"User-Agent": "PlanetIQ-PDF-Reporter/1.0"}) as client:
                r = client.get(url)
                if r.status_code == 200:
                    return tx, ty, PILImage.open(io.BytesIO(r.content)).convert("RGB")
        except Exception:  # noqa: BLE001
            return tx, ty, None
        return tx, ty, None

    jobs = [(tx, ty) for tx in range(x_start, x_end + 1) for ty in range(y_start, y_end + 1)]
    hits = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        for tx, ty, tile_img in pool.map(_get_tile, jobs):
            if tile_img is not None:
                mosaic.paste(tile_img, ((tx - x_start) * tile_size, (ty - y_start) * tile_size))
                hits += 1

    if hits == 0:
        return None

    left = int(round((tx0 - x_start) * tile_size))
    right = int(round((tx1 - x_start) * tile_size))
    top = int(round((ty0 - y_start) * tile_size))
    bottom = int(round((ty1 - y_start) * tile_size))
    if right <= left + 10 or bottom <= top + 10:
        return None
    return mosaic.crop((left, top, right, bottom))


def _render_satellite_aoi_map(analysis: AnalysisResponse) -> io.BytesIO:
    """Render high-DPI satellite basemap overlaid with the 25 AOI Red/Yellow/Green grid cells."""
    all_lons: list[float] = []
    all_lats: list[float] = []
    for feat in analysis.zones.features:
        coords = feat.geometry.get("coordinates", [[]])[0]
        for pt in coords:
            all_lons.append(float(pt[0]))
            all_lats.append(float(pt[1]))

    if all_lons and all_lats:
        min_lon, max_lon = min(all_lons), max(all_lons)
        min_lat, max_lat = min(all_lats), max(all_lats)
    else:
        d = max(0.009, analysis.radius_km / 111.0)
        min_lon, max_lon = analysis.lon - d, analysis.lon + d
        min_lat, max_lat = analysis.lat - d, analysis.lat + d

    pad_lon = (max_lon - min_lon) * 0.14
    pad_lat = (max_lat - min_lat) * 0.14
    view_min_lon, view_max_lon = min_lon - pad_lon, max_lon + pad_lon
    view_min_lat, view_max_lat = min_lat - pad_lat, max_lat + pad_lat

    zoom = 15 if analysis.radius_km <= 1.2 else (14 if analysis.radius_km <= 3.0 else 13)
    sat_img = _fetch_satellite_mosaic(view_min_lon, view_min_lat, view_max_lon, view_max_lat, zoom=zoom)

    fig, ax = plt.subplots(figsize=(5.4, 4.4), dpi=240)
    fig.patch.set_facecolor("#ffffff")
    if sat_img is not None:
        ax.imshow(sat_img, extent=[view_min_lon, view_max_lon, view_min_lat, view_max_lat], aspect="auto", zorder=1)
        basemap_note = "Esri World Imagery + GEE 5x5 AOI Stress Overlay"
    else:
        ax.set_facecolor("#0f172a")
        ax.grid(True, color="#334155", linestyle="--", linewidth=0.6, alpha=0.6)
        basemap_note = "Geospatial Coordinate Grid (Offline Basemap Fallback)"

    fill_map = {"green": "#10b981", "yellow": "#f59e0b", "red": "#ef4444"}
    for feat in analysis.zones.features:
        ring = feat.geometry.get("coordinates", [[]])[0]
        if len(ring) < 3:
            continue
        xs = [float(p[0]) for p in ring]
        ys = [float(p[1]) for p in ring]
        color_hex = fill_map.get(feat.properties.stress_level, "#f59e0b")
        poly = mpatches.Polygon(
            list(zip(xs, ys)),
            closed=True,
            facecolor=color_hex,
            edgecolor="#ffffff",
            linewidth=0.85,
            alpha=0.36 if sat_img is not None else 0.72,
            zorder=3,
        )
        ax.add_patch(poly)
        cx = sum(xs[:-1]) / max(1, len(xs) - 1)
        cy = sum(ys[:-1]) / max(1, len(ys) - 1)
        ax.text(
            cx,
            cy,
            str(feat.properties.health_score),
            ha="center",
            va="center",
            fontsize=7.2,
            fontweight="bold",
            color="#ffffff",
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "#0f172a", "alpha": 0.65, "edgecolor": "none"},
            zorder=5,
        )

    ax.scatter([analysis.lon], [analysis.lat], s=58, c="#38bdf8", edgecolors="#0f172a", linewidths=1.2, zorder=6)
    ax.set_xlim(view_min_lon, view_max_lon)
    ax.set_ylim(view_min_lat, view_max_lat)
    ax.tick_params(axis="both", labelsize=6.5, colors="#475569")
    ax.xaxis.set_major_formatter(plt.FormatStrFormatter("%.3f°"))
    ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.3f°"))
    ax.set_title(
        f"AOI Spatial Grid (±{analysis.radius_km:.1f} km) · {basemap_note}",
        fontsize=8.2,
        fontweight="bold",
        color="#0f172a",
        pad=8,
    )
    legend_handles = [
        mpatches.Patch(color="#10b981", label="Green (70–100)"),
        mpatches.Patch(color="#f59e0b", label="Yellow (40–69)"),
        mpatches.Patch(color="#ef4444", label="Red (0–39)"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=6.4, framealpha=0.9, facecolor="#ffffff")
    for spine in ax.spines.values():
        spine.set_edgecolor("#cbd5e1")
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=240)
    plt.close(fig)
    buf.seek(0)
    return buf


# ---------------------------------------------------------------------------
# Scientific Multi-Panel Matplotlib Charts
# ---------------------------------------------------------------------------


def _render_land_and_aqi_chart(report: PlanetIQReportData) -> io.BytesIO:
    """Create dual visual: 10m Dynamic World land composition & multi-scale AQI comparison."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 2.85), dpi=230, gridspec_kw={"width_ratios": [1.05, 1.0], "wspace": 0.30})
    fig.patch.set_facecolor("#ffffff")

    labels = ["Tree Canopy", "Surface Water", "Built-up Urban", "Crops / Bare"]
    vals = [
        report.land_ratios.tree_pct,
        report.land_ratios.water_pct,
        report.land_ratios.built_up_pct,
        float(report.land_ratios.other_pct or 0.0),
    ]
    palette = ["#10b981", "#0284c7", "#64748b", "#d97706"]
    y_pos = list(range(len(labels)))[::-1]
    bars = ax1.barh(y_pos, vals, color=palette, height=0.54, edgecolor="none")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=7.6, color="#1e293b")
    ax1.set_xlim(0, 114)
    ax1.set_xlabel("Share of AOI (%)", fontsize=7.4, color="#475569")
    ax1.set_title("10m Dynamic World Land Cover (Sum = 100%)", fontsize=8.3, fontweight="bold", color="#0f172a", pad=7)
    ax1.grid(axis="x", linestyle=":", alpha=0.55, color="#cbd5e1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for bar, v in zip(bars, vals):
        ax1.text(min(v + 2.0, 99), bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=7.4, fontweight="bold", color="#0f172a")

    sub_labels = ["Water", "Vegetation", "Pollution", "Overall"]
    sub_vals = [report.water_score, report.vegetation_score, report.pollution_score, report.overall_health_score]
    sub_colors = [
        "#10b981" if v >= 70 else ("#f59e0b" if v >= 40 else "#ef4444")
        for v in sub_vals
    ]
    x_pos = list(range(len(sub_labels)))
    vbars = ax2.bar(x_pos, sub_vals, color=sub_colors, width=0.50)
    ax2.axhspan(70, 100, color="#10b981", alpha=0.07)
    ax2.axhspan(40, 70, color="#f59e0b", alpha=0.07)
    ax2.axhspan(0, 40, color="#ef4444", alpha=0.07)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(sub_labels, fontsize=7.5, color="#1e293b")
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Health Index (0–100)", fontsize=7.4, color="#475569")
    ax2.set_title(
        f"Scores · EPA {report.us_epa_aqi} | CPCB {report.india_cpcb_naqi} | EEA {report.eu_eaqi}",
        fontsize=8.2,
        fontweight="bold",
        color="#0f172a",
        pad=7,
    )
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for bar, v in zip(vbars, sub_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 2.5, f"{v}", ha="center", fontsize=8.0, fontweight="bold", color="#0f172a")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=230, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    buf.seek(0)
    return buf


def _render_history_chart(report: PlanetIQReportData) -> io.BytesIO:
    """Render 3-panel historical satellite trajectory (2020–observed year)."""
    rows = sorted(report.history, key=lambda r: r.year)
    years = [r.year for r in rows]
    healths = [r.health_score for r in rows]
    ndvis = [r.ndvi for r in rows]
    lsts = [r.lst_c for r in rows]
    no2s = [r.no2_umol_m2 for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.7), dpi=230)
    fig.patch.set_facecolor("#ffffff")

    # Panel 1: Health Score
    ax = axes[0]
    ax.axhspan(70, 100, color="#10b981", alpha=0.09)
    ax.axhspan(40, 70, color="#f59e0b", alpha=0.09)
    ax.axhspan(0, 40, color="#ef4444", alpha=0.09)
    ax.plot(years, healths, marker="o", linewidth=2.2, color="#0f172a")
    for x, y in zip(years, healths):
        ax.text(x, y + 3.2, str(y), ha="center", fontsize=7.0, fontweight="bold", color="#0f172a")
    ax.set_ylim(0, 108)
    ax.set_title("Consistent Sat. Health Score", fontsize=8.3, fontweight="bold", color="#0f172a")
    ax.set_xticks(years)
    ax.set_xticklabels([f"{y}*" if y == 2020 else str(y) for y in years], fontsize=6.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel 2: NDVI Greenness
    ax2 = axes[1]
    ax2.plot(years, ndvis, marker="s", linewidth=2.2, color="#059669")
    ax2.fill_between(years, ndvis, color="#10b981", alpha=0.14)
    for x, y in zip(years, ndvis):
        ax2.text(x, y + 0.015, f"{y:.2f}", ha="center", fontsize=6.7, color="#065f46")
    y_min = max(-0.2, min(ndvis) - 0.06) if ndvis else 0
    y_max = min(1.0, max(ndvis) + 0.08) if ndvis else 1
    ax2.set_ylim(y_min, y_max)
    ax2.set_title("Sentinel-2 NDVI Trend", fontsize=8.4, fontweight="bold", color="#0f172a")
    ax2.set_xticks(years)
    ax2.tick_params(labelsize=6.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel 3: LST Heat & NO2 Pollution
    ax3 = axes[2]
    ax3.plot(years, lsts, marker="^", linewidth=2.0, color="#dc2626", label="LST (°C)")
    ax3.set_title("Thermal LST (°C) & NO₂", fontsize=8.4, fontweight="bold", color="#0f172a")
    ax3.set_xticks(years)
    ax3.tick_params(axis="x", labelsize=6.8)
    ax3.tick_params(axis="y", labelsize=6.8, colors="#dc2626")
    ax3.spines["top"].set_visible(False)
    ax3_r = ax3.twinx()
    ax3_r.plot(years, no2s, marker="d", linestyle="--", linewidth=1.8, color="#6366f1", label="NO₂ (µmol/m²)")
    ax3_r.tick_params(axis="y", labelsize=6.5, colors="#4f46e5")
    ax3_r.spines["top"].set_visible(False)
    lines = ax3.get_lines() + ax3_r.get_lines()
    ax3.legend(lines, ["LST °C", "S5P NO₂"], loc="upper left", fontsize=6.3, framealpha=0.85)

    plt.tight_layout(pad=1.0)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=230)
    plt.close(fig)
    buf.seek(0)
    return buf


def _render_forecast_chart(report: PlanetIQReportData) -> io.BytesIO:
    """Render 2y/5y/10y No Action vs Sustainable Intervention trajectory."""
    base_y = report.observed_year
    base_score = report.overall_health_score
    horizons = [0, 2, 5, 10]
    base_track = [base_score]
    high_stress = [base_score]
    interv = [base_score]
    for h in (2, 5, 10):
        bd = next((p.health_score for p in report.projections if p.horizon_years == h and p.scenario == "baseline_drift"), None)
        hs = next((p.health_score for p in report.projections if p.horizon_years == h and p.scenario in ("high_stress", "no_action")), base_score)
        si = next((p.health_score for p in report.projections if p.horizon_years == h and p.scenario == "sustainable_intervention"), base_score)
        base_track.append(bd if bd is not None else hs)
        high_stress.append(hs)
        interv.append(si)

    x_years = [base_y + h for h in horizons]
    fig, ax = plt.subplots(figsize=(8.2, 2.55), dpi=230)
    fig.patch.set_facecolor("#ffffff")
    ax.axhspan(70, 100, color="#10b981", alpha=0.07)
    ax.axhspan(40, 70, color="#f59e0b", alpha=0.07)
    ax.axhspan(0, 40, color="#ef4444", alpha=0.07)

    ax.plot(x_years, high_stress, marker="o", linestyle=":", linewidth=2.0, color="#dc2626", label="High-Stress (SSP5-8.5 + Urban Drift)")
    ax.plot(x_years, base_track, marker="s", linestyle="--", linewidth=2.1, color="#2563eb", label="Baseline Drift (SSP2-4.5 + Damped 20y Trend)")
    ax.plot(x_years, interv, marker="o", linewidth=2.4, color="#059669", label="Sustainable Intervention (Baseline + AOI Delta)")
    ax.fill_between(x_years, high_stress, interv, color="#10b981", alpha=0.09)

    for x, y_hs, y_bd, y_si in zip(x_years, high_stress, base_track, interv):
        ax.text(x, y_hs - 5.8, f"{y_hs}", ha="center", fontsize=7.2, fontweight="bold", color="#b91c1c")
        if y_bd != y_hs and y_bd != y_si:
            ax.text(x + 0.18, y_bd, f"{y_bd}", ha="left", fontsize=7.2, fontweight="bold", color="#1d4ed8")
        if y_si != y_hs:
            ax.text(x, y_si + 3.2, f"{y_si}", ha="center", fontsize=7.2, fontweight="bold", color="#047857")

    ax.set_xticks(x_years)
    ax.set_xticklabels([f"{y}\n(+{h}y)" if h > 0 else f"{y}\n(Baseline)" for y, h in zip(x_years, horizons)], fontsize=7.6)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Projected Health Index (0–100)", fontsize=7.6, color="#475569")
    ax.set_title("Future Scenario Projections — 20y Damped Trend + NASA/GDDP-CMIP6 (Conformal CI)", fontsize=8.4, fontweight="bold", color="#0f172a")
    ax.legend(loc="upper left", fontsize=7.0, framealpha=0.92)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=230)
    plt.close(fig)
    buf.seek(0)
    return buf


# ---------------------------------------------------------------------------
# Running Header / Footer Canvas
# ---------------------------------------------------------------------------


class _PlanetIQCanvas(canvas.Canvas):
    """Canvas adding crisp running header, footer, and Page X of Y numbering."""

    def __init__(self, *args: Any, location_title: str = "", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []
        self._location_title = location_title

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        total = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(total)
            super().showPage()
        super().save()

    def _draw_chrome(self, total_pages: int) -> None:
        page_num = self.getPageNumber()
        w, h = A4
        self.saveState()
        # Top thin bar on pages 2+
        if page_num > 1:
            self.setStrokeColor(BORDER)
            self.setLineWidth(0.6)
            self.line(16 * mm, h - 13 * mm, w - 16 * mm, h - 13 * mm)
            self.setFont("PIQ-SansBold", 7.5)
            self.setFillColor(EMERALD)
            self.drawString(16 * mm, h - 10.5 * mm, "PLANETIQ · ENVIRONMENTAL INTELLIGENCE DOSSIER")
            self.setFont("PIQ-Sans", 7.5)
            self.setFillColor(SLATE_MUTED)
            self.drawRightString(w - 16 * mm, h - 10.5 * mm, self._location_title[:56])

        # Bottom running footer
        self.setStrokeColor(BORDER)
        self.setLineWidth(0.5)
        self.line(16 * mm, 13 * mm, w - 16 * mm, 13 * mm)
        self.setFont("PIQ-Sans", 7.2)
        self.setFillColor(SLATE_MUTED)
        self.drawString(16 * mm, 9 * mm, "Sources: Google Earth Engine (Sentinel-2, Dynamic World V1, Landsat, S5P) · Open-Meteo CAMS · OpenAlex")
        self.setFont("PIQ-SansBold", 7.5)
        self.setFillColor(SLATE)
        self.drawRightString(w - 16 * mm, 9 * mm, f"Page {page_num} of {total_pages}")
        self.restoreState()


# ---------------------------------------------------------------------------
# Main PDF Builder
# ---------------------------------------------------------------------------


def build_environmental_pdf(
    *,
    analysis: AnalysisResponse,
    report: PlanetIQReportData,
    forecasts: list[ForecastMetricDelta],
    policy_research: PolicyResearchSummary | None = None,
    backtest: BacktestSummary | None = None,
) -> bytes:
    """Build a multi-page publication-grade PlanetIQ PDF dossier."""
    _register_fonts()
    styles = getSampleStyleSheet()

    st_kicker = ParagraphStyle("PIQKicker", fontName="PIQ-SansBold", fontSize=7.8, textColor=colors.HexColor("#6ee7b7"), leading=10)
    st_cover_title = ParagraphStyle("PIQCoverTitle", fontName="PIQ-SerifBold", fontSize=17.5, textColor=WHITE, leading=22)
    st_cover_sub = ParagraphStyle("PIQCoverSub", fontName="PIQ-Sans", fontSize=8.8, textColor=colors.HexColor("#cbd5e1"), leading=12.5)
    st_h2 = ParagraphStyle("PIQH2", fontName="PIQ-SerifBold", fontSize=12.5, textColor=NAVY, leading=16, spaceBefore=6, spaceAfter=4)
    st_h3 = ParagraphStyle("PIQH3", fontName="PIQ-SansBold", fontSize=9.5, textColor=SLATE_DARK, leading=13, spaceBefore=4, spaceAfter=3)
    st_body = ParagraphStyle("PIQBody", parent=styles["Normal"], fontName="PIQ-Sans", fontSize=8.6, textColor=SLATE_DARK, leading=12.5)
    st_small = ParagraphStyle("PIQSmall", fontName="PIQ-Sans", fontSize=7.6, textColor=SLATE, leading=10.8)
    st_tbl_hdr = ParagraphStyle("PIQTblHdr", fontName="PIQ-SansBold", fontSize=7.4, textColor=WHITE, leading=9.5)
    st_tbl_hdr_c = ParagraphStyle("PIQTblHdrC", fontName="PIQ-SansBold", fontSize=7.3, textColor=WHITE, leading=9.5, alignment=1)
    st_tbl_cell = ParagraphStyle("PIQTblCell", fontName="PIQ-Sans", fontSize=7.4, textColor=SLATE_DARK, leading=9.8)
    st_link = ParagraphStyle("PIQLink", fontName="PIQ-Sans", fontSize=7.8, textColor=BLUE, leading=10.5)

    stress_fg, stress_bg, _ = _stress_palette(analysis.scores.stress_level)
    raw_mean = (report.water_score + report.vegetation_score + report.pollution_score) / 3.0

    # Generate high-DPI visual charts & satellite mosaic concurrently
    with ThreadPoolExecutor(max_workers=4) as pool:
        f_map = pool.submit(_render_satellite_aoi_map, analysis)
        f_land = pool.submit(_render_land_and_aqi_chart, report)
        f_hist = pool.submit(_render_history_chart, report)
        f_fore = pool.submit(_render_forecast_chart, report)
        map_buf = f_map.result()
        land_buf = f_land.result()
        hist_buf = f_hist.result()
        fore_buf = f_fore.result()

    out = io.BytesIO()
    doc = SimpleDocTemplate(
        out,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=17 * mm,
        bottomMargin=17 * mm,
        title=f"PlanetIQ Environmental Intelligence Report — {analysis.name}",
        author="PlanetIQ Environmental Intelligence Engine",
    )
    usable_w = A4[0] - 32 * mm
    story: list[Any] = []

    # ---------------- PAGE 1: Cover Banner, KPI Strip, Satellite Map ----------------
    banner_left = [
        Paragraph("PLANETIQ · GLOBAL ENVIRONMENTAL INTELLIGENCE DOSSIER", st_kicker),
        Spacer(1, 3),
        Paragraph(_esc(analysis.name), st_cover_title),
        Spacer(1, 2),
        Paragraph(
            _esc(
                f"{analysis.display_name} · Lat {report.latitude:.4f}, Lon {report.longitude:.4f} · "
                f"AOI ±{report.aoi_radius_km:.1f} km · Observed Year {report.observed_year}"
            ),
            st_cover_sub,
        ),
    ]
    score_box = Table(
        [
            [Paragraph("<font size=7.5 color='#64748b'><b>ENVIRONMENTAL HEALTH</b></font>", st_small)],
            [Paragraph(f"<font size=22 color='{stress_fg.hexval()}'><b>{report.overall_health_score}</b></font><font size=10 color='#64748b'>/100</font>", st_body)],
            [Paragraph(f"<font size=7.8 color='{stress_fg.hexval()}'><b>{_esc(analysis.scores.stress_label)}</b></font>", st_small)],
        ],
        colWidths=[42 * mm],
    )
    score_box.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), stress_bg),
            ("BOX", (0, 0), (-1, -1), 1.0, stress_fg),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ])
    )
    cover_tbl = Table([[banner_left, score_box]], colWidths=[usable_w - 46 * mm, 46 * mm])
    cover_tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), NAVY),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 12),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 11),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 11),
        ])
    )
    story.append(cover_tbl)
    story.append(Spacer(1, 7))

    # 4 KPI Cards
    kpi_cards = []
    for k_title, k_val, k_sub, k_col in [
        ("COMPOSITE EHI", f"{report.overall_health_score}/100", f"Mean ({report.water_score},{report.vegetation_score},{report.pollution_score})={raw_mean:.1f}", stress_fg),
        ("WATER & HYDROLOGY", f"{report.water_score}/100", f"Inland {report.land_ratios.water_pct:.1f}% · MNDWI {report.mndwi:.3f}", BLUE),
        ("VEGETATION / BIOME", f"{report.vegetation_score}/100", f"Tree {report.land_ratios.tree_pct:.1f}% · NDVI {report.ndvi:.3f}", EMERALD),
        ("AIR & CHRONIC", f"{report.pollution_score}/100", f"{report.pm25_ug_m3:.1f} µg/m³ ({report.who_annual_ratio:.1f}x WHO) · EPA {report.us_epa_aqi}", AMBER),
    ]:
        kpi_cards.append(
            [
                Paragraph(f"<font size=7.2 color='#64748b'><b>{k_title}</b></font>", st_small),
                Paragraph(f"<font size=14 color='{k_col.hexval()}'><b>{k_val}</b></font>", st_body),
                Paragraph(f"<font size=7.2 color='#334155'>{_esc(k_sub)}</font>", st_small),
            ]
        )
    kpi_row = Table([kpi_cards], colWidths=[usable_w / 4] * 4)
    kpi_row.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), SURFACE),
            ("BOX", (0, 0), (-1, -1), 0.75, BORDER),
            ("INNERGRID", (0, 0), (-1, -1), 0.75, BORDER),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ])
    )
    story.append(kpi_row)
    story.append(Spacer(1, 8))

    # Satellite Map + Diagnostic Reasons side-by-side
    map_img = Image(map_buf, width=88 * mm, height=71 * mm)
    diag_items: list[Any] = [
        Paragraph("Key Classification Drivers", st_h3),
        Paragraph(
            f"• <b>10m Dynamic World Land Cover:</b> {report.land_ratios.tree_pct:.1f}% tree canopy, "
            f"{report.land_ratios.built_up_pct:.1f}% built-up, {report.land_ratios.water_pct:.1f}% surface water, "
            f"{float(report.land_ratios.other_pct or 0):.1f}% crops/bare/grass (sum = 100.0%).",
            st_small,
        ),
        Spacer(1, 2.5),
        Paragraph(
            f"• <b>Canopy &amp; Urban Heat:</b> {'Sparse' if report.land_ratios.tree_pct < 12.0 else 'Observed'} tree cover "
            f"({report.land_ratios.tree_pct:.1f}%, NDVI {report.ndvi:.2f}, EVI {report.evi:.2f}) with daytime Landsat LST at {report.lst_c:.1f} °C.",
            st_small,
        ),
        Spacer(1, 2.5),
        Paragraph(
            f"• <b>Atmospheric Burden ({100 - report.pollution_score}%):</b> PM2.5 {report.pm25_ug_m3:.1f} µg/m³ "
            f"(US EPA AQI {report.us_epa_aqi} · India CPCB NAQI {report.india_cpcb_naqi} · EU EAQI {report.eu_eaqi}) "
            f"&amp; Sentinel-5P NO₂ {report.no2_umol_m2:.1f} µmol/m².",
            st_small,
        ),
        Spacer(1, 2.5),
        Paragraph(f"• <b>Hydrology:</b> {_esc(report.water_classification_text())}.", st_small),
        Spacer(1, 5),
        Paragraph("OpenStreetMap Urban Context (AOI)", st_h3),
        Paragraph(
            f"Water bodies indexed: <b>{analysis.osm_context.water_features}</b> · "
            f"Green parks/forests: <b>{analysis.osm_context.green_features}</b> · "
            f"Arterial/major roads: <b>{analysis.osm_context.major_roads}</b> · "
            f"Sampled buildings: <b>{analysis.osm_context.buildings_sampled}</b>",
            st_small,
        ),
    ]
    map_row = Table([[map_img, diag_items]], colWidths=[91 * mm, usable_w - 91 * mm])
    map_row.setStyle(
        TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (0, 0), 6),
            ("LEFTPADDING", (1, 0), (1, 0), 6),
            ("RIGHTPADDING", (1, 0), (1, 0), 0),
        ])
    )
    story.append(map_row)
    story.append(Spacer(1, 7))
    story.append(Image(land_buf, width=usable_w, height=58 * mm))

    # ---------------- PAGE 2: Telemetry & Multi-Year Historical Analysis ----------------
    story.append(PageBreak())
    story.append(Paragraph("Multi-Sensor Satellite & Air Quality Telemetry", st_h2))
    story.append(Paragraph(f"Data Stack: {_esc(analysis.data_source)}", st_small))
    story.append(Spacer(1, 4))

    m = analysis.metrics
    prov = analysis.provenance or {}
    raw_telemetry = [
        ("Biome", "Köppen-Geiger / Ecoregion", f"{m.koppen_class or 'Global'} · {m.ecoregion_name or prov.get('resolve_ecoregion', 'Terrestrial')}", "RESOLVE/ECOREGIONS/2017"),
        ("Vegetation", "NDVI / EVI (Growing Season)", f"{m.ndvi:.4f} / {m.evi:.4f}", f"Sentinel-2 Cloud Score+ ({prov.get('s2_clear_scenes', '?')} scenes)"),
        ("Vegetation", "10m Fused Tree Canopy", f"{report.land_ratios.tree_pct:.1f}%", "Dynamic World V1 + ESA WorldCover v200"),
        ("Hydrology", "Inland Water / JRC Change", f"{report.land_ratios.water_pct:.1f}% (MNDWI {m.mndwi:.3f}) / {m.jrc_water_change_pct:+.1f}%", "JRC GSW v1.4 (Ocean masked)" if m.coastal_ocean_masked else "JRC GSW v1.4 + MNDWI"),
        ("Hydrology", "Runoff / Soil Wetness / Water Qual", f"Built {report.land_ratios.built_up_pct:.1f}% · Soil {m.soil_wetness_index if m.soil_wetness_index is not None else 'N/A'} · NDCI {m.inland_water_ndci if m.inland_water_ndci is not None else 'N/A'}", "NASA POWER + S2 Optical"),
        ("Thermal", "Landsat LST & Rural UHI ΔLST", f"{m.lst_c:.2f} °C ({m.lst_anomaly_c:+.2f} °C vs rural {m.rural_lst_c:.1f} °C)" if m.rural_lst_c is not None else f"{m.lst_c:.2f} °C", f"Landsat 8/9 C2 ({prov.get('landsat_clear_scenes', '?')} scenes)"),
        ("Air Quality", "Annual PM2.5 & Chronic Ratio", f"{m.pm25:.1f} µg/m³ ({m.who_2021_annual_ratio or report.who_annual_ratio:.1f}x WHO 5 µg/m³; {m.national_annual_ratio:.2f}x nat. limit)", _esc(m.aqi_source)),
        ("Air Quality", "24h-Equivalent AQI Scales", f"US EPA {report.us_epa_aqi} · India CPCB {report.india_cpcb_naqi} · 2024 EU EAQI {report.eu_eaqi}", _esc(m.aqi_basis or "24h-equivalent from full-year mean")),
        ("Atmosphere", "S5P NO₂ / SO₂ / CO / Aerosol", f"{m.no2_umol_m2:.1f} / {m.so2_umol_m2:.1f} µmol/m² · {m.co_mmol_m2:.1f} mmol/m² · AI {m.aerosol_index:.2f}", "Sentinel-5P OFFL (qa >= 0.75)"),
    ]
    telemetry_rows: list[Any] = [[
        Paragraph("Domain", st_tbl_hdr),
        Paragraph("Indicator / Metric", st_tbl_hdr),
        Paragraph("Observed Value", st_tbl_hdr),
        Paragraph("Sensor / Dataset Reference", st_tbl_hdr),
    ]]
    for dom, ind, val_s, ref_s in raw_telemetry:
        telemetry_rows.append([
            Paragraph(f"<b>{_esc(dom)}</b>", st_tbl_cell),
            Paragraph(_esc(ind), st_tbl_cell),
            Paragraph(_esc(val_s), st_tbl_cell),
            Paragraph(_esc(ref_s), st_tbl_cell),
        ])
    t_tbl = Table(telemetry_rows, colWidths=[22 * mm, 42 * mm, 64 * mm, usable_w - 128 * mm])
    t_tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), SLATE_DARK),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, SURFACE]),
            ("GRID", (0, 0), (-1, -1), 0.45, BORDER),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ])
    )
    story.append(t_tbl)
    story.append(Spacer(1, 8))

    story.append(Paragraph(f"Consistent Satellite Observations (2020–{report.observed_year})", st_h2))
    story.append(
        Paragraph(
            f"All years use the identical ±{report.aoi_radius_km:.1f} km AOI and evaluate TROPOMI columns uniformly (zero CAMS PM2.5 cliff in {report.observed_year}). "
            f"*2020 is flagged as a COVID-19 lockdown anomaly year and excluded from baseline atmospheric drift fits.",
            st_small,
        )
    )
    story.append(Spacer(1, 4))
    story.append(Image(hist_buf, width=usable_w, height=58 * mm))
    story.append(Spacer(1, 5))

    hist_rows: list[Any] = [[
        Paragraph("Year", st_tbl_hdr_c),
        Paragraph("Health", st_tbl_hdr_c),
        Paragraph("NDVI", st_tbl_hdr_c),
        Paragraph("MNDWI", st_tbl_hdr_c),
        Paragraph("Tree %", st_tbl_hdr_c),
        Paragraph("Water %", st_tbl_hdr_c),
        Paragraph("LST (°C)", st_tbl_hdr_c),
        Paragraph("NO₂ (µmol/m²)", st_tbl_hdr_c),
    ]]
    for r in sorted(report.history, key=lambda x: x.year):
        hist_rows.append([
            str(r.year),
            f"{r.health_score}/100",
            f"{r.ndvi:.3f}",
            f"{r.mndwi:.3f}",
            f"{r.tree_pct:.1f}%",
            f"{r.water_pct:.1f}%",
            f"{r.lst_c:.1f} °C",
            f"{r.no2_umol_m2:.1f}",
        ])
    h_tbl = Table(hist_rows, colWidths=[16 * mm, 19 * mm, 19 * mm, 21 * mm, 19 * mm, 20 * mm, 24 * mm, usable_w - 138 * mm])
    h_tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("FONTNAME", (0, 1), (-1, -1), "PIQ-Mono"),
            ("FONTSIZE", (0, 1), (-1, -1), 7.5),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, SURFACE_ALT]),
            ("GRID", (0, 0), (-1, -1), 0.45, BORDER),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ])
    )
    story.append(h_tbl)

    # ---------------- PAGE 3: Future Scenarios & AI Action Recommendations ----------------
    story.append(PageBreak())
    story.append(Paragraph("Future Scenario Projections (2, 5 & 10 Years)", st_h2))
    bt_line = (
        f" · Backtest MAE: ±{backtest.mae_health_pts:.1f} pts (RMSE {backtest.rmse_health_pts:.1f}) · Span: {backtest.history_span_years} yrs · "
        f"CMIP6: {backtest.cmip6_model_count} GCMs · Coverage: {backtest.empirical_coverage_90} · "
        f"Reliability: {backtest.reliability_badge}"
        if backtest is not None
        else ""
    )
    story.append(
        Paragraph(
            f"Projections fit damped Theil-Sen drift (φ=0.86) on a 20-year MODIS + ERA5-Land backbone coupled with NASA/GDDP-CMIP6 (SSP2-4.5 / SSP5-8.5) delta forcing and split-conformal 90% intervals.{_esc(bt_line)}",
            st_small,
        )
    )
    story.append(Spacer(1, 3))
    story.append(Image(fore_buf, width=usable_w, height=51 * mm))
    story.append(Spacer(1, 4))

    proj_rows: list[Any] = [[
        Paragraph("Horizon", st_tbl_hdr),
        Paragraph("Scenario Path", st_tbl_hdr),
        Paragraph("Health (90% CI)", st_tbl_hdr_c),
        Paragraph("Veg Δ", st_tbl_hdr_c),
        Paragraph("Water Δ", st_tbl_hdr_c),
        Paragraph("Air Δ", st_tbl_hdr_c),
        Paragraph("Model / Climate Basis", st_tbl_hdr),
    ]]
    scen_labels = {
        "high_stress": "High-Stress (SSP5-8.5)",
        "no_action": "High-Stress (Urban Drift)",
        "baseline_drift": "Baseline Drift (SSP2-4.5)",
        "sustainable_intervention": "Intervention (+AOI)",
    }
    for p in report.projections:
        f_match = next((f for f in forecasts if f.horizon_years == p.horizon_years and f.scenario == p.scenario), None)
        scen_label = scen_labels.get(p.scenario, p.scenario)
        model_label = f_match.model_used if f_match else "CMIP6 + Damped 20y Trend"
        ci_txt = (
            f"{p.health_score}/100 ({f_match.health_ci_low}–{f_match.health_ci_high})"
            if f_match and f_match.health_ci_low is not None and f_match.health_ci_high is not None
            else f"{p.health_score}/100"
        )
        proj_rows.append([
            Paragraph(f"<b>+{p.horizon_years} Yr</b>", st_tbl_cell),
            Paragraph(_esc(scen_label), st_tbl_cell),
            Paragraph(f"<b>{_esc(ci_txt)}</b>", st_tbl_cell),
            Paragraph(f"{p.veg_delta_pct:+.1f}%", st_tbl_cell),
            Paragraph(f"{p.water_delta_pct:+.1f}%", st_tbl_cell),
            Paragraph(f"{p.air_delta_pct:+.1f}%", st_tbl_cell),
            Paragraph(_esc(model_label), st_small),
        ])
    p_tbl = Table(proj_rows, colWidths=[15 * mm, 36 * mm, 27 * mm, 14 * mm, 15 * mm, 14 * mm, usable_w - 121 * mm])
    p_tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), SLATE_DARK),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, SURFACE]),
            ("GRID", (0, 0), (-1, -1), 0.45, BORDER),
            ("TOPPADDING", (0, 0), (-1, -1), 2.2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ])
    )
    story.append(p_tbl)
    story.append(Spacer(1, 5))

    story.append(Paragraph("AI-Tailored Environmental Action Plan", st_h2))
    for rec in analysis.recommendations:
        badge_col = RED if rec.priority == "HIGH" else (AMBER if rec.priority == "MEDIUM" else EMERALD)
        card = Table(
            [
                [
                    Paragraph(f"<font color='{badge_col.hexval()}'><b>[{_esc(rec.priority)} · {_esc(rec.category.upper())}]</b></font>  <b>{_esc(rec.title)}</b>", st_body),
                ],
                [
                    Paragraph(
                        f"<b>Empirical Trigger:</b> {_esc(rec.reason)}<br/>"
                        f"<b>Recommended Intervention:</b> {_esc(rec.action)}<br/>"
                        f"<b>Expected Ecological Benefit:</b> {_esc(rec.intended_benefit)}",
                        st_small,
                    ),
                ],
            ],
            colWidths=[usable_w],
        )
        card.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), SURFACE),
                ("BOX", (0, 0), (-1, -1), 0.65, BORDER),
                ("LINEBEFORE", (0, 0), (0, -1), 3.0, badge_col),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ])
        )
        story.append(KeepTogether([card, Spacer(1, 5)]))

    # ---------------- PAGE 4: Scientific Literature, Government Schemes & Methodology ----------------
    story.append(PageBreak())
    story.append(Paragraph("Scientific Literature, Policy Schemes & Environmental Research", st_h2))
    if policy_research and policy_research.articles:
        story.append(
            Paragraph(
                f"<b>Policy &amp; Research Momentum Score:</b> {policy_research.policy_momentum_score:.0f}/100 "
                f"({policy_research.schemes_found} government schemes, {policy_research.blogs_found} environmental blogs, "
                f"{policy_research.research_papers_found} OpenAlex peer-reviewed works).",
                st_body,
            )
        )
        story.append(Spacer(1, 3))
        for syn in policy_research.synthesis:
            story.append(Paragraph(f"• {_esc(syn)}", st_small))
        story.append(Spacer(1, 5))

        # Select balanced coverage across OpenAlex studies, government schemes, blogs, and local reporting
        buckets: dict[str, list[Any]] = {
            "scientific_research": [],
            "government_scheme": [],
            "environmental_blog": [],
            "local_news": [],
        }
        for art in policy_research.articles:
            buckets.setdefault(art.category, []).append(art)
        curated: list[Any] = []
        for cat_key, quota in (("scientific_research", 3), ("government_scheme", 3), ("environmental_blog", 1), ("local_news", 1)):
            curated.extend(buckets.get(cat_key, [])[:quota])
        if len(curated) < 8:
            seen_u = {id(x) for x in curated}
            for art in policy_research.articles:
                if id(art) not in seen_u:
                    curated.append(art)
                if len(curated) >= 8:
                    break

        res_rows: list[Any] = [[
            Paragraph("Type / Domain", st_tbl_hdr),
            Paragraph("Publication / Government Scheme / Research Source (Clickable)", st_tbl_hdr),
            Paragraph("Date", st_tbl_hdr),
        ]]
        for art in curated:
            cat_label = {
                "government_scheme": "Gov Scheme",
                "environmental_blog": "Env Blog",
                "local_news": "Policy News",
                "scientific_research": "Peer-Reviewed",
            }.get(art.category, art.category)
            link_html = f'<a href="{_esc(art.url)}" color="#0284c7"><u>{_esc(art.title[:105])}</u></a><br/><font color="#64748b">{_esc(art.source)} · {_esc(art.summary_note[:95])}</font>'
            res_rows.append([
                Paragraph(f"<b>{_esc(cat_label)}</b><br/><font color='#64748b'>{_esc(art.domain_tag)}</font>", st_small),
                Paragraph(link_html, st_link),
                Paragraph(_esc(art.published_date or "Recent"), st_small),
            ])
        r_tbl = Table(res_rows, colWidths=[27 * mm, usable_w - 51 * mm, 24 * mm])
        r_tbl.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
                ("FONTNAME", (0, 0), (-1, 0), "PIQ-SansBold"),
                ("FONTSIZE", (0, 0), (-1, 0), 7.6),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, SURFACE]),
                ("GRID", (0, 0), (-1, -1), 0.45, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ])
        )
        story.append(r_tbl)
    else:
        story.append(
            Paragraph(
                "Live web policy/OpenAlex fetch was unavailable during offline export; benchmark regulatory references remain active below.",
                st_small,
            )
        )

    story.append(Spacer(1, 4))
    story.append(Paragraph("Data Provenance, Confidence Tiers & Methodology", st_h2))
    pillars = (prov.get("pillar_confidence") or {}) if isinstance(prov, dict) else {}
    oaq_extra = (
        f" · Nearest: {prov.get('openaq_station_name')} ({prov.get('openaq_distance_km')} km, {prov.get('openaq_coverage_pct')}% days)"
        if prov.get("openaq_station_name")
        else ""
    )
    prov_rows: list[Any] = [
        [Paragraph("Provenance Dimension", st_tbl_hdr), Paragraph("Verified Audit Metadata", st_tbl_hdr)],
        [Paragraph("<b>EO Optical & Thermal Vintage</b>", st_tbl_cell), Paragraph(_esc(f"{prov.get('growing_season_label', 'Growing Season')} ({prov.get('growing_season_window', report.observed_year)}) · S2 clear scenes: {prov.get('s2_clear_scenes', 'N/A')} · Landsat C2 clear scenes: {prov.get('landsat_clear_scenes', 'N/A')}"), st_small)],
        [Paragraph("<b>CAMS Domain & Grid Snap</b>", st_tbl_cell), Paragraph(_esc(f"{prov.get('cams_domain', 'cams_global')} (~{prov.get('cams_resolution_km', 45)} km) · Snapped ({prov.get('cams_snapped_lat', 'N/A')}, {prov.get('cams_snapped_lon', 'N/A')}) · {prov.get('aq_averaging_period', 'Full-year CAMS hourly mean')}"), st_small)],
        [Paragraph("<b>OpenAQ Ground Calibration</b>", st_tbl_cell), Paragraph(_esc(f"{prov.get('openaq_status', 'Not configured')}{oaq_extra}"), st_small)],
        [Paragraph("<b>Pillar Confidence Tiers</b>", st_tbl_cell), Paragraph(_esc(f"Vegetation: {pillars.get('vegetation', 'Medium')} · Water/Hydrology: {pillars.get('water_hydrology', 'Medium')} · Thermal UHI: {pillars.get('thermal_uhi', 'Medium')} · Air Quality: {pillars.get('air_quality', 'Low')}"), st_small)],
    ]
    prov_tbl = Table(prov_rows, colWidths=[46 * mm, usable_w - 46 * mm])
    prov_tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), SLATE_DARK),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, SURFACE]),
            ("GRID", (0, 0), (-1, -1), 0.45, BORDER),
            ("TOPPADDING", (0, 0), (-1, -1), 2.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ])
    )
    story.append(prov_tbl)
    story.append(Spacer(1, 3))

    method_notes = [
        "<b>Vegetation &amp; Biome Normalization:</b> Sentinel-2 SR masked with Cloud Score+ (cs_cdf &gt;= 0.60), ESA WorldCover v200 &amp; target-year Meta Canopy Height (.mosaic()); scored vs. Beck Köppen-Geiger &amp; RESOLVE 2017 biome quantiles and rural ΔLST.",
        "<b>Hydrology &amp; Water Health:</b> Evaluates catchment impervious runoff, JRC/GSW1_4 occurrence change, ECMWF ERA5-Land (P - ET) + NASA POWER soil moisture, and inland S2 optical turbidity/NDCI (marine oceans masked).",
        "<b>Air Quality &amp; 2024–2025 Regulatory Indices:</b> Annual PM2.5 evaluated against WHO 2021 (5 µg/m³) &amp; national annual limits; May 2024 US EPA, continuous India CPCB (60–90→100–200), and Revised 2024 EEA EU EAQI (0–5, 5–15, 15–50, 50–90, 90–140) labeled explicitly as 24h-equivalent.",
        "<b>Attribution &amp; Prototype Notice:</b> Air &amp; ERA5 archives via Open-Meteo / Copernicus CAMS (CC BY 4.0) &amp; OpenAQ v3. PlanetIQ is a research intelligence platform (unrelated to commercial PlanetiQ GNSS-RO).",
    ]
    for note in method_notes:
        story.append(Paragraph(f"• {note}", st_small))
        story.append(Spacer(1, 2.5))

    doc.build(
        story,
        canvasmaker=lambda *args, **kwargs: _PlanetIQCanvas(*args, location_title=f"{analysis.name} ({report.latitude:.4f}, {report.longitude:.4f})", **kwargs),
    )
    return out.getvalue()
