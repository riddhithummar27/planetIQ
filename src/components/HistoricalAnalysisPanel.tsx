import { useEffect, useMemo, useState } from 'react'
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { Activity, Building2, Droplets, Flame, Leaf, RefreshCw, Sparkles, Wind } from 'lucide-react'
import type { AnalysisResponse, HistoricalPoint } from '../types'

interface Props {
  analysis: AnalysisResponse
  loading: boolean
  onRefreshHistory: () => void
}

type ChartMode = 'scores' | 'landcover' | 'indices' | 'climate'

function formatSigned(val: number, decimals = 1, unit = ''): string {
  const prefix = val > 0 ? '+' : ''
  return `${prefix}${val.toFixed(decimals)}${unit}`
}

function deriveRatios(pt: HistoricalPoint) {
  const tree =
    typeof pt.tree_ratio_pct === 'number'
      ? pt.tree_ratio_pct
      : Math.max(0, Math.min(95, (pt.ndvi - 0.08) * 145))
  const water =
    typeof pt.water_ratio_pct === 'number'
      ? pt.water_ratio_pct
      : Math.max(0, Math.min(95, (pt.mndwi + 0.18) * 95))
  const built =
    typeof pt.built_ratio_pct === 'number'
      ? pt.built_ratio_pct
      : Math.max(2, Math.min(96, pt.urban_fraction * 100))
  return {
    tree: Number(tree.toFixed(1)),
    water: Number(water.toFixed(1)),
    built: Number(built.toFixed(1)),
  }
}

export function HistoricalAnalysisPanel({ analysis, loading, onRefreshHistory }: Props) {
  const sortedHistory = useMemo(
    () => [...analysis.history].sort((a, b) => a.year - b.year),
    [analysis.history],
  )

  const [baseYear, setBaseYear] = useState<number>(() => sortedHistory[0]?.year ?? 2020)
  const [targetYear, setTargetYear] = useState<number>(
    () => sortedHistory[sortedHistory.length - 1]?.year ?? 2025,
  )
  const [chartMode, setChartMode] = useState<ChartMode>('scores')

  useEffect(() => {
    if (sortedHistory.length === 0) return
    setBaseYear(sortedHistory[0].year)
    setTargetYear(sortedHistory[sortedHistory.length - 1].year)
  }, [analysis.name, sortedHistory.length])

  const basePoint = sortedHistory.find((h) => h.year === baseYear) ?? sortedHistory[0]
  const targetPoint =
    sortedHistory.find((h) => h.year === targetYear) ?? sortedHistory[sortedHistory.length - 1]

  const enrichedSeries = useMemo(
    () =>
      sortedHistory.map((pt) => {
        const r = deriveRatios(pt)
        return {
          ...pt,
          yearLabel: String(pt.year),
          treePct: r.tree,
          waterPct: r.water,
          builtPct: r.built,
        }
      }),
    [sortedHistory],
  )

  if (!basePoint || !targetPoint) {
    return (
      <div className="empty-analysis-card">
        <div>
          <Activity size={20} />
          <div>
            <h3>No multi-year observations loaded yet</h3>
            <p>Click Refresh 2020–2025 GEE History to pull annual Sentinel-2, Landsat thermal, and Sentinel-5P measurements.</p>
          </div>
        </div>
        <button className="button primary" onClick={onRefreshHistory} disabled={loading}>
          {loading ? 'Querying GEE...' : 'Fetch GEE History'}
        </button>
      </div>
    )
  }

  const baseRatios = deriveRatios(basePoint)
  const targetRatios = deriveRatios(targetPoint)

  const healthDelta = targetPoint.health_score - basePoint.health_score
  const treeDeltaPct = targetRatios.tree - baseRatios.tree
  const waterDeltaPct = targetRatios.water - baseRatios.water
  const builtDeltaPct = targetRatios.built - baseRatios.built
  const lstDeltaC = targetPoint.lst_c - basePoint.lst_c
  const rainDeltaMm = (targetPoint.rainfall_mm ?? 0) - (basePoint.rainfall_mm ?? 0)
  const no2DeltaPct =
    basePoint.no2_umol_m2 > 0
      ? ((targetPoint.no2_umol_m2 - basePoint.no2_umol_m2) / basePoint.no2_umol_m2) * 100
      : 0

  const findings: { label: string; verdict: string; status: 'good' | 'warn' | 'bad' }[] = [
    {
      label: 'Tree & Greenery Trend',
      verdict:
        treeDeltaPct <= -3
          ? `Tree canopy decreased by ${Math.abs(treeDeltaPct).toFixed(1)}% (NDVI ${basePoint.ndvi.toFixed(2)} -> ${targetPoint.ndvi.toFixed(2)}), increasing urban heat exposure.`
          : treeDeltaPct >= 3
            ? `Vegetation expanded by +${treeDeltaPct.toFixed(1)}% (NDVI ${basePoint.ndvi.toFixed(2)} -> ${targetPoint.ndvi.toFixed(2)}), strengthening natural cooling.`
            : `Tree canopy remained broadly stable (${formatSigned(treeDeltaPct, 1, '%')} change between ${basePoint.year} and ${targetPoint.year}).`,
      status: treeDeltaPct <= -3 ? 'bad' : treeDeltaPct >= 3 ? 'good' : 'warn',
    },
    {
      label: 'Water Body Coverage',
      verdict:
        waterDeltaPct <= -2.5
          ? `Surface water contracted by ${Math.abs(waterDeltaPct).toFixed(1)}% (MNDWI ${basePoint.mndwi.toFixed(2)} -> ${targetPoint.mndwi.toFixed(2)}), indicating localized water stress.`
          : waterDeltaPct >= 2.5
            ? `Visible water coverage increased by +${waterDeltaPct.toFixed(1)}% (MNDWI ${basePoint.mndwi.toFixed(2)} -> ${targetPoint.mndwi.toFixed(2)}).`
            : `Surface water extent stayed steady (${formatSigned(waterDeltaPct, 1, '%')}) across the selected period.`,
      status: waterDeltaPct <= -2.5 ? 'bad' : waterDeltaPct >= 2.5 ? 'good' : 'warn',
    },
    {
      label: 'Urban Construction & Surface Heat',
      verdict:
        builtDeltaPct >= 3 || lstDeltaC >= 1.2
          ? `Built-up intensity shifted ${formatSigned(builtDeltaPct, 1, '%')} and Land Surface Temperature changed ${formatSigned(lstDeltaC, 1, ' °C')}, amplifying heat-island stress.`
          : `Urban imperviousness (${formatSigned(builtDeltaPct, 1, '%')}) and surface heat (${formatSigned(lstDeltaC, 1, ' °C')}) showed contained pressure.`,
      status: builtDeltaPct >= 4 || lstDeltaC >= 1.5 ? 'bad' : builtDeltaPct >= 1.5 ? 'warn' : 'good',
    },
    {
      label: 'Atmospheric NO2 & Air Quality',
      verdict:
        no2DeltaPct >= 10
          ? `Tropospheric NO2 rose ${formatSigned(no2DeltaPct, 1, '%')} (${basePoint.no2_umol_m2.toFixed(1)} -> ${targetPoint.no2_umol_m2.toFixed(1)} µmol/m²).`
          : no2DeltaPct <= -8
            ? `Tropospheric NO2 improved by ${Math.abs(no2DeltaPct).toFixed(1)}% (${basePoint.no2_umol_m2.toFixed(1)} -> ${targetPoint.no2_umol_m2.toFixed(1)} µmol/m²).`
            : `Atmospheric NO2 remained near ${targetPoint.no2_umol_m2.toFixed(1)} µmol/m² (${formatSigned(no2DeltaPct, 1, '%')}).`,
      status: no2DeltaPct >= 10 ? 'bad' : no2DeltaPct <= -8 ? 'good' : 'warn',
    },
  ]

  return (
    <div className="history-dashboard">
      <div className="history-compare-bar">
        <div className="history-compare-title">
          <span className="panel-kicker">MULTI-YEAR CHANGE COMPARISON</span>
          <h3>{analysis.name}: {basePoint.year} vs {targetPoint.year}</h3>
        </div>
        <div className="history-selectors">
          <label>
            BASELINE YEAR
            <select value={basePoint.year} onChange={(e) => setBaseYear(Number(e.target.value))}>
              {sortedHistory.map((h) => (
                <option key={`base-${h.year}`} value={h.year}>{h.year}</option>
              ))}
            </select>
          </label>
          <span className="versus">VS</span>
          <label>
            COMPARISON YEAR
            <select value={targetPoint.year} onChange={(e) => setTargetYear(Number(e.target.value))}>
              {sortedHistory.map((h) => (
                <option key={`target-${h.year}`} value={h.year}>{h.year}</option>
              ))}
            </select>
          </label>
          <button className="button secondary" onClick={onRefreshHistory} disabled={loading}>
            <RefreshCw size={13} className={loading ? 'spin' : ''} />
            {loading ? 'Fetching Internet + GEE...' : sortedHistory.length < 6 ? 'Fetch 2020–2025 History' : 'Refresh Internet + GEE'}
          </button>
        </div>
      </div>

      <div className="history-delta-grid">
        <div className="history-delta-card">
          <span><Activity size={13} />HEALTH INDEX</span>
          <b className={healthDelta >= 0 ? 'good-text' : 'caution-text'}>
            {formatSigned(healthDelta, 0, ' pts')}
          </b>
          <small>{basePoint.year}: {basePoint.health_score}/100 &rarr; {targetPoint.year}: {targetPoint.health_score}/100</small>
        </div>
        <div className="history-delta-card">
          <span><Leaf size={13} />TREE CANOPY</span>
          <b className={treeDeltaPct >= 0 ? 'good-text' : 'caution-text'}>
            {formatSigned(treeDeltaPct, 1, '%')}
          </b>
          <small>{baseRatios.tree}% &rarr; {targetRatios.tree}% · NDVI {formatSigned(targetPoint.ndvi - basePoint.ndvi, 2)}</small>
        </div>
        <div className="history-delta-card">
          <span><Droplets size={13} />SURFACE WATER</span>
          <b className={waterDeltaPct >= 0 ? 'good-text' : 'caution-text'}>
            {formatSigned(waterDeltaPct, 1, '%')}
          </b>
          <small>
            {baseRatios.water}% &rarr; {targetRatios.water}% · Rain {formatSigned(rainDeltaMm, 0, ' mm')}
          </small>
        </div>
        <div className="history-delta-card">
          <span><Building2 size={13} />URBAN / HEAT</span>
          <b className={builtDeltaPct <= 1 && lstDeltaC <= 0.5 ? 'good-text' : 'caution-text'}>
            {formatSigned(builtDeltaPct, 1, '%')}
          </b>
          <small>Built {baseRatios.built}% &rarr; {targetRatios.built}% · LST {formatSigned(lstDeltaC, 1, ' °C')}</small>
        </div>
        <div className="history-delta-card">
          <span><Wind size={13} />NO2 POLLUTION</span>
          <b className={no2DeltaPct <= 0 ? 'good-text' : 'caution-text'}>
            {formatSigned(no2DeltaPct, 1, '%')}
          </b>
          <small>{basePoint.no2_umol_m2.toFixed(1)} &rarr; {targetPoint.no2_umol_m2.toFixed(1)} µmol/m²</small>
        </div>
      </div>

      <section className="trend-card history-chart-card">
        <div className="trend-head">
          <div>
            <h2>Annual satellite &amp; internet climate series ({sortedHistory[0].year}–{sortedHistory[sortedHistory.length - 1].year})</h2>
            <p>
              Google Earth Engine (Sentinel-2, Dynamic World V1, Landsat, Sentinel-5P) + Open-Meteo ERA5 ·{' '}
              <em>2020–2024 air scores use Sentinel-5P columns; {analysis.observed_year} incorporates CAMS PM2.5/PM10.</em>
            </p>
          </div>
          <div className="filter-tabs">
            <button className={chartMode === 'scores' ? 'active' : ''} onClick={() => setChartMode('scores')}>Scores (0–100)</button>
            <button className={chartMode === 'landcover' ? 'active' : ''} onClick={() => setChartMode('landcover')}>Land Cover %</button>
            <button className={chartMode === 'indices' ? 'active' : ''} onClick={() => setChartMode('indices')}>Spectral Indices</button>
            <button className={chartMode === 'climate' ? 'active' : ''} onClick={() => setChartMode('climate')}>Heat &amp; NO2</button>
          </div>
        </div>
        <div className="history-chart">
          <ResponsiveContainer width="100%" height="100%">
            {chartMode === 'scores' ? (
              <LineChart data={enrichedSeries}>
                <CartesianGrid stroke="#203740" strokeDasharray="3 5" vertical={false} />
                <XAxis dataKey="yearLabel" axisLine={false} tickLine={false} tick={{ fill: '#88a0a1', fontSize: 11 }} />
                <YAxis domain={[0, 100]} axisLine={false} tickLine={false} tick={{ fill: '#88a0a1', fontSize: 11 }} />
                <Tooltip contentStyle={{ background: '#10232b', border: '1px solid #29434c', borderRadius: 6, color: '#f3f6f3', fontSize: 11 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line type="monotone" dataKey="health_score" name="Health Index" stroke="#8be6b5" strokeWidth={2.6} dot={{ r: 4 }} />
                <Line type="monotone" dataKey="vegetation_score" name="Vegetation" stroke="#4bc890" strokeWidth={2} dot={{ r: 3 }} />
                <Line type="monotone" dataKey="water_score" name="Water" stroke="#50bce3" strokeWidth={2} dot={{ r: 3 }} />
                <Line type="monotone" dataKey="pollution_score" name="Air Quality" stroke="#e8b65c" strokeWidth={2} dot={{ r: 3 }} />
              </LineChart>
            ) : chartMode === 'landcover' ? (
              <LineChart data={enrichedSeries}>
                <CartesianGrid stroke="#203740" strokeDasharray="3 5" vertical={false} />
                <XAxis dataKey="yearLabel" axisLine={false} tickLine={false} tick={{ fill: '#88a0a1', fontSize: 11 }} />
                <YAxis domain={[0, 100]} axisLine={false} tickLine={false} tick={{ fill: '#88a0a1', fontSize: 11 }} />
                <Tooltip contentStyle={{ background: '#10232b', border: '1px solid #29434c', borderRadius: 6, color: '#f3f6f3', fontSize: 11 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line type="monotone" dataKey="treePct" name="Tree Canopy %" stroke="#4bc890" strokeWidth={2.4} dot={{ r: 4 }} />
                <Line type="monotone" dataKey="waterPct" name="Water Coverage %" stroke="#50bce3" strokeWidth={2.4} dot={{ r: 4 }} />
                <Line type="monotone" dataKey="builtPct" name="Built-up Urban %" stroke="#ec6864" strokeWidth={2.4} dot={{ r: 4 }} />
              </LineChart>
            ) : chartMode === 'indices' ? (
              <LineChart data={enrichedSeries}>
                <CartesianGrid stroke="#203740" strokeDasharray="3 5" vertical={false} />
                <XAxis dataKey="yearLabel" axisLine={false} tickLine={false} tick={{ fill: '#88a0a1', fontSize: 11 }} />
                <YAxis domain={[-0.6, 0.8]} axisLine={false} tickLine={false} tick={{ fill: '#88a0a1', fontSize: 11 }} />
                <Tooltip contentStyle={{ background: '#10232b', border: '1px solid #29434c', borderRadius: 6, color: '#f3f6f3', fontSize: 11 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line type="monotone" dataKey="ndvi" name="NDVI (Greenness)" stroke="#4bc890" strokeWidth={2.3} dot={{ r: 4 }} />
                <Line type="monotone" dataKey="evi" name="EVI (Canopy Density)" stroke="#8be6b5" strokeWidth={2} dot={{ r: 3 }} />
                <Line type="monotone" dataKey="mndwi" name="MNDWI (Water)" stroke="#50bce3" strokeWidth={2.3} dot={{ r: 4 }} />
              </LineChart>
            ) : (
              <LineChart data={enrichedSeries}>
                <CartesianGrid stroke="#203740" strokeDasharray="3 5" vertical={false} />
                <XAxis dataKey="yearLabel" axisLine={false} tickLine={false} tick={{ fill: '#88a0a1', fontSize: 11 }} />
                <YAxis yAxisId="left" axisLine={false} tickLine={false} tick={{ fill: '#ec6864', fontSize: 11 }} />
                <YAxis yAxisId="right" orientation="right" axisLine={false} tickLine={false} tick={{ fill: '#e8b65c', fontSize: 11 }} />
                <Tooltip contentStyle={{ background: '#10232b', border: '1px solid #29434c', borderRadius: 6, color: '#f3f6f3', fontSize: 11 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line yAxisId="left" type="monotone" dataKey="lst_c" name="Land Surface Temp (°C)" stroke="#ec6864" strokeWidth={2.4} dot={{ r: 4 }} />
                <Line yAxisId="right" type="monotone" dataKey="no2_umol_m2" name="NO2 (µmol/m²)" stroke="#e8b65c" strokeWidth={2.4} dot={{ r: 4 }} />
              </LineChart>
            )}
          </ResponsiveContainer>
        </div>
      </section>

      <div className="history-verdict-grid">
        {findings.map((f) => (
          <div className={`history-verdict-card verdict-${f.status}`} key={f.label}>
            <div className="verdict-head">
              <Sparkles size={13} />
              <b>{f.label}</b>
            </div>
            <p>{f.verdict}</p>
          </div>
        ))}
      </div>

      <section className="trend-card history-table-wrap">
        <div className="trend-head">
          <div>
            <h2>Year-by-year satellite observation log</h2>
            <p>Exact GEE median composite metrics archived in PostgreSQL</p>
          </div>
          <Flame size={15} className="spark-icon" />
        </div>
        <div className="history-table-scroll">
          <table className="history-table">
            <thead>
              <tr>
                <th>Year</th>
                <th>Health</th>
                <th>Tree %</th>
                <th>Water %</th>
                <th>Built %</th>
                <th>NDVI</th>
                <th>MNDWI</th>
                <th>LST (°C)</th>
                <th>Air Temp</th>
                <th>Rain (mm)</th>
                <th>NO2</th>
              </tr>
            </thead>
            <tbody>
              {enrichedSeries.map((row) => (
                <tr
                  key={row.year}
                  className={
                    row.year === basePoint.year || row.year === targetPoint.year ? 'selected-year-row' : ''
                  }
                >
                  <td><b>{row.year}</b></td>
                  <td>
                    <span
                      className={`year-score-pill ${
                        row.health_score >= 68 ? 'pill-green' : row.health_score >= 45 ? 'pill-yellow' : 'pill-red'
                      }`}
                    >
                      {row.health_score}/100
                    </span>
                  </td>
                  <td>{row.treePct.toFixed(1)}%</td>
                  <td>{row.waterPct.toFixed(1)}%</td>
                  <td>{row.builtPct.toFixed(1)}%</td>
                  <td>{row.ndvi.toFixed(3)}</td>
                  <td>{row.mndwi.toFixed(3)}</td>
                  <td>{row.lst_c.toFixed(1)} °C</td>
                  <td>{(row.air_temp_c ?? 0) > 0 ? `${row.air_temp_c?.toFixed(1)} °C` : '—'}</td>
                  <td>{(row.rainfall_mm ?? 0) > 0 ? `${Math.round(row.rainfall_mm ?? 0)} mm` : '—'}</td>
                  <td>{row.no2_umol_m2.toFixed(1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  )
}
