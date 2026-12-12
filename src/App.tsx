import { useEffect, useMemo, useRef, useState } from 'react'
import { Area, AreaChart, CartesianGrid, ComposedChart, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import {
  Activity, AlertTriangle, ArrowRight, ArrowUpRight, Bell, Bookmark, Check,
  ChevronDown, ChevronRight, CircleHelp, Compass, Download, Droplets,
  Earth, ExternalLink, FileText, Gauge, Globe2, Layers2, Leaf, ListOrdered, LocateFixed, Map as MapIcon,
  MapPin, Maximize2, Menu, Minimize2, Plus, Radio, RefreshCw, Satellite, Search,
  ShieldCheck, SlidersHorizontal, Sparkles, Wind, X,
} from 'lucide-react'
import 'maplibre-gl/dist/maplibre-gl.css'
import {
  analyzeLocation,
  compareLocations,
  exportReportUrl,
  fetchHealth,
  fetchLiveFeed,
  fetchPredictions,
  fetchRankings,
  reverseLookup,
  scanLiveDetection,
  searchGlobal,
} from './api'
import { EnvironmentalMap } from './components/EnvironmentalMap'
import { HistoricalAnalysisPanel } from './components/HistoricalAnalysisPanel'
import { ManualLocationBar, buildGoogleMapsSearchUrl, parseManualCoordinates } from './components/ManualLocationBar'
import { PlanetGlobe } from './components/PlanetGlobe'
import type {
  AlertItem,
  AnalysisResponse,
  CompareResponse,
  ForecastScenario,
  GeoJSONFeatureCollection,
  HealthResponse,
  LiveDetectionResponse,
  Page,
  PredictionsResponse,
  RankingItem,
  SearchResult,
  StressLevel,
  ZoneProperties,
} from './types'

const navGroups: { title: string; items: { name: Page; icon: typeof Gauge }[] }[] = [
  {
    title: 'WORKSPACE',
    items: [
      { name: 'Explore', icon: Globe2 },
      { name: 'Overview', icon: Gauge },
      { name: 'Environmental map', icon: MapIcon },
      { name: 'Live detection', icon: Radio },
    ],
  },
  {
    title: 'INTELLIGENCE',
    items: [
      { name: 'Water intelligence', icon: Droplets },
      { name: 'Vegetation intelligence', icon: Leaf },
      { name: 'Air intelligence', icon: Wind },
      { name: 'Historical analysis', icon: Activity },
      { name: 'Future predictions', icon: Sparkles },
    ],
  },
  {
    title: 'ACTIONS',
    items: [
      { name: 'AI recommendations', icon: Radio },
      { name: 'Alerts', icon: Bell },
      { name: 'Priority rankings', icon: ListOrdered },
      { name: 'Compare locations', icon: SlidersHorizontal },
      { name: 'Reports', icon: FileText },
    ],
  },
]

const LAYER_OPTIONS = [
  'Environmental health',
  'Water coverage',
  'Vegetation coverage',
  'Air pollution indicators',
  'Land surface temperature',
]

function stressColor(level: StressLevel): string {
  return level === 'green' ? '#3ac789' : level === 'yellow' ? '#e9b958' : '#ec6864'
}

function buildStressVerdictSummary(
  placeName: string,
  scores: { health_score: number; stress_level: StressLevel; water_score: number; vegetation_score: number; pollution_score: number },
  metrics: { tree_ratio_pct: number; water_ratio_pct: number; built_ratio_pct: number; pm25: number; lst_c: number; no2_umol_m2: number },
): string {
  const stressors: string[] = []
  const positives: string[] = []

  if (metrics.water_ratio_pct >= 65) {
    positives.push(`high surface water coverage (${metrics.water_ratio_pct.toFixed(0)}%)`)
  } else {
    if (scores.vegetation_score < 50 || metrics.tree_ratio_pct < 15) {
      stressors.push(`low tree canopy (${metrics.tree_ratio_pct.toFixed(1)}%)`)
    } else if (scores.vegetation_score >= 68) {
      positives.push(`healthy tree canopy (${metrics.tree_ratio_pct.toFixed(1)}%)`)
    }
    if (metrics.water_ratio_pct >= 15) {
      positives.push(`significant surface water presence (${metrics.water_ratio_pct.toFixed(1)}%)`)
    } else if (metrics.water_ratio_pct < 5 && scores.water_score < 50) {
      stressors.push(`low surface water (${metrics.water_ratio_pct.toFixed(1)}%)`)
    } else if (scores.water_score >= 68) {
      positives.push(`adequate water availability (${metrics.water_ratio_pct.toFixed(1)}%)`)
    }
  }

  if (scores.pollution_score < 52 || metrics.pm25 >= 35) {
    stressors.push(
      metrics.pm25 > 0
        ? `high air pollution (PM2.5 ${metrics.pm25.toFixed(1)} µg/m³)`
        : `elevated NO2 (${metrics.no2_umol_m2.toFixed(1)} µmol/m²)`,
    )
  } else if (scores.pollution_score >= 68) {
    positives.push(
      metrics.pm25 > 0 ? `cleaner air (PM2.5 ${metrics.pm25.toFixed(1)} µg/m³)` : 'low atmospheric NO2',
    )
  }

  if (metrics.built_ratio_pct >= 55 && metrics.water_ratio_pct < 65) {
    stressors.push(`dense built-up area (${metrics.built_ratio_pct.toFixed(0)}%)`)
  }
  if (metrics.lst_c >= 34.5) {
    stressors.push(`high surface heat (${metrics.lst_c.toFixed(1)} °C)`)
  }

  const stressorText = stressors.slice(0, 3).join(', ') || 'balanced moderate urban pressure'
  const positiveText = positives.slice(0, 2).join(' and ') || 'moderate baseline buffering'

  if (scores.stress_level === 'green') {
    return `${placeName} is GREEN (${scores.health_score}/100) thanks to ${positiveText}${stressors.length ? `, offsetting ${stressors[0]}` : ''}.`
  }
  if (scores.stress_level === 'yellow') {
    return `${placeName} is YELLOW (${scores.health_score}/100) due to moderate stress from ${stressorText}${positives.length ? `, balanced partly by ${positiveText}` : ''}.`
  }
  return `${placeName} is RED (${scores.health_score}/100) because of high environmental stress from ${stressorText}.`
}

function haversineMeters(lat1: number, lon1: number, lat2: number, lon2: number): number {
  const toRad = (deg: number) => (deg * Math.PI) / 180
  const R = 6371000
  const dLat = toRad(lat2 - lat1)
  const dLon = toRad(lon2 - lon1)
  const a =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(dLon / 2) ** 2
  return 2 * R * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a))
}

function geolocationErrorText(err: GeolocationPositionError): string {
  if (err.code === err.PERMISSION_DENIED) {
    return 'Location permission denied. Allow location access in your browser address bar and try again.'
  }
  if (err.code === err.POSITION_UNAVAILABLE) {
    return 'Device location is currently unavailable.'
  }
  return 'Location request timed out. Try again or search a place manually.'
}

const SAVED_LOCATION_KEY = 'planetiq_saved_location'

interface PlaceSelection {
  name: string
  display_name: string
  lat: number
  lon: number
}

function loadSavedLocation(): PlaceSelection | null {
  try {
    const raw = window.localStorage.getItem(SAVED_LOCATION_KEY)
    if (!raw) return null
    const parsed = JSON.parse(raw) as Partial<PlaceSelection>
    if (
      typeof parsed.name === 'string' &&
      typeof parsed.lat === 'number' &&
      typeof parsed.lon === 'number'
    ) {
      return {
        name: parsed.name,
        display_name: parsed.display_name || parsed.name,
        lat: parsed.lat,
        lon: parsed.lon,
      }
    }
  } catch {
    // ignore storage errors
  }
  return null
}

function saveLocationLocally(place: PlaceSelection) {
  try {
    window.localStorage.setItem(SAVED_LOCATION_KEY, JSON.stringify(place))
  } catch {
    // ignore storage errors
  }
}

function App() {
  const initialPlace = useMemo(() => loadSavedLocation(), [])
  const [page, setPage] = useState<Page>('Explore')
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [analysis, setAnalysis] = useState<AnalysisResponse | null>(null)
  const [selectedZone, setSelectedZone] = useState<ZoneProperties | null>(null)
  const [predictions, setPredictions] = useState<PredictionsResponse | null>(null)
  const [rankings, setRankings] = useState<RankingItem[]>([])
  const [comparison, setComparison] = useState<CompareResponse | null>(null)

  const [hasSelectedLocation, setHasSelectedLocation] = useState<boolean>(Boolean(initialPlace))
  const [center, setCenter] = useState<[number, number]>(
    initialPlace ? [initialPlace.lon, initialPlace.lat] : [77.0, 20.0],
  )
  const [activePlace, setActivePlace] = useState<PlaceSelection>(
    initialPlace ?? {
      name: 'No location selected',
      display_name: 'Detect your live location or enter any city/area',
      lat: 20.0,
      lon: 77.0,
    },
  )

  const [layer, setLayer] = useState('Environmental health')
  const [opacity, setOpacity] = useState(72)
  const [showSatellite, setShowSatellite] = useState(true)
  const [layerOpen, setLayerOpen] = useState(false)

  const [search, setSearch] = useState('')
  const [searchOpen, setSearchOpen] = useState(false)
  const [searchResults, setSearchResults] = useState<SearchResult[]>([])
  const [searching, setSearching] = useState(false)

  const [horizon, setHorizon] = useState<2 | 5 | 10>(5)
  const [scenario, setScenario] = useState<ForecastScenario>('baseline_drift')
  const [treeEffort, setTreeEffort] = useState(1.0)
  const [waterEffort, setWaterEffort] = useState(1.0)
  const [airEffort, setAirEffort] = useState(1.0)
  const [simBusy, setSimBusy] = useState(false)
  const [policyFilter, setPolicyFilter] = useState<string>('all')
  const [policyBusy, setPolicyBusy] = useState(false)
  const [filter, setFilter] = useState('All')
  const [compareA, setCompareA] = useState('')
  const [compareB, setCompareB] = useState('')

  const [loading, setLoading] = useState(false)
  const [liveLoading, setLiveLoading] = useState(false)
  const [liveReport, setLiveReport] = useState<LiveDetectionResponse | null>(null)
  const [liveFeed, setLiveFeed] = useState<AlertItem[]>([])
  const [liveWindowDays, setLiveWindowDays] = useState<14 | 30 | 45>(30)
  const [autoLiveScan, setAutoLiveScan] = useState(false)
  const [userLocation, setUserLocation] = useState<{ lat: number; lon: number; accuracy: number; updatedAt: string } | null>(null)
  const [gpsTracking, setGpsTracking] = useState(false)
  const [gpsBusy, setGpsBusy] = useState(false)
  const [gpsAccuracyNote, setGpsAccuracyNote] = useState('')
  const [radiusKm, setRadiusKm] = useState<1 | 2 | 3>(1)
  const [liveConsent, setLiveConsent] = useState<'unset' | 'gps_granted' | 'manual_only'>('unset')
  const [livePermissionOpen, setLivePermissionOpen] = useState(false)
  const [pendingLiveAction, setPendingLiveAction] = useState<'gps_once' | 'gps_track' | 'auto_scan'>('gps_once')
  const [manualFocusSignal, setManualFocusSignal] = useState(0)
  const [errorBanner, setErrorBanner] = useState('')
  const [savedLocations, setSavedLocations] = useState<string[]>([])
  const [mobileNav, setMobileNav] = useState(false)
  const [mapFullscreen, setMapFullscreen] = useState(false)
  const [toast, setToast] = useState('')
  const overviewMapCardRef = useRef<HTMLDivElement>(null)
  const fullMapControlsRef = useRef<HTMLDivElement>(null)
  const liveMapCardRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const onFullscreenChange = () => {
      if (!document.fullscreenElement) {
        setMapFullscreen(false)
      }
    }
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && mapFullscreen && !document.fullscreenElement) {
        setMapFullscreen(false)
      }
    }
    document.addEventListener('fullscreenchange', onFullscreenChange)
    window.addEventListener('keydown', onKeyDown)
    return () => {
      document.removeEventListener('fullscreenchange', onFullscreenChange)
      window.removeEventListener('keydown', onKeyDown)
    }
  }, [mapFullscreen])

  const toggleMapFullscreen = async (targetEl?: HTMLElement | null) => {
    if (mapFullscreen) {
      if (document.fullscreenElement) {
        try {
          await document.exitFullscreen()
        } catch {
          // fallback handled by state
        }
      }
      setMapFullscreen(false)
      return
    }
    setMapFullscreen(true)
    if (targetEl?.requestFullscreen) {
      try {
        await targetEl.requestFullscreen()
      } catch {
        // fallback to CSS .is-fullscreen
      }
    }
  }

  const notify = (msg: string) => {
    setToast(msg)
    window.setTimeout(() => setToast(''), 3200)
  }

  const refreshHealthAndRankings = async () => {
    let h: HealthResponse | null = null
    for (let attempt = 0; attempt < 2; attempt += 1) {
      try {
        h = await fetchHealth()
        break
      } catch {
        if (attempt === 0) {
          await new Promise((resolve) => window.setTimeout(resolve, 1500))
        }
      }
    }
    if (!h) {
      const offlineHint =
        window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1'
          ? 'Start PostgreSQL + FastAPI backend (run start_planetiq.ps1) on port 8000'
          : 'Cloud backend API is waking up or temporarily unreachable. Click Recheck status.'
      setHealth({
        status: 'offline',
        database: { ready: false, detail: offlineHint },
        earth_engine: { ready: false, detail: offlineHint },
        ml_models: { ready: false, detail: 'Backend offline' },
      })
      return
    }
    setHealth(h)
    if (h.database.ready) {
      let ranks: RankingItem[] = []
      let feed: AlertItem[] = []
      for (let attempt = 0; attempt < 2; attempt += 1) {
        try {
          ;[ranks, feed] = await Promise.all([fetchRankings(), fetchLiveFeed()])
          break
        } catch {
          if (attempt === 0) {
            await new Promise((resolve) => window.setTimeout(resolve, 1200))
          }
        }
      }
      setRankings(ranks)
      setLiveFeed(feed)
      if (ranks.length >= 2 && !compareA && !compareB) {
        setCompareA(ranks[0].name)
        setCompareB(ranks[1].name)
      }
      const savedLocal = loadSavedLocation()
      const targetToRestore = savedLocal
        ? savedLocal
        : ranks.length > 0
          ? {
              name: ranks[0].name,
              display_name: ranks[0].display_name,
              lat: ranks[0].lat,
              lon: ranks[0].lon,
            }
          : null
      if (targetToRestore) {
        setHasSelectedLocation(true)
        setCenter([targetToRestore.lon, targetToRestore.lat])
        setActivePlace(targetToRestore)
        saveLocationLocally(targetToRestore)
        void runAnalysis(targetToRestore)
      }
    }
  }

  useEffect(() => {
    void refreshHealthAndRankings()
  }, [])

  useEffect(() => {
    if (search.trim().length < 2) {
      setSearchResults([])
      return
    }
    const timer = window.setTimeout(async () => {
      setSearching(true)
      try {
        const res = await searchGlobal(search.trim())
        setSearchResults(res)
      } catch {
        setSearchResults([])
      } finally {
        setSearching(false)
      }
    }, 320)
    return () => window.clearTimeout(timer)
  }, [search])

  const runAnalysis = async (
    target: { name: string; display_name?: string; lat: number; lon: number },
    forceRefresh = false,
    overrideRadius?: 1 | 2 | 3,
  ) => {
    const activeRadius = overrideRadius ?? radiusKm
    if (overrideRadius) setRadiusKm(overrideRadius)
    setLoading(true)
    setErrorBanner('')
    setHasSelectedLocation(true)
    setCenter([target.lon, target.lat])
    const selected: PlaceSelection = {
      name: target.name,
      display_name: target.display_name || target.name,
      lat: target.lat,
      lon: target.lon,
    }
    setActivePlace(selected)
    saveLocationLocally(selected)

    try {
      const res = await analyzeLocation({
        name: target.name,
        display_name: target.display_name,
        lat: target.lat,
        lon: target.lon,
        radius_km: activeRadius,
        year: 2026,
        force_refresh: forceRefresh,
      })
      setAnalysis(res)
      // Default Overview & Summary to full AOI Spatial Average so metrics & observed year History always match identically.
      // Clicking any polygon cell on the map sets selectedZone for per-sector inspection.
      setSelectedZone(null)
      const pred = await fetchPredictions(res.name)
      setPredictions(pred)
      const ranks = await fetchRankings()
      setRankings(ranks)
      if (!compareA) setCompareA(res.name)
      else if (!compareB && res.name !== compareA) setCompareB(res.name)
      notify(`Analyzed ${res.name} via Google Earth Engine`)
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Analysis failed'
      setErrorBanner(msg)
      notify(msg)
    } finally {
      setLoading(false)
    }
  }

  const runLiveScan = async (
    target: { name: string; lat: number; lon: number } = activePlace,
    windowDays: number = liveWindowDays,
  ) => {
    setLiveLoading(true)
    setErrorBanner('')
    try {
      const report = await scanLiveDetection({
        name: target.name,
        lat: target.lat,
        lon: target.lon,
        radius_km: radiusKm,
        window_days: windowDays,
      })
      setLiveReport(report)
      const feed = await fetchLiveFeed()
      setLiveFeed(feed)
      notify(`Live scan complete for ${report.location_name}: ${report.overall_label}`)
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Live detection scan failed'
      setErrorBanner(msg)
      notify(msg)
    } finally {
      setLiveLoading(false)
    }
  }

  useEffect(() => {
    if (!autoLiveScan) return
    const id = window.setInterval(() => {
      void runLiveScan(activePlace, liveWindowDays)
    }, 60000)
    return () => window.clearInterval(id)
  }, [autoLiveScan, activePlace.lat, activePlace.lon, liveWindowDays])

  const applyDetectedCoordinate = async (lat: number, lon: number, accuracy: number, triggerScan: boolean) => {
    const updatedAt = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })
    setUserLocation({ lat, lon, accuracy, updatedAt })
    setCenter([lon, lat])

    let resolvedName = `My Location (${lat.toFixed(3)}, ${lon.toFixed(3)})`
    let resolvedDisplay = `${lat.toFixed(4)}°, ${lon.toFixed(4)}°`
    try {
      const rev = await reverseLookup(lat, lon)
      resolvedName = rev.name
      resolvedDisplay = rev.display_name
    } catch {
      // fall back to coordinate label
    }

    const detectedPlace: PlaceSelection = {
      name: resolvedName,
      display_name: resolvedDisplay,
      lat,
      lon,
    }
    if (accuracy > 400) {
      const km = (accuracy / 1000).toFixed(1)
      const warnMsg = `Browser returned coarse Wi-Fi/IP estimate (±${Math.round(accuracy)} m / ~${km} km). Verify or type your exact locality above for street-level precision.`
      setGpsAccuracyNote(warnMsg)
      notify(warnMsg)
    } else {
      setGpsAccuracyNote('')
    }
    setHasSelectedLocation(true)
    setActivePlace(detectedPlace)
    saveLocationLocally(detectedPlace)
    if (!triggerScan) return
    if (page === 'Explore') setPage('Overview')
    if (page === 'Live detection') {
      await Promise.all([
        runAnalysis({ name: resolvedName, display_name: resolvedDisplay, lat, lon }),
        runLiveScan({ name: resolvedName, lat, lon }, liveWindowDays),
      ])
    } else {
      await runAnalysis({ name: resolvedName, display_name: resolvedDisplay, lat, lon })
    }
  }

  const detectUserLocation = () => {
    if (!('geolocation' in navigator)) {
      const msg = 'Browser Geolocation API is not supported in this browser.'
      setErrorBanner(msg)
      notify(msg)
      return
    }
    setGpsBusy(true)
    setErrorBanner('')
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        setGpsBusy(false)
        void applyDetectedCoordinate(pos.coords.latitude, pos.coords.longitude, pos.coords.accuracy, true)
      },
      (err) => {
        setGpsBusy(false)
        const msg = geolocationErrorText(err)
        setErrorBanner(msg)
        notify(msg)
      },
      { enableHighAccuracy: true, timeout: 12000, maximumAge: 15000 },
    )
  }

  useEffect(() => {
    if (!gpsTracking) return
    if (!('geolocation' in navigator)) {
      setGpsTracking(false)
      notify('Browser Geolocation API is not supported.')
      return
    }

    let lastScannedLat: number | null = userLocation?.lat ?? null
    let lastScannedLon: number | null = userLocation?.lon ?? null

    const watchId = navigator.geolocation.watchPosition(
      (pos) => {
        const { latitude, longitude, accuracy } = pos.coords
        const moved =
          lastScannedLat === null || lastScannedLon === null
            ? 9999
            : haversineMeters(lastScannedLat, lastScannedLon, latitude, longitude)
        const shouldRescan = moved >= 400
        if (shouldRescan) {
          lastScannedLat = latitude
          lastScannedLon = longitude
        }
        void applyDetectedCoordinate(latitude, longitude, accuracy, shouldRescan)
      },
      (err) => {
        setGpsTracking(false)
        const msg = geolocationErrorText(err)
        setErrorBanner(msg)
        notify(msg)
      },
      { enableHighAccuracy: true, timeout: 15000, maximumAge: 5000 },
    )

    return () => navigator.geolocation.clearWatch(watchId)
  }, [gpsTracking])

  const executeLiveAction = (action: 'gps_once' | 'gps_track' | 'auto_scan') => {
    if (action === 'gps_once') {
      detectUserLocation()
    } else if (action === 'gps_track') {
      setGpsTracking(true)
      notify('Live user GPS tracking enabled')
    } else if (action === 'auto_scan') {
      setAutoLiveScan(true)
      void runLiveScan(activePlace, liveWindowDays)
      notify('Auto live scan enabled (every 60s)')
    }
  }

  const requestLiveDetection = (action: 'gps_once' | 'gps_track' | 'auto_scan') => {
    if (action === 'gps_track' && gpsTracking) {
      setGpsTracking(false)
      notify('Live user GPS tracking paused')
      return
    }
    if (action === 'auto_scan' && autoLiveScan) {
      setAutoLiveScan(false)
      notify('Auto live scan paused')
      return
    }
    if (action === 'auto_scan' && liveConsent !== 'unset') {
      setAutoLiveScan(true)
      void runLiveScan(activePlace, liveWindowDays)
      notify('Auto live scan enabled (every 60s)')
      return
    }
    if (liveConsent === 'gps_granted') {
      executeLiveAction(action)
      return
    }
    setPendingLiveAction(action)
    setLivePermissionOpen(true)
  }

  const handleGrantGpsPermission = () => {
    setLiveConsent('gps_granted')
    setLivePermissionOpen(false)
    executeLiveAction(pendingLiveAction)
  }

  const handleUseEnteredLocationForLive = () => {
    setLiveConsent('manual_only')
    setLivePermissionOpen(false)
    if (pendingLiveAction === 'auto_scan') {
      setAutoLiveScan(true)
      notify(`Auto live scan started for ${activePlace.name} (manual location)`)
    }
    if (page !== 'Environmental map' && page !== 'Live detection') {
      setPage('Live detection')
    }
    void Promise.all([
      runAnalysis(activePlace),
      runLiveScan(activePlace, liveWindowDays),
    ])
  }

  const handleDenyLivePermission = () => {
    setLivePermissionOpen(false)
    setManualFocusSignal((s) => s + 1)
    notify('GPS not enabled — enter any location manually above.')
  }

  const handleSelectSearchResult = (item: SearchResult) => {
    setSearch('')
    setSearchOpen(false)
    if (page === 'Explore') setPage('Overview')
    void runAnalysis(item)
  }

  const handleShowManualLocation = (item: SearchResult) => {
    setSearch('')
    setSearchOpen(false)
    setGpsAccuracyNote('')
    if (page === 'Explore') {
      setPage('Overview')
      void runAnalysis(item)
    } else if (page === 'Live detection') {
      void Promise.all([
        runAnalysis(item),
        runLiveScan({ name: item.name, lat: item.lat, lon: item.lon }, liveWindowDays),
      ])
    } else {
      void runAnalysis(item)
    }
  }

  const handlePickCoordinate = async (lat: number, lon: number) => {
    setGpsAccuracyNote('')
    try {
      const place = await reverseLookup(lat, lon)
      void runAnalysis(place)
    } catch {
      void runAnalysis({ name: `Area ${lat.toFixed(3)}, ${lon.toFixed(3)}`, lat, lon })
    }
  }

  const handleCompare = async () => {
    if (!compareA || !compareB) return
    try {
      const res = await compareLocations(compareA, compareB)
      setComparison(res)
      notify(`Compared ${compareA} vs ${compareB}`)
    } catch (err) {
      notify(err instanceof Error ? err.message : 'Comparison failed')
    }
  }

  const openPage = (p: Page) => {
    setMapFullscreen(false)
    if (document.fullscreenElement) {
      void document.exitFullscreen().catch(() => {})
    }
    setPage(p)
    setMobileNav(false)
  }

  useEffect(() => {
    if (page !== 'Historical analysis' || loading || !hasSelectedLocation) return
    const mismatch =
      !analysis ||
      Math.abs(analysis.lat - activePlace.lat) > 0.005 ||
      Math.abs(analysis.lon - activePlace.lon) > 0.005
    const incompleteHistory =
      !analysis ||
      analysis.history.length < 6 ||
      !analysis.history.some((pt) => (pt.rainfall_mm ?? 0) > 0)
    if (mismatch || incompleteHistory) {
      void runAnalysis(activePlace)
    }
  }, [page, activePlace.lat, activePlace.lon, hasSelectedLocation])

  const activeScores = selectedZone
    ? {
        health_score: selectedZone.health_score,
        stress_level: selectedZone.stress_level,
        stress_label: selectedZone.stress_label,
        water_score: selectedZone.water_score,
        vegetation_score: selectedZone.vegetation_score,
        pollution_score: selectedZone.pollution_score,
      }
    : analysis?.scores

  const activeMetrics = selectedZone?.metrics ?? analysis?.metrics
  const activeReasons = selectedZone?.reasons ?? analysis?.reasons ?? []
  const isSaved = savedLocations.includes(activePlace.name)

  const zoneCounts = useMemo(() => {
    const counts = { green: 0, yellow: 0, red: 0 }
    for (const f of analysis?.zones?.features ?? []) {
      counts[f.properties.stress_level] += 1
    }
    return counts
  }, [analysis])

  const toggleSave = () => {
    setSavedLocations((prev) =>
      prev.includes(activePlace.name) ? prev.filter((x) => x !== activePlace.name) : [...prev, activePlace.name],
    )
    notify(isSaved ? `Removed ${activePlace.name} from watchlist` : `Saved ${activePlace.name} to watchlist`)
  }

  const chartData = useMemo(
    () =>
      (analysis?.history ?? []).map((h) => ({
        d: String(h.year),
        w: h.water_score,
        v: h.vegetation_score,
        a: h.pollution_score,
        lst: h.lst_c,
      })),
    [analysis],
  )

  const activeForecast = useMemo(
    () =>
      predictions?.forecasts.find((f) => f.horizon_years === horizon && f.scenario === scenario) ??
      predictions?.forecasts.find((f) => f.horizon_years === horizon && f.scenario === 'baseline_drift') ??
      null,
    [predictions, horizon, scenario],
  )

  const subtitle: Partial<Record<Page, string>> = {
    Overview: 'Understand the environmental condition of any location using Sentinel-2, Landsat, and Sentinel-5P.',
    'Environmental map': 'Search any location worldwide or click directly on the map to inspect Red/Yellow/Green stress zones.',
    'Live detection': 'Near-real-time anomaly monitoring comparing latest Sentinel-2, Sentinel-5P NRTI, and Landsat 9 passes against seasonal baseline.',
    'Water intelligence': 'Sentinel-2 NDWI & MNDWI surface water detection and moisture stress tracking.',
    'Vegetation intelligence': 'Sentinel-2 NDVI/EVI canopy health paired with Landsat Land Surface Temperature.',
    'Air intelligence': 'Sentinel-5P TROPOMI atmospheric NO2, SO2, CO, and aerosol indicators.',
    'Historical analysis': 'Compare multi-year satellite observations for tree loss, water change, and urban growth.',
    'Future predictions': '20-year MODIS/ERA5 damped trend + IPCC CMIP6 (SSP2-4.5 / SSP5-8.5) forcing, conformal 80%/90% intervals, and rolling hindcast validation.',
    'AI recommendations': 'Targeted native planting, water conservation, and pollution-control actions.',
    Alerts: 'Detected vegetation decline, water shrinkage, and elevated atmospheric indicators.',
    'Priority rankings': 'Global and regional areas stored in PostgreSQL + PostGIS ranked by environmental stress.',
    'Compare locations': 'Compare two neighbourhoods or cities worldwide side by side.',
    Reports: 'Download a structured environmental snapshot or print-ready brief.',
  }

  const liveHotspotZones = useMemo<GeoJSONFeatureCollection | null>(() => {
    if (!liveReport) return null
    return {
      type: 'FeatureCollection',
      features: liveReport.hotspots.features.map((f) => ({
        type: 'Feature',
        geometry: f.geometry,
        properties: {
          zone_name: f.properties.zone_name,
          area_sq_km: f.properties.area_sq_km,
          health_score: f.properties.anomaly_level === 'green' ? 82 : f.properties.anomaly_level === 'yellow' ? 60 : 32,
          stress_level: f.properties.anomaly_level,
          stress_label: f.properties.anomaly_label,
          water_score: Math.max(10, Math.min(98, Math.round(65 + f.properties.mndwi_delta_pct))),
          vegetation_score: Math.max(10, Math.min(98, Math.round(65 + f.properties.ndvi_delta_pct))),
          pollution_score: Math.max(10, Math.min(98, Math.round(70 - f.properties.no2_delta_pct))),
          metrics: {
            ndvi: liveReport.deltas.ndvi_recent,
            evi: liveReport.deltas.ndvi_recent * 0.85,
            ndwi: liveReport.deltas.mndwi_recent,
            mndwi: liveReport.deltas.mndwi_recent,
            lst_c: liveReport.deltas.lst_recent_c,
            no2_umol_m2: liveReport.deltas.no2_recent,
            so2_umol_m2: 60,
            co_mmol_m2: 28,
            aerosol_index: liveReport.deltas.aerosol_recent,
            urban_fraction: 0.4,
            tree_ratio_pct: 0,
            water_ratio_pct: 0,
            built_ratio_pct: 0,
            air_pollution_ratio_pct: 0,
            pm25: 0,
            pm10: 0,
            aqi: 0,
          },
          reasons: f.properties.signals,
        },
      })),
    }
  }, [liveReport])

  const pageDetail =
    page !== 'Overview' &&
    page !== 'Environmental map' &&
    page !== 'Explore' &&
    page !== 'Live detection'
  const title = page === 'Overview' ? 'Environmental overview' : page === 'Explore' ? 'Explore PlanetIQ' : page

  const metricCards = activeScores && activeMetrics
    ? [
        {
          name: 'WATER & HYDROLOGY',
          value: activeScores.water_score,
          sub: `${activeMetrics.water_ratio_pct.toFixed(1)}% cover · MNDWI ${activeMetrics.mndwi.toFixed(2)}`,
          color: 'blue',
          icon: Droplets,
        },
        {
          name: 'TREE & CANOPY RATIO',
          value: activeScores.vegetation_score,
          sub: `${activeMetrics.tree_ratio_pct.toFixed(1)}% cover · NDVI ${activeMetrics.ndvi.toFixed(2)}`,
          color: 'green',
          icon: Leaf,
        },
        {
          name: 'AIR & POLLUTION',
          value: activeScores.pollution_score,
          sub: `PM2.5 ${activeMetrics.pm25.toFixed(1)} µg/m³ · EPA AQI ${Math.round(activeMetrics.us_epa_aqi ?? activeMetrics.aqi)}${activeMetrics.india_cpcb_naqi ? ` · CPCB ${Math.round(activeMetrics.india_cpcb_naqi)}` : ''}`,
          color: 'amber',
          icon: Wind,
        },
      ]
    : []

  const isBackendOffline = health?.status === 'offline'
  const needsSetup = Boolean(
    health && health.status !== 'offline' && (!health.database.ready || !health.earth_engine.ready),
  )

  return (
    <div className="app-shell">
      <aside className={`sidebar ${mobileNav ? 'mobile-open' : ''}`}>
        <div className="brand">
          <div className="brand-mark"><Earth size={20} /></div>
          <span>planet<span className="brand-iq">IQ</span></span>
          <button className="mobile-close" onClick={() => setMobileNav(false)}><X size={16} /></button>
        </div>
        <div className="workspace-switch">
          <div className="workspace-avatar">P</div>
          <div><b>PlanetIQ Global</b><small>GEE + PostGIS + ML</small></div>
          <ChevronDown size={14} />
        </div>
        <nav>
          {navGroups.map((g) => (
            <div className="nav-group" key={g.title}>
              <div className="nav-label">{g.title}</div>
              {g.items.map(({ name, icon: Icon }) => (
                <button key={name} onClick={() => openPage(name)} className={`nav-item ${page === name ? 'active' : ''}`}>
                  <Icon size={16} strokeWidth={1.8} />
                  <span>{name}</span>
                  {name === 'Alerts' && (analysis?.alerts.length ?? 0) > 0 && (
                    <i className="nav-count">{analysis?.alerts.length}</i>
                  )}
                </button>
              ))}
            </div>
          ))}
        </nav>
        <div className="sidebar-spacer" />
        <div className="sidebar-bottom">
          <div className="data-note">
            <span className={`pulse ${health?.status === 'ready' ? '' : 'warn-pulse'}`} />
            {health?.status === 'ready' ? 'GEE + POSTGIS LIVE' : 'SETUP REQUIRED'}
            <div>{health?.status === 'ready' ? 'Sentinel · Landsat · S5P' : 'Check backend status'}</div>
          </div>
        </div>
      </aside>

      {mobileNav && <div className="nav-backdrop" onClick={() => setMobileNav(false)} />}

      <main className="main-area">
        <header className="topbar">
          <button className="hamburger" onClick={() => setMobileNav(true)}><Menu size={19} /></button>
          <div className="breadcrumbs"><span>PlanetIQ</span><ChevronRight size={13} /><b>{page}</b></div>
          <div className="top-actions">
            <div className="global-search">
              <Search size={15} />
              <input
                value={search}
                onFocus={() => setSearchOpen(true)}
                onChange={(e) => { setSearch(e.target.value); setSearchOpen(true) }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    const coords = parseManualCoordinates(search)
                    if (coords) {
                      setSearch('')
                      setSearchOpen(false)
                      if (page === 'Explore') setPage('Overview')
                      void handlePickCoordinate(coords.lat, coords.lon)
                    } else if (searchResults[0]) {
                      handleSelectSearchResult(searchResults[0])
                    }
                  }
                  if (e.key === 'Escape') setSearchOpen(false)
                }}
                placeholder="Search any city, street, area, or lat, lon..."
              />
              {searchOpen && (
                <div className="search-popover">
                  {searching && <div className="no-results">Searching OpenStreetMap...</div>}
                  {!searching && parseManualCoordinates(search) && (
                    <button
                      onClick={() => {
                        const c = parseManualCoordinates(search)
                        if (!c) return
                        setSearch('')
                        setSearchOpen(false)
                        if (page === 'Explore') setPage('Overview')
                        void handlePickCoordinate(c.lat, c.lon)
                      }}
                    >
                      <MapPin size={14} />
                      <span>Go to coordinates {search.trim()}</span>
                      <small>LAT, LON</small>
                    </button>
                  )}
                  {!searching && !parseManualCoordinates(search) && search.trim().length < 2 && (
                    <div className="no-results">Type 2+ characters (city, street, area, or lat, lon)</div>
                  )}
                  {!searching && !parseManualCoordinates(search) && search.trim().length >= 2 && searchResults.length === 0 && (
                    <div className="no-results">No OpenStreetMap locations found</div>
                  )}
                  {searchResults.map((item, idx) => (
                    <button key={`${item.lat}-${item.lon}-${idx}`} onClick={() => handleSelectSearchResult(item)}>
                      <MapIcon size={14} />
                      <span>{item.name}</span>
                      <small>{item.country || item.category}</small>
                    </button>
                  ))}
                  {(search.trim().length >= 2 || activePlace) && (
                    <a
                      className="popover-gmaps-link"
                      href={buildGoogleMapsSearchUrl(search.trim().length >= 2 ? search.trim() : { lat: activePlace.lat, lon: activePlace.lon })}
                      target="_blank"
                      rel="noopener noreferrer"
                    >
                      <ExternalLink size={13} />
                      <span>Search &ldquo;{search.trim() || activePlace.name}&rdquo; in Google Maps</span>
                    </a>
                  )}
                </div>
              )}
            </div>
            <button
              className={`icon-btn date-button ${gpsTracking ? 'saved' : ''}`}
              onClick={() => requestLiveDetection('gps_once')}
              disabled={gpsBusy}
              title="Ask permission and detect your current GPS location"
            >
              <LocateFixed size={13} className={gpsBusy ? 'spin' : ''} />
              {gpsBusy ? 'Locating...' : 'My location'}
            </button>
            <button
              className="icon-btn date-button"
              onClick={() => (hasSelectedLocation ? void runAnalysis(activePlace, true) : requestLiveDetection('gps_once'))}
              disabled={loading}
              title={hasSelectedLocation ? 'Run fresh Google Earth Engine analysis' : 'Detect your location first'}
            >
              <RefreshCw size={13} className={loading ? 'spin' : ''} />
              {loading ? 'Analyzing...' : hasSelectedLocation ? 'Analyze location' : 'Analyze'}
            </button>
            <button className="icon-btn notification" aria-label="Alerts" onClick={() => openPage('Alerts')}>
              <Bell size={17} />{(analysis?.alerts.length ?? 0) > 0 && <i />}
            </button>
          </div>
        </header>

        <section className="content">
          {isBackendOffline && page !== 'Explore' && (
            <div className="setup-banner">
              <AlertTriangle size={16} />
              <div>
                <b>Backend API unreachable:</b> {health?.database.detail}
              </div>
              <button className="button secondary" onClick={() => void refreshHealthAndRankings()}>Retry connection</button>
            </div>
          )}

          {needsSetup && page !== 'Explore' && (
            <div className="setup-banner">
              <AlertTriangle size={16} />
              <div>
                <b>Local setup needed for live satellite & spatial persistence:</b>{' '}
                {!health?.database.ready && 'PostgreSQL + PostGIS not connected. '}
                {!health?.earth_engine.ready && 'Google Earth Engine not authenticated.'}
              </div>
              <button className="button secondary" onClick={() => void refreshHealthAndRankings()}>Retry connection</button>
            </div>
          )}

          {errorBanner && (
            <div className="setup-banner error-banner">
              <AlertTriangle size={16} />
              <div>{errorBanner}</div>
              <button className="button secondary" onClick={() => setErrorBanner('')}>Dismiss</button>
            </div>
          )}

          <div className="page-heading">
            <div>
              <h1>{title}</h1>
              <p>{subtitle[page]}</p>
            </div>
            <div className="heading-actions">
              <button className={`button secondary save-btn ${isSaved ? 'saved' : ''}`} onClick={toggleSave}>
                <Bookmark size={15} fill={isSaved ? 'currentColor' : 'none'} />
                {isSaved ? 'Saved' : 'Save location'}
              </button>
              <button
                className="button primary"
                onClick={() => (analysis ? window.open(exportReportUrl(analysis.name, 'pdf'), '_blank') : openPage('Environmental map'))}
              >
                <span>{analysis ? 'Download PDF report' : 'Explore map'}</span>
                <ArrowRight size={15} />
              </button>
            </div>
          </div>

          {page === 'Explore' && (
            <div className="landing-page">
              <section className="landing-hero">
                <div className="landing-copy">
                  <div className="landing-kicker"><span className="pulse" />AI-POWERED GLOBAL ENVIRONMENTAL INTELLIGENCE</div>
                  <h2>Understand Our Planet.<br /><em>Predict Its Future.</em></h2>
                  <p>
                    Search any city, street, or neighbourhood on Earth or click the interactive map.
                    PlanetIQ combines Sentinel-2 Cloud Score+, Landsat C2, Sentinel-5P, JRC GSW1_4, ERA5-Land, and OpenAQ
                    with biome-normalized models to reveal hydrology stress, canopy health, and air burden.
                  </p>
                  <ManualLocationBar
                    activePlace={activePlace}
                    busy={loading || gpsBusy}
                    focusSignal={manualFocusSignal}
                    onShowLocation={handleShowManualLocation}
                    onRequestLivePermission={() => requestLiveDetection('gps_once')}
                  />
                  <div className="landing-actions">
                    <button className="button primary" onClick={() => openPage('Overview')}>Open dashboard<ArrowRight size={15} /></button>
                    <button className="button secondary" onClick={() => openPage('Environmental map')}><Compass size={14} />Open global map</button>
                    <button className="button secondary" onClick={() => requestLiveDetection('gps_once')} disabled={gpsBusy}><LocateFixed size={14} />{gpsBusy ? 'Locating...' : 'Detect my location'}</button>
                  </div>
                  <div className="landing-trust">
                    <span><i />WATER (NDWI / MNDWI)</span>
                    <span><i />TREES (NDVI / EVI)</span>
                    <span><i />POLLUTION (SENTINEL-5P)</span>
                  </div>
                </div>
                <div className="earth-stage">
                  <PlanetGlobe lat={activePlace.lat} lon={activePlace.lon} showPin={hasSelectedLocation} />
                  <div className="earth-label label-top">
                    <span className="pulse" />
                    {hasSelectedLocation ? 'SAVED LOCATION' : 'GLOBAL STANDBY'}
                    <b>
                      {hasSelectedLocation
                        ? `${activePlace.name} (${activePlace.lat.toFixed(2)}°, ${activePlace.lon.toFixed(2)}°)`
                        : 'Detect GPS or enter location'}
                    </b>
                  </div>
                  <div className="earth-label label-bottom">NASA BLUE MARBLE · DRAG TO SPIN <span>GEE + POSTGIS</span></div>
                </div>
              </section>

              <div className="landing-stats">
                <div><span>SATELLITE IMAGERY</span><b>Sentinel-2<small> + Landsat</small></b><i>NDVI, EVI, NDWI, MNDWI & LST</i></div>
                <div><span>ATMOSPHERIC DATA</span><b>Sentinel-5P<small> TROPOMI</small></b><i>NO2, SO2, CO & Aerosols</i></div>
                <div><span>TRENDS &amp; PROJECTIONS</span><b>Theil-Sen 90% CI</b><i>Literature-bounded 2/5/10y sensitivity</i></div>
                <div><span>SPATIAL STORAGE</span><b>PostGIS<small> + FastAPI</small></b><i>Global Red / Yellow / Green zones</i></div>
              </div>

              <div className="signal-cards">
                <button onClick={() => openPage('Water intelligence')} className="signal-feature water-feature">
                  <span><Droplets size={17} />01 · WATER ANALYSIS</span>
                  <h3>Track surface water & stress.</h3>
                  <p>Identify rivers, lakes, and reservoirs using Sentinel-2 NDWI and MNDWI water indices.</p>
                  <i><ArrowRight size={15} /></i>
                </button>
                <button onClick={() => openPage('Vegetation intelligence')} className="signal-feature vegetation-feature">
                  <span><Leaf size={17} />02 · TREE & VEGETATION</span>
                  <h3>Measure living canopy & heat.</h3>
                  <p>Track NDVI/EVI greenery loss alongside Landsat land surface temperatures.</p>
                  <i><ArrowRight size={15} /></i>
                </button>
                <button onClick={() => openPage('Air intelligence')} className="signal-feature air-feature">
                  <span><Wind size={17} />03 · POLLUTION ANALYSIS</span>
                  <h3>Observe atmospheric indicators.</h3>
                  <p>Monitor nitrogen dioxide, sulphur dioxide, carbon monoxide, and aerosols.</p>
                  <i><ArrowRight size={15} /></i>
                </button>
              </div>
            </div>
          )}

          {page === 'Overview' && (
            <>
              <ManualLocationBar
                activePlace={activePlace}
                busy={loading || gpsBusy}
                focusSignal={manualFocusSignal}
                compact
                onShowLocation={handleShowManualLocation}
                onRequestLivePermission={() => requestLiveDetection('gps_once')}
              />
              <div className="location-bar">
                <div className="loc-icon"><MapIcon size={16} /></div>
                <div>
                  <small>SELECTED AREA (±{analysis?.radius_km ?? radiusKm} KM AOI)</small>
                  <strong>{activePlace.display_name}</strong>
                </div>
                {selectedZone ? (
                  <button
                    className="location-tag"
                    title="Click to reset back to full AOI Spatial Average"
                    onClick={() => setSelectedZone(null)}
                    style={{ cursor: 'pointer' }}
                  >
                    <span className="tiny-dot" />{selectedZone.zone_name} · Reset AOI ×
                  </button>
                ) : (
                  <span className="location-tag"><span className="tiny-dot" />AOI SPATIAL AVERAGE</span>
                )}
                <div className="filter-tabs horizon-tabs" aria-label="Analysis radius">
                  {([1, 2, 3] as const).map((r) => (
                    <button
                      key={r}
                      className={radiusKm === r ? 'active' : ''}
                      disabled={loading}
                      onClick={() => void runAnalysis(activePlace, false, r)}
                      title={`Analyze ±${r} km neighborhood grid`}
                    >
                      {r} km
                    </button>
                  ))}
                </div>
                <a
                  className="button secondary compact-btn"
                  href={buildGoogleMapsSearchUrl({ lat: activePlace.lat, lon: activePlace.lon })}
                  target="_blank"
                  rel="noopener noreferrer"
                >
                  <ExternalLink size={13} />
                  Google Maps
                </a>
                <button onClick={() => void runAnalysis(activePlace, true)} disabled={loading}>
                  <RefreshCw size={13} className={loading ? 'spin' : ''} />
                  {loading ? 'Running GEE...' : 'Analyze via GEE'}
                </button>
                <div className="observation">YEAR <b>{analysis?.observed_year ?? 2026}</b></div>
              </div>
              {gpsAccuracyNote && (
                <div className="error-banner" style={{ marginBottom: 12, background: 'rgba(233,185,88,0.12)', borderColor: 'rgba(233,185,88,0.35)', color: '#f3d48b' }}>
                  <span>{gpsAccuracyNote}</span>
                  <button onClick={() => setGpsAccuracyNote('')}><X size={14} /></button>
                </div>
              )}

              {activeScores ? (
                <div className="score-row">
                  <div className="score-panel">
                    <div className="score-panel-top">
                      <div className="score-copy">
                        <div className="panel-kicker">
                          <span className="status-dot" style={{ background: stressColor(activeScores.stress_level) }} />
                          ENVIRONMENTAL HEALTH INDEX
                        </div>
                        <div className="score-number">{activeScores.health_score}<span>/100</span></div>
                        <div className="score-status">{activeScores.stress_label}</div>
                      </div>
                      <div className="score-ring-wrap">
                        <svg className="score-ring" viewBox="0 0 132 132" aria-label={`Score ${activeScores.health_score} out of 100`}>
                          <circle cx="66" cy="66" r="54" fill="none" stroke="#1c333c" strokeWidth="8" />
                          <circle
                            cx="66" cy="66" r="54" fill="none"
                            stroke={stressColor(activeScores.stress_level)}
                            strokeWidth="8" strokeLinecap="round"
                            strokeDasharray={`${activeScores.health_score * 3.39} 339`}
                            transform="rotate(-90 66 66)"
                          />
                          <circle cx="66" cy="66" r="42" fill="#10232b" />
                          <text x="66" y="63" textAnchor="middle" fill="#f3f6f3" fontSize="24" fontFamily="DM Mono">{activeScores.health_score}</text>
                          <text x="66" y="81" textAnchor="middle" fill="#839a9c" fontSize="11" fontFamily="DM Sans">INDEX</text>
                        </svg>
                        <span className="ring-label">BIOME-NORMALIZED<br />HEALTH INDEX</span>
                      </div>
                    </div>
                    {activeMetrics && (
                      <p className={`stress-verdict-box verdict-${activeScores.stress_level}`}>
                        <b>WHY {activeScores.stress_level.toUpperCase()}:</b>{' '}
                        {buildStressVerdictSummary(selectedZone?.zone_name ?? activePlace.name, activeScores, activeMetrics)}
                      </p>
                    )}
                    <div className="score-foot">
                      <span>
                        Formula: (Water {activeScores.water_score} + Vegetation {activeScores.vegetation_score} + Pollution {activeScores.pollution_score}) / 3 = {activeScores.health_score}/100 · {analysis?.data_source} · Research decision-support prototype.
                      </span>
                    </div>
                  </div>
                  <div className="metric-grid">
                    {metricCards.map((m) => (
                      <div className={`metric-card ${m.color}`} key={m.name}>
                        <div className="metric-top"><span className="metric-name">{m.name}</span><m.icon size={15} /></div>
                        <div className="metric-value">{m.value}<small>/100</small></div>
                        <div className="metric-bottom">
                          <span className="metric-desc">{m.sub}</span>
                          <span className="metric-change"><ArrowUpRight size={12} />GEE</span>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              ) : (
                <div className="empty-analysis-card">
                  <div>
                    <Satellite size={22} />
                    <div>
                      <h3>Search a location or click the map to run satellite analysis</h3>
                      <p>
                        PlanetIQ queries Google Earth Engine (Sentinel-2, Landsat, Sentinel-5P), processes spectral indices with
                        GeoPandas/Rasterio, classifies Red/Yellow/Green zones with Random Forest, and persists polygons in PostgreSQL + PostGIS.
                      </p>
                    </div>
                  </div>
                  <button className="button primary" onClick={() => void runAnalysis(activePlace)} disabled={loading}>
                    {loading ? 'Analyzing...' : `Analyze ${activePlace.name}`}
                  </button>
                </div>
              )}

              <div className="section-row">
                <div>
                  <h2>Environmental stress map</h2>
                  <p>Click any coloured zone to inspect its reasons, or click anywhere on Earth to analyze a new place</p>
                </div>
                <div className="section-row-actions">
                  <button className="text-button" onClick={() => void toggleMapFullscreen(overviewMapCardRef.current)}>
                    <Maximize2 size={14} />Full screen
                  </button>
                  <button className="text-button" onClick={() => openPage('Environmental map')}>Open full map<ArrowRight size={14} /></button>
                </div>
              </div>

              <div className="map-layout">
                <div className={`map-card ${mapFullscreen ? 'is-fullscreen' : ''}`} ref={overviewMapCardRef}>
                  <EnvironmentalMap
                    center={center}
                    layer={layer}
                    opacity={opacity}
                    zones={analysis?.zones ?? null}
                    selectedZoneName={selectedZone?.zone_name ?? null}
                    userLocation={userLocation}
                    showSatellite={showSatellite}
                    satelliteTileUrl={analysis?.satellite_tile_url}
                    onSelectZone={setSelectedZone}
                    onPickCoordinate={handlePickCoordinate}
                  />
                  <div className="map-toolbar">
                    <div className="map-context"><span className="map-live" />SATELLITE + TREE/WATER/AIR ZONES</div>
                    <div className="map-tools">
                      <button
                        className={`map-tool ${showSatellite ? 'selected' : ''}`}
                        onClick={() => setShowSatellite((v) => !v)}
                        title="Toggle Sentinel-2 satellite imagery"
                      >
                        <Satellite size={13} />{showSatellite ? 'Satellite ON' : 'Satellite OFF'}
                      </button>
                      <div className="layer-wrap">
                        <button className="map-tool" onClick={() => setLayerOpen(!layerOpen)}>
                          <Layers2 size={14} />{layer}<ChevronDown size={12} />
                        </button>
                        {layerOpen && (
                          <div className="layer-menu">
                            {LAYER_OPTIONS.map((l, i) => (
                              <button key={l} className={layer === l ? 'selected' : ''} onClick={() => { setLayer(l); setLayerOpen(false) }}>
                                <span className={`layer-swatch swatch-${i}`} />{l}{layer === l && <Check size={13} />}
                              </button>
                            ))}
                          </div>
                        )}
                      </div>
                      <button
                        className={`map-tool ${mapFullscreen ? 'selected' : ''}`}
                        onClick={() => void toggleMapFullscreen(overviewMapCardRef.current)}
                        title={mapFullscreen ? 'Exit full screen' : 'View map in full screen'}
                      >
                        {mapFullscreen ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
                        {mapFullscreen ? 'Exit full screen' : 'Full screen'}
                      </button>
                    </div>
                  </div>
                  {loading && (
                    <div className="map-loading-pill">
                      <RefreshCw size={13} className="spin" />
                      Analyzing 25 zones via GEE...
                    </div>
                  )}
                  <div className="map-legend">
                    <div className="legend-title">ENVIRONMENTAL PRIORITY {analysis ? `(${analysis.zones.features.length} ZONES)` : ''}</div>
                    <div><i className="legend-good" />Green · Healthy (&ge;68){analysis ? ` · ${zoneCounts.green}` : ''}</div>
                    <div><i className="legend-mid" />Yellow · Moderate (45–67){analysis ? ` · ${zoneCounts.yellow}` : ''}</div>
                    <div><i className="legend-high" />Red · High stress (&lt;45){analysis ? ` · ${zoneCounts.red}` : ''}</div>
                  </div>
                </div>

                <aside className="area-panel">
                  <div className="area-panel-head">
                    <div>
                      <span className="panel-kicker">{selectedZone ? 'CLICKED SECTOR' : 'AOI SPATIAL AVERAGE'}</span>
                      <h3>{selectedZone?.zone_name ?? activePlace.name}</h3>
                      <span className="area-sub">
                        {selectedZone ? `${selectedZone.area_sq_km} km² · ${activePlace.name}` : `±${analysis?.radius_km ?? radiusKm} km grid mean · ${activePlace.display_name}`}
                      </span>
                    </div>
                  </div>
                  {activeScores && activeMetrics ? (
                    <>
                      <div className="area-score">
                        <div className="area-score-num">{activeScores.health_score}<small>/100</small></div>
                        <span className={`stress-pill stress-${activeScores.stress_level}`}>
                          <i />{activeScores.stress_label.toUpperCase()}
                        </span>
                      </div>
                      <p className={`stress-verdict-box verdict-${activeScores.stress_level}`} style={{ marginTop: 10 }}>
                        <b>WHY {activeScores.stress_level.toUpperCase()}:</b>{' '}
                        {buildStressVerdictSummary(selectedZone?.zone_name ?? activePlace.name, activeScores, activeMetrics)}
                      </p>
                      <div className="area-divider" />
                      <div className="area-signals-title">SIGNAL BREAKDOWN</div>
                      {metricCards.map((m) => (
                        <div className="signal-line" key={m.name}>
                          <div className={`signal-icon ${m.color}`}><m.icon size={14} /></div>
                          <span>{m.name.split(' ')[0]}</span>
                          <div className="signal-track"><i className={m.color} style={{ width: `${m.value}%` }} /></div>
                          <b>{m.value}</b>
                        </div>
                      ))}
                      <div className="concerns">
                        <span>CLASSIFICATION REASONS</span>
                        {activeReasons.map((r) => (
                          <p key={r}><i />{r}</p>
                        ))}
                      </div>
                      <button className="button secondary full" onClick={() => openPage('Future predictions')}>
                        View 2/5/10-yr predictions<ArrowRight size={14} />
                      </button>
                    </>
                  ) : (
                    <div className="empty-side-note">
                      Run analysis to view Water, Tree, Pollution scores, and Random Forest classification reasons for each zone.
                    </div>
                  )}
                </aside>
              </div>

              {analysis && (
                <>
                <div className="bottom-grid">
                  <div className="trend-card">
                    <div className="trend-head">
                      <div><h2>Historical environmental trajectory</h2><p>Consistent 2020–2026 satellite track (TROPOMI uniform, 2020 COVID flagged)</p></div>
                    </div>
                    <div className="chart-legend">
                      <span><i className="blue-key" />Water</span>
                      <span><i className="green-key" />Vegetation</span>
                      <span><i className="amber-key" />Air quality</span>
                    </div>
                    <div className="trend-chart">
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={chartData} margin={{ left: -24, right: 5, top: 8, bottom: 0 }}>
                          <CartesianGrid stroke="#203740" strokeDasharray="3 5" vertical={false} />
                          <XAxis dataKey="d" axisLine={false} tickLine={false} tick={{ fill: '#71888c', fontSize: 11 }} />
                          <YAxis domain={[0, 100]} axisLine={false} tickLine={false} tick={{ fill: '#71888c', fontSize: 11 }} />
                          <Tooltip contentStyle={{ background: '#10232b', border: '1px solid #29434c', borderRadius: 5, color: '#f3f6f3', fontSize: 11 }} />
                          <Line type="monotone" dataKey="w" stroke="#50bce3" strokeWidth={2} dot />
                          <Line type="monotone" dataKey="v" stroke="#50c991" strokeWidth={2} dot />
                          <Line type="monotone" dataKey="a" stroke="#e8b65c" strokeWidth={2} dot />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                  <div className="changes-card">
                    <div className="trend-head">
                      <div><h2>Detected alerts</h2><p>Multi-year satellite change signals</p></div>
                    </div>
                    {analysis.alerts.map((al) => (
                      <div className="change-item" key={al.title}>
                        <div className={`change-mark ${al.category === 'Vegetation' ? 'green-mark' : al.category === 'Water' ? 'blue-mark' : 'amber-mark'}`}>
                          {al.category === 'Vegetation' ? <Leaf size={15} /> : al.category === 'Water' ? <Droplets size={15} /> : <Wind size={15} />}
                        </div>
                        <div><b>{al.title}</b><p>{al.description}</p></div>
                        <span className={`change-value ${al.severity === 'High' ? 'warning' : 'neutral'}`}>{al.severity}</span>
                      </div>
                    ))}
                  </div>
                </div>
                {analysis.provenance && (
                  <div className="trend-card" style={{ marginTop: 14 }}>
                    <div className="trend-head">
                      <div>
                        <h2>Provenance, Uncertainty &amp; Calibration Metadata</h2>
                        <p>Data vintage, clear-sky counts, CAMS grid snap, OpenAQ station distance, and pillar confidence tiers</p>
                      </div>
                    </div>
                    <div className="insight-item">
                      <span className="insight-bullet" />
                      <div>
                        <b>Earth Observation &amp; Biome Window</b>
                        <p>
                          {String(analysis.provenance.growing_season_label ?? 'Growing season')} ({String(analysis.provenance.growing_season_window ?? analysis.observed_year)}) · S2 clear scenes: {String(analysis.provenance.s2_clear_scenes ?? 'N/A')} · Landsat L2SP clear scenes: {String(analysis.provenance.landsat_clear_scenes ?? 'N/A')} · ERA5 P−ET balance: {analysis.metrics.era5_water_balance_mm != null ? `${analysis.metrics.era5_water_balance_mm} mm` : 'N/A'} · Köppen/RESOLVE: {analysis.metrics.koppen_class || 'Global'}
                        </p>
                      </div>
                    </div>
                    <div className="insight-item">
                      <span className="insight-bullet" />
                      <div>
                        <b>Air Quality Calibration &amp; Chronic vs. 24h-Equivalent Separation</b>
                        <p>
                          Domain: {String(analysis.provenance.cams_domain ?? 'cams_global')} (~{String(analysis.provenance.cams_resolution_km ?? 45)} km, snapped {String(analysis.provenance.cams_snapped_lat ?? 'N/A')}, {String(analysis.provenance.cams_snapped_lon ?? 'N/A')}) · OpenAQ: {String(analysis.provenance.openaq_status ?? 'Not queried')}{analysis.provenance.openaq_station_name ? ` (${String(analysis.provenance.openaq_station_name)}, ${String(analysis.provenance.openaq_distance_km)} km, ${String(analysis.provenance.openaq_coverage_pct)}% days)` : ''} · Annual PM2.5 {(analysis.metrics.who_2021_annual_ratio ?? 0).toFixed(1)}× WHO 5 µg/m³ ({analysis.metrics.aqi_basis ?? '24h-equivalent from full-year mean'})
                        </p>
                      </div>
                    </div>
                    <div className="insight-item">
                      <span className="insight-bullet" />
                      <div>
                        <b>Pillar Confidence Tiers &amp; Required Attribution</b>
                        <p>
                          Vegetation: {String((analysis.provenance.pillar_confidence as Record<string, string> | undefined)?.vegetation ?? 'Medium')} · Water/Hydrology: {String((analysis.provenance.pillar_confidence as Record<string, string> | undefined)?.water_hydrology ?? 'Medium')} · Thermal UHI: {String((analysis.provenance.pillar_confidence as Record<string, string> | undefined)?.thermal_uhi ?? 'Medium')} · Air Quality: {String((analysis.provenance.pillar_confidence as Record<string, string> | undefined)?.air_quality ?? 'Low')} · Attribution: {String(analysis.provenance.attribution ?? 'Copernicus CAMS & ERA5 via Open-Meteo (CC BY 4.0); OpenAQ v3 where available')}
                        </p>
                      </div>
                    </div>
                  </div>
                )}
                </>
              )}
            </>
          )}

          {page === 'Environmental map' && (
            <>
              <ManualLocationBar
                activePlace={activePlace}
                busy={loading || gpsBusy}
                focusSignal={manualFocusSignal}
                compact
                onShowLocation={handleShowManualLocation}
                onRequestLivePermission={() => requestLiveDetection('gps_once')}
              />
              <div className="full-map-wrap">
              <div className={`full-map-controls ${mapFullscreen ? 'is-fullscreen' : ''}`} ref={fullMapControlsRef}>
                  <div className="map-toolbar full-toolbar">
                  <div className="map-context"><span className="map-live" />SATELLITE + 25-ZONE RATIO MAP</div>
                  <div className="map-tools">
                    <button
                      className={`map-tool ${showSatellite ? 'selected' : ''}`}
                      onClick={() => setShowSatellite((v) => !v)}
                    >
                      <Satellite size={13} />{showSatellite ? 'Satellite ON' : 'Satellite OFF'}
                    </button>
                    <div className="layer-wrap">
                      <button className="map-tool" onClick={() => setLayerOpen(!layerOpen)}>
                        <Layers2 size={14} />{layer}<ChevronDown size={12} />
                      </button>
                      {layerOpen && (
                        <div className="layer-menu">
                          {LAYER_OPTIONS.map((l, i) => (
                            <button key={l} className={layer === l ? 'selected' : ''} onClick={() => { setLayer(l); setLayerOpen(false) }}>
                              <span className={`layer-swatch swatch-${i}`} />{l}{layer === l && <Check size={13} />}
                            </button>
                          ))}
                        </div>
                      )}
                    </div>
                    <button
                      className={`map-tool ${mapFullscreen ? 'selected' : ''}`}
                      onClick={() => void toggleMapFullscreen(fullMapControlsRef.current)}
                      title={mapFullscreen ? 'Exit full screen' : 'View map in full screen'}
                    >
                      {mapFullscreen ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
                      {mapFullscreen ? 'Exit full screen' : 'Full screen'}
                    </button>
                  </div>
                </div>
                <div className="full-map-canvas">
                  <EnvironmentalMap
                    center={center}
                    layer={layer}
                    opacity={opacity}
                    zones={analysis?.zones ?? null}
                    selectedZoneName={selectedZone?.zone_name ?? null}
                    userLocation={userLocation}
                    showSatellite={showSatellite}
                    satelliteTileUrl={analysis?.satellite_tile_url}
                    onSelectZone={setSelectedZone}
                    onPickCoordinate={handlePickCoordinate}
                  />
                  {loading && (
                    <div className="map-loading-pill">
                      <RefreshCw size={13} className="spin" />
                      Analyzing 25 zones via GEE...
                    </div>
                  )}
                  <div className="map-legend full-legend">
                    <div className="legend-title">ENVIRONMENTAL PRIORITY {analysis ? `(${analysis.zones.features.length} ZONES)` : ''}</div>
                    <div><i className="legend-good" />Green · Relatively healthy{analysis ? ` · ${zoneCounts.green}` : ''}</div>
                    <div><i className="legend-mid" />Yellow · Moderate stress{analysis ? ` · ${zoneCounts.yellow}` : ''}</div>
                    <div><i className="legend-high" />Red · High stress{analysis ? ` · ${zoneCounts.red}` : ''}</div>
                  </div>
                </div>
              </div>
              <aside className="map-side-detail">
                <div className="panel-kicker">{selectedZone ? selectedZone.zone_name.toUpperCase() : 'SELECTED LOCATION'}</div>
                <h2>{activePlace.name}</h2>
                <p>{activePlace.lat.toFixed(4)}°, {activePlace.lon.toFixed(4)}°</p>
                {activeScores && activeMetrics ? (
                  <>
                    <div className="large-index">
                      {activeScores.health_score}<small>/100</small>
                      <span style={{ color: stressColor(activeScores.stress_level) }}>{activeScores.stress_label.toUpperCase()}</span>
                    </div>
                    <p className={`stress-verdict-box verdict-${activeScores.stress_level}`} style={{ marginBottom: 10 }}>
                      <b>WHY {activeScores.stress_level.toUpperCase()}:</b>{' '}
                      {buildStressVerdictSummary(selectedZone?.zone_name ?? activePlace.name, activeScores, activeMetrics)}
                    </p>
                    {metricCards.map((m) => (
                      <div className="map-metric" key={m.name}><span>{m.name}</span><b>{m.value}<small>/100</small></b></div>
                    ))}
                      <div className="map-metric"><span>TREE / BUILT / WATER</span><b>{activeMetrics.tree_ratio_pct.toFixed(1)}%<small> / {activeMetrics.built_ratio_pct.toFixed(1)}% / {activeMetrics.water_ratio_pct.toFixed(1)}%</small></b></div>
                      <div className="map-metric"><span>AIR QUALITY (PM2.5 &amp; 24H-EQUIV AQI)</span><b>{activeMetrics.pm25.toFixed(1)}<small> µg/m³ ({(activeMetrics.who_2021_annual_ratio ?? activeMetrics.pm25 / 5).toFixed(1)}x WHO) · EPA {Math.round(activeMetrics.us_epa_aqi ?? activeMetrics.aqi)} · CPCB {Math.round(activeMetrics.india_cpcb_naqi ?? 0)} · EU {Math.round(activeMetrics.european_aqi ?? 0)}</small></b></div>
                      <div className="map-metric"><span>SURFACE TEMP &amp; BIOME</span><b>{activeMetrics.lst_c.toFixed(1)}<small> °C{activeMetrics.koppen_class ? ` · ${activeMetrics.koppen_class}` : ''}</small></b></div>
                    <div className="map-metric"><span>OSM CONTEXT</span><b>{analysis?.osm_context.green_features ?? 0}<small> parks · {analysis?.osm_context.water_features ?? 0} water</small></b></div>
                  </>
                ) : (
                  <p className="empty-side-note">Click anywhere on the map or search a location above to fetch satellite observations.</p>
                )}
                <label className="opacity-label">Overlay opacity <span>{opacity}%</span></label>
                <input className="range" type="range" min={10} max={100} value={opacity} onChange={(e) => setOpacity(Number(e.target.value))} />
                <button
                  className={`button secondary full ${gpsTracking ? 'saved' : ''}`}
                  style={{ marginBottom: 8 }}
                  onClick={() => requestLiveDetection('gps_track')}
                >
                  <LocateFixed size={14} />
                  {gpsTracking ? 'Live GPS Tracking ON' : 'Track My Live Location'}
                </button>
                <a
                  className="button secondary full"
                  style={{ marginBottom: 8 }}
                  href={buildGoogleMapsSearchUrl({ lat: activePlace.lat, lon: activePlace.lon })}
                  target="_blank"
                  rel="noopener noreferrer"
                >
                  <ExternalLink size={14} />
                  Open in Google Maps
                </a>
                <button className="button primary full" onClick={() => void runAnalysis(activePlace, true)} disabled={loading}>
                  {loading ? 'Querying GEE...' : 'Run / Refresh GEE Analysis'}<ArrowRight size={14} />
                </button>
              </aside>
            </div>
            </>
          )}

          {page === 'Live detection' && (
            <div className="detail-page">
              <ManualLocationBar
                activePlace={activePlace}
                busy={liveLoading || gpsBusy}
                focusSignal={manualFocusSignal}
                compact
                onShowLocation={handleShowManualLocation}
                onRequestLivePermission={() => requestLiveDetection('gps_once')}
              />
              <div className="live-control-bar">
                <div className="live-status-pill">
                  <span className={`pulse ${autoLiveScan || gpsTracking ? '' : 'warn-pulse'}`} />
                  <b>{gpsTracking ? 'LIVE GPS + SATELLITE MONITOR' : autoLiveScan ? 'AUTO-MONITOR ACTIVE (60s)' : 'LIVE SATELLITE SCANNER'}</b>
                  {userLocation && (
                    <span className="gps-badge">
                      <LocateFixed size={11} />
                      GPS {userLocation.lat.toFixed(4)}°, {userLocation.lon.toFixed(4)}° (±{Math.round(userLocation.accuracy)}m)
                    </span>
                  )}
                  {liveReport && <small>Last scan: {liveReport.scanned_at}</small>}
                </div>
                <div className="live-controls-right">
                  <div className="filter-tabs">
                    {([14, 30, 45] as const).map((w) => (
                      <button key={w} className={liveWindowDays === w ? 'active' : ''} onClick={() => setLiveWindowDays(w)}>
                        {w}d window
                      </button>
                    ))}
                  </div>
                  <button
                    className={`button secondary ${gpsTracking ? 'saved' : ''}`}
                    onClick={() => requestLiveDetection('gps_track')}
                  >
                    <LocateFixed size={14} className={gpsTracking ? 'spin' : ''} />
                    {gpsTracking ? 'Live GPS ON' : 'Track My GPS'}
                  </button>
                  <button className="button secondary" onClick={() => requestLiveDetection('gps_once')} disabled={gpsBusy || liveLoading}>
                    <LocateFixed size={14} />
                    {gpsBusy ? 'Locating...' : 'Use My Location'}
                  </button>
                  <button
                    className={`button secondary ${autoLiveScan ? 'saved' : ''}`}
                    onClick={() => requestLiveDetection('auto_scan')}
                  >
                    <Radio size={14} className={autoLiveScan ? 'spin' : ''} />
                    {autoLiveScan ? 'Auto-Scan ON' : 'Auto-Scan OFF'}
                  </button>
                  <button className="button primary" onClick={() => void runLiveScan()} disabled={liveLoading}>
                    <RefreshCw size={14} className={liveLoading ? 'spin' : ''} />
                    {liveLoading ? 'Scanning GEE...' : `Scan ${activePlace.name}`}
                  </button>
                </div>
              </div>

              {liveReport ? (
                <>
                  <div className="detail-summary">
                    {liveReport.passes.map((p) => (
                      <div className="summary-tile" key={p.sensor}>
                        <span>{p.sensor.toUpperCase()}</span>
                        <b>{p.scenes_found} <small>scenes</small></b>
                        <i>Latest: {p.latest_acquisition}</i>
                      </div>
                    ))}
                  </div>

                  <div className="live-delta-grid">
                    <div className="summary-tile">
                      <span>VEGETATION (NDVI Δ)</span>
                      <b className={liveReport.deltas.ndvi_delta_pct <= -8 ? 'caution-text' : 'good-text'}>
                        {liveReport.deltas.ndvi_delta_pct > 0 ? '+' : ''}{liveReport.deltas.ndvi_delta_pct}%
                      </b>
                      <i>Recent {liveReport.deltas.ndvi_recent.toFixed(3)} vs {liveReport.deltas.ndvi_baseline.toFixed(3)}</i>
                    </div>
                    <div className="summary-tile">
                      <span>SURFACE WATER (MNDWI Δ)</span>
                      <b className={liveReport.deltas.mndwi_delta_pct <= -10 ? 'caution-text' : 'good-text'}>
                        {liveReport.deltas.mndwi_delta_pct > 0 ? '+' : ''}{liveReport.deltas.mndwi_delta_pct}%
                      </b>
                      <i>Recent {liveReport.deltas.mndwi_recent.toFixed(3)} vs {liveReport.deltas.mndwi_baseline.toFixed(3)}</i>
                    </div>
                    <div className="summary-tile">
                      <span>THERMAL ANOMALY (LST Δ)</span>
                      <b className={liveReport.deltas.lst_delta_c >= 2.0 ? 'caution-text' : 'good-text'}>
                        {liveReport.deltas.lst_delta_c > 0 ? '+' : ''}{liveReport.deltas.lst_delta_c.toFixed(1)} °C
                      </b>
                      <i>Recent {liveReport.deltas.lst_recent_c.toFixed(1)} °C vs {liveReport.deltas.lst_baseline_c.toFixed(1)} °C</i>
                    </div>
                    <div className="summary-tile">
                      <span>TROPOMI NO2 (NRTI Δ)</span>
                      <b className={liveReport.deltas.no2_delta_pct >= 12 ? 'caution-text' : 'good-text'}>
                        {liveReport.deltas.no2_delta_pct > 0 ? '+' : ''}{liveReport.deltas.no2_delta_pct}%
                      </b>
                      <i>{liveReport.deltas.no2_recent.toFixed(1)} vs {liveReport.deltas.no2_baseline.toFixed(1)} µmol/m²</i>
                    </div>
                  </div>

                  <div className="map-layout" style={{ marginTop: 12 }}>
                    <div className={`map-card ${mapFullscreen ? 'is-fullscreen' : ''}`} ref={liveMapCardRef}>
                      <EnvironmentalMap
                        center={center}
                        layer="Environmental health"
                        opacity={opacity}
                        zones={liveHotspotZones}
                        selectedZoneName={selectedZone?.zone_name ?? null}
                        userLocation={userLocation}
                        showSatellite={showSatellite}
                        satelliteTileUrl={analysis?.satellite_tile_url}
                        onSelectZone={setSelectedZone}
                        onPickCoordinate={(lat, lon) => {
                          void reverseLookup(lat, lon)
                            .then((res) => {
                              setCenter([res.lon, res.lat])
                              setActivePlace({ name: res.name, display_name: res.display_name, lat: res.lat, lon: res.lon })
                              return Promise.all([
                                runAnalysis(res),
                                runLiveScan({ name: res.name, lat: res.lat, lon: res.lon }),
                              ])
                            })
                            .catch(() =>
                              Promise.all([
                                runAnalysis({ name: `Area ${lat.toFixed(3)}, ${lon.toFixed(3)}`, lat, lon }),
                                runLiveScan({ name: `Area ${lat.toFixed(3)}, ${lon.toFixed(3)}`, lat, lon }),
                              ]),
                            )
                        }}
                      />
                      <div className="map-toolbar">
                        <div className="map-context">
                          <span className="map-live" />LIVE CHANGE HOTSPOTS · {liveReport.overall_label.toUpperCase()}
                        </div>
                        <div className="map-tools">
                          <button
                            className={`map-tool ${showSatellite ? 'selected' : ''}`}
                            onClick={() => setShowSatellite((v) => !v)}
                          >
                            <Satellite size={13} />{showSatellite ? 'Satellite ON' : 'Satellite OFF'}
                          </button>
                          <button
                            className={`map-tool ${mapFullscreen ? 'selected' : ''}`}
                            onClick={() => void toggleMapFullscreen(liveMapCardRef.current)}
                          >
                            {mapFullscreen ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
                            {mapFullscreen ? 'Exit full screen' : 'Full screen'}
                          </button>
                        </div>
                      </div>
                      <div className="map-legend">
                        <div className="legend-title">ANOMALY HOTSPOTS</div>
                        <div><i className="legend-good" />Green · Within baseline</div>
                        <div><i className="legend-mid" />Yellow · Watch shift</div>
                        <div><i className="legend-high" />Red · Active anomaly</div>
                      </div>
                    </div>

                    <aside className="area-panel">
                      <div className="area-panel-head">
                        <div>
                          <span className="panel-kicker">HOTSPOT INSPECTOR</span>
                          <h3>{selectedZone?.zone_name ?? liveReport.location_name}</h3>
                          <span className="area-sub">{liveReport.overall_label}</span>
                        </div>
                      </div>
                      <div className="concerns" style={{ marginTop: 14 }}>
                        <span>DETECTED ANOMALIES</span>
                        {(selectedZone?.reasons ?? liveReport.alerts.map((a) => a.title)).map((sig) => (
                          <p key={sig}><i />{sig}</p>
                        ))}
                      </div>
                      <div className="concerns" style={{ marginTop: 14 }}>
                        <span>LATEST SCAN ALERTS</span>
                        {liveReport.alerts.map((al) => (
                          <p key={`${al.title}-${al.observed_date}`}><i /><b>{al.severity}:</b> {al.description}</p>
                        ))}
                      </div>
                    </aside>
                  </div>
                </>
              ) : (
                <div className="empty-analysis-card">
                  <div>
                    <Radio size={22} />
                    <div>
                      <h3>Run a near-real-time satellite change scan</h3>
                      <p>
                        Compares the latest Google Earth Engine Sentinel-2, Sentinel-5P NRTI, and Landsat 9 scenes
                        (last {liveWindowDays} days) against the same seasonal window one year ago to flag rapid vegetation loss,
                        water shrinkage, heat spikes, and NO2 surges.
                      </p>
                    </div>
                  </div>
                  <button className="button primary" onClick={() => void runLiveScan()} disabled={liveLoading}>
                    {liveLoading ? 'Scanning GEE...' : `Scan ${activePlace.name} Now`}
                  </button>
                </div>
              )}

              <div className="action-content" style={{ marginTop: 14 }}>
                <div className="action-toolbar">
                  <div className="panel-kicker">POSTGIS LIVE DETECTION FEED</div>
                  <span className="demo-caption">{liveFeed.length} STORED EVENTS</span>
                </div>
                <div className="alert-list">
                  {liveFeed.length === 0 ? (
                    <p className="empty-side-note">No live anomalies persisted yet. Run a scan above to populate the feed.</p>
                  ) : (
                    liveFeed.map((a, idx) => (
                      <article className="alert-row" key={`${a.place}-${a.title}-${idx}`}>
                        <div className={`alert-severity ${a.severity.toLowerCase()}`} />
                        <div className="alert-main">
                          <div className="alert-meta">
                            <span>{a.category.toUpperCase()} · {a.place.toUpperCase()}</span>
                            <i className={`severity-tag ${a.severity.toLowerCase()}`}>{a.severity}</i>
                            <time>{a.observed_date}</time>
                          </div>
                          <h3>{a.title}</h3>
                          <p>{a.description}</p>
                        </div>
                      </article>
                    ))
                  )}
                </div>
              </div>
            </div>
          )}

          {pageDetail && (
            <div className="detail-page">
              {page === 'Historical analysis' && (
                <ManualLocationBar
                  activePlace={activePlace}
                  busy={loading || gpsBusy}
                  focusSignal={manualFocusSignal}
                  compact
                  onShowLocation={handleShowManualLocation}
                  onRequestLivePermission={() => requestLiveDetection('gps_once')}
                />
              )}
              {analysis && activeScores && activeMetrics ? (
                <>
                  <div className="detail-summary">
                    <div className="summary-tile"><span>OVERALL HEALTH</span><b>{activeScores.health_score}<small>/100</small></b><i>{activeScores.stress_label}</i></div>
                    <div className="summary-tile"><span>SPECTRAL INDICES</span><b>NDVI {activeMetrics.ndvi.toFixed(2)}</b><i>EVI {activeMetrics.evi.toFixed(2)} · MNDWI {activeMetrics.mndwi.toFixed(2)}</i></div>
                    <div className="summary-tile"><span>LANDSAT & SENTINEL-5P</span><b>{activeMetrics.lst_c.toFixed(1)} °C</b><i>NO2 {activeMetrics.no2_umol_m2.toFixed(1)} µmol/m² · Aerosol {activeMetrics.aerosol_index.toFixed(2)}</i></div>
                  </div>

                  {(page === 'Water intelligence' || page === 'Vegetation intelligence' || page === 'Air intelligence') && (
                    <div className="detail-columns">
                      <section className="trend-card detail-chart-card">
                        <div className="trend-head">
                          <div><h2>Multi-year satellite series ({activePlace.name})</h2><p>Sentinel-2, Landsat & Sentinel-5P observations</p></div>
                        </div>
                        <div className="detail-chart">
                          <ResponsiveContainer width="100%" height="100%">
                            <AreaChart data={chartData}>
                              <CartesianGrid stroke="#203740" strokeDasharray="3 5" vertical={false} />
                              <XAxis dataKey="d" axisLine={false} tickLine={false} tick={{ fill: '#71888c', fontSize: 11 }} />
                              <YAxis domain={[0, 100]} axisLine={false} tickLine={false} tick={{ fill: '#71888c', fontSize: 11 }} />
                              <Tooltip contentStyle={{ background: '#10232b', border: '1px solid #29434c', borderRadius: 5, color: '#f3f6f3', fontSize: 11 }} />
                              <Area
                                type="monotone"
                                dataKey={page === 'Water intelligence' ? 'w' : page === 'Air intelligence' ? 'a' : 'v'}
                                stroke={page === 'Water intelligence' ? '#50bce3' : page === 'Air intelligence' ? '#e8b65c' : '#50c991'}
                                strokeWidth={2}
                                fill="#45b9dd"
                                fillOpacity={0.1}
                              />
                            </AreaChart>
                          </ResponsiveContainer>
                        </div>
                      </section>
                      <section className="trend-card insight-card">
                        <div className="trend-head"><div><h2>Measured indicators & OSM context</h2><p>Satellite + OpenStreetMap signals</p></div><Sparkles size={16} className="spark-icon" /></div>
                        <div className="insight-item"><span className="insight-bullet" /><div><b>Water indices</b><p>NDWI: {activeMetrics.ndwi.toFixed(3)} · MNDWI: {activeMetrics.mndwi.toFixed(3)} · OSM water bodies: {analysis.osm_context.water_features}</p></div></div>
                        <div className="insight-item"><span className="insight-bullet" /><div><b>Vegetation & thermal</b><p>NDVI: {activeMetrics.ndvi.toFixed(3)} · EVI: {activeMetrics.evi.toFixed(3)} · LST: {activeMetrics.lst_c.toFixed(1)} °C · OSM parks: {analysis.osm_context.green_features}</p></div></div>
                        <div className="insight-item"><span className="insight-bullet" /><div><b>Sentinel-5P gases</b><p>NO2: {activeMetrics.no2_umol_m2.toFixed(1)} µmol/m² · SO2: {activeMetrics.so2_umol_m2.toFixed(1)} µmol/m² · CO: {activeMetrics.co_mmol_m2.toFixed(1)} mmol/m² · Aerosol: {activeMetrics.aerosol_index.toFixed(2)}</p></div></div>
                      </section>
                    </div>
                  )}

                  {page === 'Historical analysis' && (
                    <HistoricalAnalysisPanel
                      analysis={analysis}
                      loading={loading}
                      onRefreshHistory={() => void runAnalysis(activePlace, true)}
                    />
                  )}

                  {page === 'Future predictions' && (
                    <div className="forecast-panel">
                      <div className="forecast-controls">
                        <div>
                          <span className="panel-kicker">HORIZON</span>
                          <div className="filter-tabs horizon-tabs">
                            {([2, 5, 10] as const).map((h) => (
                              <button className={horizon === h ? 'active' : ''} key={h} onClick={() => setHorizon(h)}>{h} years</button>
                            ))}
                          </div>
                        </div>
                        <div>
                          <span className="panel-kicker">SCENARIO TRACK</span>
                          <div className="filter-tabs horizon-tabs">
                            <button className={scenario === 'baseline_drift' ? 'active' : ''} onClick={() => setScenario('baseline_drift')}>Baseline Drift (SSP2-4.5)</button>
                            <button className={scenario === 'high_stress' ? 'active' : ''} onClick={() => setScenario('high_stress')}>High-Stress (SSP5-8.5)</button>
                            <button className={scenario === 'sustainable_intervention' ? 'active' : ''} onClick={() => setScenario('sustainable_intervention')}>Sustainable Intervention (+AOI)</button>
                          </div>
                        </div>
                      </div>

                      {predictions?.backtest && (
                        <div className="forecast-reliability-strip">
                          <div className="forecast-rel-card">
                            <span>FORECAST RELIABILITY</span>
                            <div className={`rel-badge rel-${predictions.backtest.reliability_badge.toLowerCase()}`}>
                              {predictions.backtest.reliability_badge.toUpperCase()} CONFIDENCE
                            </div>
                            <small>{predictions.backtest.folds_evaluated} leakage-free hindcast folds</small>
                          </div>
                          <div className="forecast-rel-card">
                            <span>ROLLING BACKTEST MAE</span>
                            <b>±{predictions.backtest.mae_health_pts.toFixed(1)} pts</b>
                            <small>RMSE {predictions.backtest.rmse_health_pts.toFixed(1)} · Skill {(predictions.backtest.skill_vs_persistence * 100 >= 0 ? '+' : '')}{(predictions.backtest.skill_vs_persistence * 100).toFixed(0)}% vs persistence</small>
                          </div>
                          <div className="forecast-rel-card">
                            <span>HISTORICAL BACKBONE</span>
                            <b>{predictions.backtest.history_span_years} yrs</b>
                            <small>MODIS 250m/1km + ERA5-Land</small>
                          </div>
                          <div className="forecast-rel-card">
                            <span>IPCC CMIP6 ENSEMBLE</span>
                            <b>{predictions.backtest.cmip6_model_count} GCMs</b>
                            <small>NASA GDDP-CMIP6 (SSP2-4.5 &amp; SSP5-8.5)</small>
                          </div>
                          <div className="forecast-rel-card">
                            <span>CONFORMAL COVERAGE</span>
                            <b>{predictions.backtest.empirical_coverage_90}</b>
                            <small>80% interval: {predictions.backtest.empirical_coverage_80}</small>
                          </div>
                        </div>
                      )}

                      {activeForecast && (
                        <>
                          {(() => {
                            const baseRow = predictions?.forecasts.find((f) => f.horizon_years === horizon && f.scenario === 'baseline_drift')
                            const highRow = predictions?.forecasts.find((f) => f.horizon_years === horizon && (f.scenario === 'high_stress' || f.scenario === 'no_action'))
                            const intvRow = predictions?.forecasts.find((f) => f.horizon_years === horizon && f.scenario === 'sustainable_intervention')
                            const intvDeltaVsBase = baseRow && intvRow ? intvRow.projected_health_score - baseRow.projected_health_score : 0
                            const stressAvoided = intvRow && highRow ? intvRow.projected_health_score - highRow.projected_health_score : intvDeltaVsBase
                            return (
                              <>
                                <div className="forecast-cards">
                                  <div className="forecast-card">
                                    <span className="forecast-icon green"><Leaf size={15} /></span>
                                    <small>PROJECTED HEALTH ({horizon}Y)</small>
                                    <b className={activeForecast.projected_health_score >= activeScores.health_score ? 'good-change' : 'caution-change'}>
                                      {activeForecast.projected_health_score}/100
                                    </b>
                                    <i>
                                      80% CI {activeForecast.health_ci80_low ?? activeForecast.projected_health_score}–{activeForecast.health_ci80_high ?? activeForecast.projected_health_score} · 90% CI {activeForecast.health_ci_low ?? activeForecast.projected_health_score}–{activeForecast.health_ci_high ?? activeForecast.projected_health_score} · {(activeForecast.projected_stress_level ?? activeScores.stress_level).toUpperCase()}
                                    </i>
                                  </div>
                                  <div className="forecast-card">
                                    <span className="forecast-icon blue"><Droplets size={15} /></span>
                                    <small>CANOPY &amp; HYDROLOGY ({horizon}Y)</small>
                                    <b className={activeForecast.vegetation_change_pct >= 0 ? 'good-change' : 'caution-change'}>
                                      Veg {activeForecast.vegetation_change_pct > 0 ? '+' : ''}{activeForecast.vegetation_change_pct}% · H₂O {activeForecast.water_change_pct > 0 ? '+' : ''}{activeForecast.water_change_pct}%
                                    </b>
                                    <i>
                                      {activeForecast.projected_tree_pct != null ? `Tree ${activeForecast.projected_tree_pct.toFixed(1)}% · ` : ''}
                                      {activeForecast.projected_ndvi != null ? `NDVI ${activeForecast.projected_ndvi.toFixed(3)} · ` : ''}
                                      {activeForecast.cmip6_pr_delta_pct != null ? `CMIP6 Precip ${activeForecast.cmip6_pr_delta_pct > 0 ? '+' : ''}${activeForecast.cmip6_pr_delta_pct.toFixed(1)}%` : `Water ${activeForecast.projected_water_score}/100`}
                                    </i>
                                  </div>
                                  <div className="forecast-card">
                                    <span className="forecast-icon amber"><Wind size={15} /></span>
                                    <small>CMIP6 THERMAL &amp; AOI GAIN</small>
                                    <b className={intvDeltaVsBase >= 0 ? 'good-change' : 'caution-change'}>
                                      +{intvDeltaVsBase} vs Baseline ({stressAvoided >= 0 ? `+${stressAvoided}` : stressAvoided} vs SSP5-8.5)
                                    </b>
                                    <i>
                                      Air {activeForecast.pollution_change_pct > 0 ? '+' : ''}{activeForecast.pollution_change_pct}% · {activeForecast.projected_lst_c != null ? `LST ${activeForecast.projected_lst_c.toFixed(1)} °C ` : ''}({activeForecast.lst_change_c > 0 ? '+' : ''}{activeForecast.lst_change_c} °C{activeForecast.cmip6_tas_delta_c != null ? ` · CMIP6 ΔT ${activeForecast.cmip6_tas_delta_c > 0 ? '+' : ''}${activeForecast.cmip6_tas_delta_c.toFixed(2)}°C` : ''})
                                    </i>
                                  </div>
                                </div>

                                {(predictions?.trajectory_series?.length ?? 0) > 0 && (
                                  <div className="trend-card forecast-chart-card">
                                    <div className="trend-head">
                                      <div>
                                        <h2>Multi-Horizon Climate &amp; AOI Trajectory ({predictions?.baseline_year ?? 2026} → {(predictions?.baseline_year ?? 2026) + 10})</h2>
                                        <p>20-year damped MODIS/ERA5 drift coupled with IPCC CMIP6 SSP2-4.5 Baseline, SSP5-8.5 High-Stress, and Additive Local Intervention (conformal 90% CI)</p>
                                      </div>
                                      {predictions?.plantable_headroom_pct != null && (
                                        <span className="demo-caption">PLANTABLE HEADROOM CAP: {predictions.plantable_headroom_pct.toFixed(1)}%</span>
                                      )}
                                    </div>
                                    <div className="forecast-chart-box">
                                      <ResponsiveContainer width="100%" height="100%">
                                        <ComposedChart data={predictions?.trajectory_series ?? []} margin={{ left: -16, right: 12, top: 10, bottom: 2 }}>
                                          <CartesianGrid stroke="#203740" strokeDasharray="3 5" vertical={false} />
                                          <XAxis dataKey="label" axisLine={false} tickLine={false} tick={{ fill: '#8ba1a3', fontSize: 11 }} />
                                          <YAxis domain={[0, 100]} axisLine={false} tickLine={false} tick={{ fill: '#8ba1a3', fontSize: 11 }} />
                                          <Tooltip contentStyle={{ background: '#10232b', border: '1px solid #29434c', borderRadius: 6, color: '#f3f6f3', fontSize: 12 }} />
                                          <Legend wrapperStyle={{ fontSize: 11 }} />
                                          <ReferenceLine y={70} stroke="#4bc89044" strokeDasharray="4 4" />
                                          <ReferenceLine y={40} stroke="#ec686444" strokeDasharray="4 4" />
                                          <Area type="monotone" dataKey="intervention_high" name="Intervention 90% High" stroke="none" fill="#4bc890" fillOpacity={0.08} />
                                          <Area type="monotone" dataKey="high_stress_low" name="SSP5-8.5 90% Low" stroke="none" fill="#ec6864" fillOpacity={0.08} />
                                          <Line type="monotone" dataKey="high_stress_health" name="High-Stress (SSP5-8.5)" stroke="#ec6864" strokeWidth={2.2} strokeDasharray="6 4" dot={{ r: 3 }} />
                                          <Line type="monotone" dataKey="baseline_health" name="Baseline Drift (SSP2-4.5)" stroke="#50bce3" strokeWidth={2.5} dot={{ r: 3.5 }} />
                                          <Line type="monotone" dataKey="intervention_health" name="Sustainable Intervention (+AOI)" stroke="#4bc890" strokeWidth={2.5} dot={{ r: 3.5 }} />
                                        </ComposedChart>
                                      </ResponsiveContainer>
                                    </div>
                                  </div>
                                )}

                                <div className="forecast-sim-grid">
                                  <div className="trend-card">
                                    <div className="trend-head">
                                      <div>
                                        <h2>Bounded Local Intervention Simulator</h2>
                                        <p>Additive sensitivity above Baseline Drift within plantable headroom ({predictions?.plantable_headroom_pct?.toFixed(1) ?? 'N/A'}%) &amp; airshed cap (≤4.2%)</p>
                                      </div>
                                      <button
                                        className="button primary"
                                        disabled={simBusy || !analysis}
                                        onClick={() => {
                                          if (!analysis) return
                                          setSimBusy(true)
                                          void fetchPredictions(analysis.name, { treeEffort, waterEffort, airEffort })
                                            .then((p) => {
                                              setPredictions(p)
                                              notify('Recalculated CMIP6 + 20y damped forecasts')
                                            })
                                            .finally(() => setSimBusy(false))
                                        }}
                                      >
                                        <RefreshCw size={13} className={simBusy ? 'spin' : ''} />
                                        {simBusy ? 'Simulating...' : 'Run Sensitivity'}
                                      </button>
                                    </div>
                                    <div className="sim-sliders">
                                      <label>
                                        <span>Native Canopy Planting Intensity <b>{Math.round(treeEffort * 100)}%</b></span>
                                        <input className="range" type="range" min={0.2} max={1.5} step={0.1} value={treeEffort} onChange={(e) => setTreeEffort(Number(e.target.value))} />
                                      </label>
                                      <label>
                                        <span>Rainwater &amp; Permeable Recharge <b>{Math.round(waterEffort * 100)}%</b></span>
                                        <input className="range" type="range" min={0.2} max={1.5} step={0.1} value={waterEffort} onChange={(e) => setWaterEffort(Number(e.target.value))} />
                                      </label>
                                      <label>
                                        <span>Corridor Dust &amp; Transit Buffer <b>{Math.round(airEffort * 100)}%</b></span>
                                        <input className="range" type="range" min={0.2} max={1.5} step={0.1} value={airEffort} onChange={(e) => setAirEffort(Number(e.target.value))} />
                                      </label>
                                    </div>
                                  </div>

                                  {(predictions?.trend_diagnostics?.length ?? 0) > 0 && (
                                    <div className="trend-card">
                                      <div className="trend-head">
                                        <div>
                                          <h2>20-Year Secular &amp; Sentinel Diagnostics</h2>
                                          <p>Damped Theil-Sen slopes &amp; Mann-Kendall p-values (excl. 2020 COVID-19 outlier)</p>
                                        </div>
                                      </div>
                                      <div className="diag-list">
                                        {predictions?.trend_diagnostics?.map((d) => (
                                          <div className="diag-row" key={d.pillar}>
                                            <div>
                                              <b>{d.pillar}</b>
                                              <small>{d.slope_per_year > 0 ? '+' : ''}{d.slope_per_year}/yr · {d.significance}</small>
                                            </div>
                                            <span className={`diag-badge dir-${d.direction}`}>{d.direction.toUpperCase()} · p={d.mann_kendall_p.toFixed(2)}</span>
                                          </div>
                                        ))}
                                      </div>
                                    </div>
                                  )}
                                </div>

                                <div className="trend-card" style={{ marginTop: 10 }}>
                                  <div className="trend-head">
                                    <div>
                                      <h2>2, 5 &amp; 10-Year Climate &amp; Intervention Matrix</h2>
                                      <p>Strict monotonic tracks: High-Stress (SSP5-8.5) ≤ Baseline Drift (SSP2-4.5) ≤ Sustainable Intervention (+AOI)</p>
                                    </div>
                                  </div>
                                  <div className="history-table-scroll">
                                    <table className="history-table">
                                      <thead>
                                        <tr>
                                          <th>Horizon</th>
                                          <th>High-Stress SSP5-8.5 (90% CI)</th>
                                          <th>Baseline SSP2-4.5 (90% CI)</th>
                                          <th>Intervention +AOI (90% CI)</th>
                                          <th>AOI Lift vs Base</th>
                                          <th>Tree / NDVI</th>
                                          <th>LST (SSP5 → Intv)</th>
                                          <th>Local Air Δ</th>
                                        </tr>
                                      </thead>
                                      <tbody>
                                        {([2, 5, 10] as const).map((h) => {
                                          const hRow = predictions?.forecasts.find((f) => f.horizon_years === h && (f.scenario === 'high_stress' || f.scenario === 'no_action'))
                                          const bRow = predictions?.forecasts.find((f) => f.horizon_years === h && f.scenario === 'baseline_drift')
                                          const iRow = predictions?.forecasts.find((f) => f.horizon_years === h && f.scenario === 'sustainable_intervention')
                                          if (!bRow || !iRow) return null
                                          const netVsBase = iRow.projected_health_score - bRow.projected_health_score
                                          return (
                                            <tr key={h} className={horizon === h ? 'selected-year-row' : ''}>
                                              <td>+<b>{h}</b> Yr ({(predictions?.baseline_year ?? 2026) + h})</td>
                                              <td>{hRow ? <span className={`year-score-pill pill-${hRow.projected_stress_level ?? 'red'}`}>{hRow.projected_health_score}/100 ({hRow.health_ci_low}–{hRow.health_ci_high})</span> : '—'}</td>
                                              <td><span className={`year-score-pill pill-${bRow.projected_stress_level ?? 'yellow'}`}>{bRow.projected_health_score}/100 ({bRow.health_ci_low}–{bRow.health_ci_high})</span></td>
                                              <td><span className={`year-score-pill pill-${iRow.projected_stress_level ?? 'green'}`}>{iRow.projected_health_score}/100 ({iRow.health_ci_low}–{iRow.health_ci_high})</span></td>
                                              <td className="good-text">+{netVsBase} pts</td>
                                              <td>{iRow.projected_tree_pct != null ? `${iRow.projected_tree_pct.toFixed(1)}%` : `+${iRow.vegetation_change_pct}%`} ({iRow.projected_ndvi?.toFixed(3) ?? '—'})</td>
                                              <td>{hRow?.projected_lst_c?.toFixed(1) ?? bRow.projected_lst_c?.toFixed(1) ?? '—'}°C → {iRow.projected_lst_c?.toFixed(1) ?? '—'}°C</td>
                                              <td>{iRow.pollution_change_pct.toFixed(1)}% (local)</td>
                                            </tr>
                                          )
                                        })}
                                      </tbody>
                                    </table>
                                  </div>
                                </div>
                              </>
                            )
                          })()}
                        </>
                      )}

                      <div className="forecast-caveat" style={{ marginTop: 12 }}>
                        <CircleHelp size={14} />
                        <span>
                          <b>Model:</b> {activeForecast?.model_used ?? 'CMIP6 + Damped 20y Trend + Conformal CI'}.
                          {predictions?.backtest && (
                            <> <b>Validation:</b> {predictions.backtest.reliability_reason}.</>
                          )}
                          {' '}Intervention scenarios report literature-bounded AOI sensitivity ranges additive over SSP2-4.5 Baseline Drift and do not attribute regional PM2.5 cuts to local tree planting alone.
                        </span>
                      </div>

                      {predictions?.policy_research && (
                        <div className="policy-research-section">
                          <div className="trend-head">
                            <div>
                              <h2>Live Government Schemes, Blogs &amp; Research ({predictions.policy_research.region_query})</h2>
                              <p>{predictions.policy_research.fetched_from}</p>
                            </div>
                            <button
                              className="button secondary"
                              disabled={policyBusy}
                              onClick={() => {
                                if (!analysis) return
                                setPolicyBusy(true)
                                void fetchPredictions(analysis.name)
                                  .then((p) => {
                                    setPredictions(p)
                                    notify(`Refreshed live schemes & web research for ${analysis.name}`)
                                  })
                                  .finally(() => setPolicyBusy(false))
                              }}
                            >
                              <RefreshCw size={13} className={policyBusy ? 'spin' : ''} />
                              {policyBusy ? 'Researching web...' : 'Refresh Web Research'}
                            </button>
                          </div>

                          <div className="policy-kpi-strip">
                            <div><span>SCHEMES &amp; MISSIONS</span><b>{predictions.policy_research.schemes_found}</b></div>
                            <div><span>ENV BLOGS</span><b>{predictions.policy_research.blogs_found}</b></div>
                            <div><span>RESEARCH PAPERS</span><b>{predictions.policy_research.research_papers_found}</b></div>
                            <div><span>POLICY MOMENTUM</span><b>{predictions.policy_research.policy_momentum_score.toFixed(0)}<small>/100</small></b></div>
                          </div>

                          <div className="policy-synthesis">
                            {predictions.policy_research.synthesis.map((line) => (
                              <p key={line}><Sparkles size={13} /><span>{line}</span></p>
                            ))}
                          </div>

                          <div className="filter-tabs" style={{ marginBottom: 10 }}>
                            {[
                              { k: 'all', label: 'All Sources' },
                              { k: 'government_scheme', label: 'Gov Schemes' },
                              { k: 'environmental_blog', label: 'Blogs' },
                              { k: 'scientific_research', label: 'Research Papers' },
                              { k: 'local_news', label: 'Local News' },
                            ].map((t) => (
                              <button
                                key={t.k}
                                className={policyFilter === t.k ? 'active' : ''}
                                onClick={() => setPolicyFilter(t.k)}
                              >
                                {t.label}
                              </button>
                            ))}
                          </div>

                          <div className="policy-article-list">
                            {predictions.policy_research.articles
                              .filter((a) => policyFilter === 'all' || a.category === policyFilter)
                              .map((art, i) => (
                                <article className="policy-article-card" key={`${art.url}-${i}`}>
                                  <div className="policy-article-meta">
                                    <span className={`policy-cat cat-${art.category}`}>
                                      {art.category.replace('_', ' ').toUpperCase()}
                                    </span>
                                    <span className="policy-domain">{art.domain_tag}</span>
                                    {art.published_date && <small>{art.published_date}</small>}
                                  </div>
                                  <h4>{art.title}</h4>
                                  <p>{art.summary_note}</p>
                                  <div className="policy-article-foot">
                                    <span>{art.source}</span>
                                    <a href={art.url} target="_blank" rel="noopener noreferrer">
                                      Read source <ExternalLink size={12} />
                                    </a>
                                  </div>
                                </article>
                              ))}
                          </div>
                          <small className="policy-caveat">{predictions.policy_research.caveat}</small>
                        </div>
                      )}
                    </div>
                  )}

                  {page === 'AI recommendations' && (
                    <div className="action-content">
                      <div className="action-toolbar">
                        <div className="filter-tabs">
                          {['All', 'HIGH', 'Water', 'Vegetation', 'Air'].map((f) => (
                            <button className={filter === f ? 'active' : ''} key={f} onClick={() => setFilter(f)}>{f}</button>
                          ))}
                        </div>
                      </div>
                      <div className="recommendation-list">
                        {analysis.recommendations
                          .filter((r) => filter === 'All' || r.category === filter || r.priority === filter)
                          .map((r) => (
                            <article className="recommendation" key={r.title}>
                              <div className={`rec-icon ${r.category.toLowerCase()}`}>
                                {r.category === 'Water' ? <Droplets size={16} /> : r.category === 'Air' ? <Wind size={16} /> : <Leaf size={16} />}
                              </div>
                              <div className="rec-body">
                                <div className="rec-meta">
                                  <span>{r.category.toUpperCase()} · {analysis.name.toUpperCase()}</span>
                                  <i className={r.priority === 'HIGH' ? 'rec-high' : 'rec-medium'}>{r.priority} PRIORITY</i>
                                </div>
                                <h3>{r.title}</h3>
                                <p>{r.reason}</p>
                                <div className="rec-detail">
                                  <div><b>Recommended action</b><span>{r.action}</span></div>
                                  <div><b>Expected benefit</b><span>{r.intended_benefit}</span></div>
                                </div>
                              </div>
                            </article>
                          ))}
                      </div>
                    </div>
                  )}

                  {page === 'Alerts' && (
                    <div className="action-content">
                      <div className="alert-list">
                        {analysis.alerts.map((a) => (
                          <article className="alert-row" key={a.title}>
                            <div className={`alert-severity ${a.severity.toLowerCase()}`} />
                            <div className="alert-main">
                              <div className="alert-meta">
                                <span>{a.category.toUpperCase()} SIGNAL</span>
                                <i className={`severity-tag ${a.severity.toLowerCase()}`}>{a.severity}</i>
                                <time>{a.observed_date}</time>
                              </div>
                              <h3>{a.title}</h3>
                              <p>{a.description}</p>
                            </div>
                          </article>
                        ))}
                      </div>
                    </div>
                  )}

                  {page === 'Reports' && (
                    <div className="report-actions">
                      <div>
                        <FileText size={19} />
                        <div>
                          <b>Environmental intelligence PDF dossier ({analysis.name})</b>
                          <small>Publication PDF with satellite AOI stress map, charts, GEE spectral indices, 2020–2026 trends, 2/5/10y forecasts, and peer-reviewed policy research</small>
                        </div>
                      </div>
                      <div className="report-buttons">
                        <button className="button secondary" onClick={() => window.print()}>Print preview</button>
                        <a className="button secondary" href={exportReportUrl(analysis.name, 'txt')} download>
                          TXT brief
                        </a>
                        <a className="button primary" href={exportReportUrl(analysis.name, 'pdf')} download>
                          <Download size={15} />Download PDF report
                        </a>
                      </div>
                    </div>
                  )}
                </>
              ) : (
                <div className="empty-analysis-card">
                  <div>
                    <Satellite size={22} className={loading ? 'spin' : ''} />
                    <div>
                      <h3>
                        {loading
                          ? `Fetching 2020–2026 history from GEE & Open-Meteo for ${activePlace.name}...`
                          : hasSelectedLocation
                            ? `Fetch satellite & internet data for ${activePlace.name}`
                            : 'No location selected yet — detect GPS or search manually'}
                      </h3>
                      <p>
                        {loading
                          ? 'Pulling Sentinel-2, Landsat surface temperature, Sentinel-5P gases, and Open-Meteo historical climate records from the internet.'
                          : 'Once you detect your live location or enter a place manually, PlanetIQ analyzes it via Google Earth Engine and saves it in PostgreSQL + PostGIS.'}
                      </p>
                    </div>
                  </div>
                  {hasSelectedLocation ? (
                    <button className="button primary" onClick={() => void runAnalysis(activePlace, true)} disabled={loading}>
                      <RefreshCw size={14} className={loading ? 'spin' : ''} />
                      {loading ? 'Fetching...' : `Fetch ${activePlace.name}`}
                    </button>
                  ) : (
                    <button className="button primary" onClick={() => requestLiveDetection('gps_once')} disabled={gpsBusy}>
                      <LocateFixed size={14} />
                      {gpsBusy ? 'Locating...' : 'Detect My Location'}
                    </button>
                  )}
                </div>
              )}

              {page === 'Priority rankings' && (
                <div className="compare-panel">
                  <div className="trend-head">
                    <div><h2>Environmental priority rankings (PostgreSQL + PostGIS)</h2><p>Areas ranked from highest environmental stress (lowest score) to healthiest</p></div>
                  </div>
                  {rankings.length === 0 ? (
                    <p className="empty-side-note">Analyze one or more global locations to populate priority rankings in PostGIS.</p>
                  ) : (
                    <div className="compare-table" style={{ marginTop: 12 }}>
                      <div className="compare-row compare-head">
                        <span>RANK & LOCATION</span><b>HEALTH</b><b>WATER / VEG / AIR</b><span>PRIORITY</span>
                      </div>
                      {rankings.map((r) => (
                        <div className="compare-row" key={r.location_id}>
                          <span>#{r.priority_rank} · {r.name} ({r.country || `${r.lat.toFixed(2)}, ${r.lon.toFixed(2)}`})</span>
                          <b>{r.health_score}/100</b>
                          <b>{r.water_score} / {r.vegetation_score} / {r.pollution_score}</b>
                          <button
                            className="button secondary"
                            onClick={() => {
                              openPage('Overview')
                              void runAnalysis({ name: r.name, display_name: r.display_name, lat: r.lat, lon: r.lon })
                            }}
                          >
                            Inspect
                          </button>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {page === 'Compare locations' && (
                <div className="compare-panel">
                  <div className="compare-controls">
                    <label>LOCATION A
                      <select value={compareA} onChange={(e) => setCompareA(e.target.value)}>
                        <option value="">Select analyzed location</option>
                        {rankings.map((r) => <option key={`a-${r.location_id}`} value={r.name}>{r.name}</option>)}
                      </select>
                    </label>
                    <span className="versus">VS</span>
                    <label>LOCATION B
                      <select value={compareB} onChange={(e) => setCompareB(e.target.value)}>
                        <option value="">Select analyzed location</option>
                        {rankings.map((r) => <option key={`b-${r.location_id}`} value={r.name}>{r.name}</option>)}
                      </select>
                    </label>
                    <button className="button primary" onClick={() => void handleCompare()} disabled={!compareA || !compareB}>
                      Compare from PostGIS<ArrowRight size={13} />
                    </button>
                  </div>
                  {comparison && (
                    <div className="compare-score">
                      <div>
                        <small>{comparison.location_a.scores.stress_label.toUpperCase()}</small>
                        <strong>{comparison.location_a.scores.health_score}<span>/100</span></strong>
                        <b>{comparison.location_a.name}</b>
                      </div>
                      <div className="compare-mid">ENVIRONMENTAL<br />PRIORITY INDEX</div>
                      <div>
                        <small>{comparison.location_b.scores.stress_label.toUpperCase()}</small>
                        <strong>{comparison.location_b.scores.health_score}<span>/100</span></strong>
                        <b>{comparison.location_b.name}</b>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          <footer className="footer">
            <span>PLANETIQ <i>·</i> UNDERSTAND OUR PLANET · PREDICT ITS FUTURE · PROTECT ITS ENVIRONMENT</span>
            <span>Global Environmental Monitoring &amp; Insights</span>
          </footer>
        </section>
      </main>

      {livePermissionOpen && (
        <div className="permission-backdrop" role="dialog" aria-modal="true" aria-labelledby="live-perm-title">
          <div className="permission-modal">
            <div className="permission-head">
              <div className="permission-icon"><LocateFixed size={20} /></div>
              <div>
                <div className="panel-kicker">LOCATION &amp; LIVE DETECTION PERMISSION</div>
                <h3 id="live-perm-title">Allow live environmental detection?</h3>
              </div>
              <button className="icon-btn" aria-label="Close permission prompt" onClick={() => setLivePermissionOpen(false)}>
                <X size={16} />
              </button>
            </div>
            <p className="permission-copy">
              PlanetIQ can request your browser&apos;s device GPS location to center the interactive map around you and scan
              live Sentinel-2, Landsat thermal, and Sentinel-5P pollution data, or monitor the manually entered location instead.
            </p>
            <div className="permission-details">
              <div><ShieldCheck size={15} /><span><b>Device GPS (optional):</b> Browser prompt appears only after you allow here.</span></div>
              <div><MapPin size={15} /><span><b>Current manual target:</b> {activePlace.display_name}</span></div>
            </div>
            <div className="permission-actions">
              <button className="button primary" onClick={handleGrantGpsPermission}>
                <LocateFixed size={14} />
                Allow GPS &amp; Start Live Detection
              </button>
              <button className="button secondary" onClick={handleUseEnteredLocationForLive}>
                <Radio size={14} />
                Use Entered Location Only (No GPS)
              </button>
              <button className="button secondary" onClick={handleDenyLivePermission}>
                Enter Location Manually
              </button>
            </div>
          </div>
        </div>
      )}

      {toast && <div className="toast"><Check size={15} />{toast}</div>}
      {searchOpen && <button className="dismiss-layer" aria-label="Close search" onClick={() => setSearchOpen(false)} />}
    </div>
  )
}

export default App
