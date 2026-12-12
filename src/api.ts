import type {
  AlertItem,
  AnalysisResponse,
  CompareResponse,
  GeoJSONFeatureCollection,
  HealthResponse,
  LiveDetectionResponse,
  PredictionsResponse,
  RankingItem,
  SearchResult,
} from './types'

const API_BASE = ((import.meta as { env?: { VITE_API_URL?: string } }).env?.VITE_API_URL || '').replace(/\/+$/, '')

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const target = url.startsWith('http') ? url : `${API_BASE}${url}`
  const resp = await fetch(target, init)
  if (!resp.ok) {
    let detail = `Request failed (${resp.status})`
    try {
      const body = await resp.json()
      if (typeof body?.detail === 'string') detail = body.detail
    } catch {
      // ignore non-JSON body
    }
    throw new Error(detail)
  }
  return resp.json() as Promise<T>
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/api/health')
}

export function searchGlobal(query: string): Promise<SearchResult[]> {
  return requestJson<SearchResult[]>(`/api/search?q=${encodeURIComponent(query)}`)
}

export function reverseLookup(lat: number, lon: number): Promise<SearchResult> {
  return requestJson<SearchResult>(`/api/reverse?lat=${lat}&lon=${lon}`)
}

export function analyzeLocation(payload: {
  name: string
  display_name?: string
  lat: number
  lon: number
  radius_km?: number
  year?: number
  force_refresh?: boolean
}): Promise<AnalysisResponse> {
  return requestJson<AnalysisResponse>('/api/analyze', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
}

export function fetchZones(stressLevel?: 'red' | 'yellow' | 'green'): Promise<GeoJSONFeatureCollection> {
  const qs = stressLevel ? `?stress_level=${stressLevel}` : ''
  return requestJson<GeoJSONFeatureCollection>(`/api/zones${qs}`)
}

export function fetchRankings(): Promise<RankingItem[]> {
  return requestJson<RankingItem[]>('/api/rankings')
}

export function fetchPredictions(
  locationName: string,
  efforts?: { treeEffort?: number; waterEffort?: number; airEffort?: number },
): Promise<PredictionsResponse> {
  const params = new URLSearchParams({ location_name: locationName })
  if (efforts?.treeEffort != null) params.set('tree_effort', String(efforts.treeEffort))
  if (efforts?.waterEffort != null) params.set('water_effort', String(efforts.waterEffort))
  if (efforts?.airEffort != null) params.set('air_effort', String(efforts.airEffort))
  return requestJson<PredictionsResponse>(`/api/predictions?${params.toString()}`)
}

export function compareLocations(locationA: string, locationB: string): Promise<CompareResponse> {
  return requestJson<CompareResponse>(
    `/api/compare?location_a=${encodeURIComponent(locationA)}&location_b=${encodeURIComponent(locationB)}`,
  )
}

export function exportReportUrl(locationName: string, format: 'pdf' | 'txt' = 'pdf'): string {
  return `${API_BASE}/api/reports/export?location_name=${encodeURIComponent(locationName)}&format=${format}`
}

export function scanLiveDetection(payload: {
  name: string
  lat: number
  lon: number
  radius_km?: number
  window_days?: number
}): Promise<LiveDetectionResponse> {
  return requestJson<LiveDetectionResponse>('/api/live-detection/scan', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
}

export function fetchLiveFeed(limit = 25): Promise<AlertItem[]> {
  return requestJson<AlertItem[]>(`/api/live-detection/feed?limit=${limit}`)
}
