import { useEffect, useRef, useState } from 'react'
import { ExternalLink, LocateFixed, MapPin, Search } from 'lucide-react'
import { reverseLookup, searchGlobal } from '../api'
import type { SearchResult } from '../types'

interface ManualLocationBarProps {
  activePlace: { name: string; display_name: string; lat: number; lon: number }
  busy?: boolean
  focusSignal?: number
  compact?: boolean
  onShowLocation: (place: SearchResult) => void
  onRequestLivePermission?: () => void
}

export function parseManualCoordinates(raw: string): { lat: number; lon: number } | null {
  const match = raw.trim().match(/^(-?\d+(?:\.\d+)?)\s*[,\s]\s*(-?\d+(?:\.\d+)?)$/)
  if (!match) return null
  const lat = Number(match[1])
  const lon = Number(match[2])
  if (!Number.isFinite(lat) || !Number.isFinite(lon)) return null
  if (lat < -90 || lat > 90 || lon < -180 || lon > 180) return null
  return { lat, lon }
}

export function buildGoogleMapsSearchUrl(queryOrCoords: string | { lat: number; lon: number }): string {
  const q =
    typeof queryOrCoords === 'string'
      ? queryOrCoords.trim()
      : `${queryOrCoords.lat.toFixed(6)},${queryOrCoords.lon.toFixed(6)}`
  return `https://www.google.com/maps/search/?api=1&query=${encodeURIComponent(q)}`
}

export function ManualLocationBar({
  activePlace,
  busy = false,
  focusSignal = 0,
  compact = false,
  onShowLocation,
  onRequestLivePermission,
}: ManualLocationBarProps) {
  const [query, setQuery] = useState('')
  const [results, setResults] = useState<SearchResult[]>([])
  const [searching, setSearching] = useState(false)
  const [dropdownOpen, setDropdownOpen] = useState(false)
  const [hint, setHint] = useState('')
  const inputRef = useRef<HTMLInputElement>(null)
  const wrapperRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (focusSignal > 0) {
      inputRef.current?.focus()
    }
  }, [focusSignal])

  useEffect(() => {
    const onDocClick = (e: MouseEvent) => {
      if (wrapperRef.current && !wrapperRef.current.contains(e.target as Node)) {
        setDropdownOpen(false)
      }
    }
    document.addEventListener('mousedown', onDocClick)
    return () => document.removeEventListener('mousedown', onDocClick)
  }, [])

  useEffect(() => {
    const trimmed = query.trim()
    setHint('')
    if (trimmed.length < 2 || parseManualCoordinates(trimmed)) {
      setResults([])
      return
    }
    const timer = window.setTimeout(async () => {
      setSearching(true)
      try {
        const res = await searchGlobal(trimmed)
        setResults(res)
      } catch {
        setResults([])
      } finally {
        setSearching(false)
      }
    }, 280)
    return () => window.clearTimeout(timer)
  }, [query])

  const pickResult = (item: SearchResult) => {
    setDropdownOpen(false)
    setHint('')
    setQuery(item.display_name || item.name)
    onShowLocation(item)
  }

  const handleSubmit = async (e?: React.FormEvent) => {
    e?.preventDefault()
    const trimmed = query.trim()
    if (!trimmed) {
      setHint('Enter a city, street, landmark, or coordinates (lat, lon).')
      inputRef.current?.focus()
      return
    }

    const coords = parseManualCoordinates(trimmed)
    if (coords) {
      setSearching(true)
      setDropdownOpen(false)
      try {
        const resolved = await reverseLookup(coords.lat, coords.lon)
        pickResult(resolved)
      } catch {
        pickResult({
          name: `Area ${coords.lat.toFixed(3)}, ${coords.lon.toFixed(3)}`,
          display_name: `${coords.lat.toFixed(4)}°, ${coords.lon.toFixed(4)}°`,
          lat: coords.lat,
          lon: coords.lon,
          country: '',
          category: 'coordinates',
          boundingbox: [],
        })
      } finally {
        setSearching(false)
      }
      return
    }

    if (results.length > 0) {
      pickResult(results[0])
      return
    }

    setSearching(true)
    try {
      const fetched = await searchGlobal(trimmed)
      setResults(fetched)
      if (fetched.length > 0) {
        pickResult(fetched[0])
      } else {
        setHint('No matching place found. Try a nearby city or use "Open in Google Maps".')
        setDropdownOpen(true)
      }
    } catch {
      setHint('Search failed. Check your connection or try coordinates (lat, lon).')
    } finally {
      setSearching(false)
    }
  }

  const gmapsHref = query.trim().length > 0
    ? buildGoogleMapsSearchUrl(query.trim())
    : buildGoogleMapsSearchUrl({ lat: activePlace.lat, lon: activePlace.lon })

  return (
    <div className={`manual-location-wrap ${compact ? 'compact' : ''}`} ref={wrapperRef}>
      <form className="manual-location-bar" onSubmit={(e) => void handleSubmit(e)}>
        <div className="manual-input-field">
          <MapPin size={15} className="manual-pin" />
          <input
            ref={inputRef}
            value={query}
            onFocus={() => setDropdownOpen(true)}
            onChange={(e) => {
              setQuery(e.target.value)
              setDropdownOpen(true)
            }}
            onKeyDown={(e) => {
              if (e.key === 'Escape') setDropdownOpen(false)
            }}
            placeholder="Enter your location manually (city, street, area, or lat, lon)"
            aria-label="Enter location manually"
          />
          {dropdownOpen && (query.trim().length >= 2 || hint) && (
            <div className="manual-dropdown">
              {searching && <div className="no-results">Searching location...</div>}
              {!searching && parseManualCoordinates(query) && (
                <button type="button" onClick={() => void handleSubmit()}>
                  <MapPin size={14} />
                  <span>Jump to coordinates {query.trim()}</span>
                  <small>LAT, LON</small>
                </button>
              )}
              {!searching && !parseManualCoordinates(query) && results.map((item, idx) => (
                <button type="button" key={`${item.lat}-${item.lon}-${idx}`} onClick={() => pickResult(item)}>
                  <MapPin size={14} />
                  <span>{item.display_name || item.name}</span>
                  <small>{item.country || item.category}</small>
                </button>
              ))}
              {!searching && !parseManualCoordinates(query) && results.length === 0 && query.trim().length >= 2 && (
                <div className="no-results">{hint || 'No places matched yet — press Enter or open in Google Maps'}</div>
              )}
            </div>
          )}
        </div>

        <button className="button primary manual-search-btn" type="submit" disabled={busy || searching}>
          <Search size={14} />
          {searching ? 'Finding...' : 'Search & Show'}
        </button>

        <a
          className="button secondary gmaps-link"
          href={gmapsHref}
          target="_blank"
          rel="noopener noreferrer"
          title="Search and view this location in Google Maps"
        >
          <ExternalLink size={14} />
          Google Maps
        </a>

        {onRequestLivePermission && (
          <button
            className="button secondary"
            type="button"
            onClick={onRequestLivePermission}
            disabled={busy}
            title="Start Live Detection (asks location permission first)"
          >
            <LocateFixed size={14} />
            Live Detect
          </button>
        )}
      </form>
      {hint && <div className="manual-hint">{hint}</div>}
    </div>
  )
}
