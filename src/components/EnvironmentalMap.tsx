import { useEffect, useRef } from 'react'
import maplibregl, { Map as MLMap } from 'maplibre-gl'
import type { GeoJSONFeatureCollection, ZoneProperties } from '../types'

interface Props {
  center: [number, number]
  layer: string
  opacity: number
  zones: GeoJSONFeatureCollection | null
  selectedZoneName: string | null
  userLocation?: { lat: number; lon: number; accuracy?: number } | null
  showSatellite?: boolean
  satelliteTileUrl?: string
  onSelectZone: (zone: ZoneProperties) => void
  onPickCoordinate: (lat: number, lon: number) => void
}

function buildFillColorExpression(layer: string): maplibregl.ExpressionSpecification {
  if (layer === 'Water coverage') {
    return [
      'interpolate', ['linear'], ['get', 'water_score'],
      25, '#ec6864',
      55, '#e9b958',
      75, '#50bce3',
    ]
  }
  if (layer === 'Vegetation coverage') {
    return [
      'interpolate', ['linear'], ['get', 'vegetation_score'],
      25, '#ec6864',
      55, '#e9b958',
      75, '#3ac789',
    ]
  }
  if (layer === 'Air pollution indicators') {
    return [
      'interpolate', ['linear'], ['get', 'pollution_score'],
      25, '#ec6864',
      55, '#e9b958',
      75, '#3ac789',
    ]
  }
  if (layer === 'Land surface temperature') {
    return [
      'interpolate', ['linear'], ['get', 'lst_c'],
      22, '#3ac789',
      30, '#e9b958',
      36, '#ec6864',
    ]
  }
  return ['match', ['get', 'stress_level'], 'green', '#3ac789', 'yellow', '#e9b958', '#ec6864']
}

function toMapGeoJSON(zones: GeoJSONFeatureCollection | null) {
  if (!zones) return { type: 'FeatureCollection' as const, features: [] }
  return {
    type: 'FeatureCollection' as const,
    features: zones.features.map((f) => ({
      type: 'Feature' as const,
      geometry: f.geometry,
      properties: {
        zone_name: f.properties.zone_name,
        area_sq_km: f.properties.area_sq_km,
        health_score: f.properties.health_score,
        stress_level: f.properties.stress_level,
        stress_label: f.properties.stress_label,
        water_score: f.properties.water_score,
        vegetation_score: f.properties.vegetation_score,
        pollution_score: f.properties.pollution_score,
        lst_c: f.properties.metrics.lst_c,
        raw: JSON.stringify(f.properties),
      },
    })),
  }
}

export function EnvironmentalMap({
  center,
  layer,
  opacity,
  zones,
  selectedZoneName,
  userLocation,
  showSatellite = true,
  satelliteTileUrl = '',
  onSelectZone,
  onPickCoordinate,
}: Props) {
  const el = useRef<HTMLDivElement>(null)
  const mapRef = useRef<MLMap | null>(null)
  const loadedRef = useRef(false)
  const markerRef = useRef<maplibregl.Marker | null>(null)
  const userMarkerRef = useRef<maplibregl.Marker | null>(null)
  const callbacksRef = useRef({ onSelectZone, onPickCoordinate })
  callbacksRef.current = { onSelectZone, onPickCoordinate }

  // Keep latest reactive props in a ref so map `load` always reads fresh data (avoids race if API returns before style loads).
  const latestRef = useRef({
    center,
    layer,
    opacity,
    zones,
    selectedZoneName,
    userLocation,
    showSatellite,
    satelliteTileUrl,
  })
  latestRef.current = {
    center,
    layer,
    opacity,
    zones,
    selectedZoneName,
    userLocation,
    showSatellite,
    satelliteTileUrl,
  }

  const syncZonesAndPaint = (m: MLMap) => {
    if (!loadedRef.current) return
    const snap = latestRef.current
    const src = m.getSource('environment-zones') as maplibregl.GeoJSONSource | undefined
    if (src) {
      src.setData(toMapGeoJSON(snap.zones))
    }
    if (m.getLayer('zone-fill')) {
      m.setPaintProperty('zone-fill', 'fill-color', buildFillColorExpression(snap.layer))
      m.setPaintProperty(
        'zone-fill',
        'fill-opacity',
        Math.max(0.16, Math.min(0.75, (snap.opacity / 100) * 0.62)),
      )
    }
    if (m.getLayer('zone-line')) {
      m.setPaintProperty('zone-line', 'line-width', [
        'case',
        ['==', ['get', 'zone_name'], snap.selectedZoneName ?? ''],
        3.0,
        1.5,
      ])
    }
  }

  const syncSatellite = (m: MLMap) => {
    if (!loadedRef.current || !m.getLayer('zone-fill')) return
    const snap = latestRef.current
    if (m.getLayer('satellite-rgb-layer')) m.removeLayer('satellite-rgb-layer')
    if (m.getSource('satellite-rgb')) m.removeSource('satellite-rgb')
    if (!snap.showSatellite) return

    const tileUrl =
      snap.satelliteTileUrl ||
      'https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2024_3857/default/g/{z}/{y}/{x}.jpg'
    m.addSource('satellite-rgb', {
      type: 'raster',
      tiles: [tileUrl],
      tileSize: 256,
      attribution: 'Sentinel-2 Satellite Imagery (GEE / EOX)',
    })
    m.addLayer(
      {
        id: 'satellite-rgb-layer',
        type: 'raster',
        source: 'satellite-rgb',
        paint: { 'raster-opacity': 0.72 },
      },
      'zone-fill',
    )
  }

  useEffect(() => {
    if (!el.current || mapRef.current) return
    loadedRef.current = false
    const m = new maplibregl.Map({
      container: el.current,
      style: 'https://tiles.openfreemap.org/styles/dark',
      center: latestRef.current.center,
      zoom: 12.2,
      attributionControl: false,
    })
    mapRef.current = m
    m.addControl(new maplibregl.AttributionControl({ compact: true }), 'bottom-right')

    m.on('load', () => {
      loadedRef.current = true
      const snap = latestRef.current
      m.addSource('environment-zones', {
        type: 'geojson',
        data: toMapGeoJSON(snap.zones),
      })
      m.addLayer({
        id: 'zone-fill',
        type: 'fill',
        source: 'environment-zones',
        paint: {
          'fill-color': buildFillColorExpression(snap.layer),
          'fill-opacity': Math.max(0.16, Math.min(0.75, (snap.opacity / 100) * 0.62)),
        },
      })
      m.addLayer({
        id: 'zone-line',
        type: 'line',
        source: 'environment-zones',
        paint: {
          'line-color': ['match', ['get', 'stress_level'], 'green', '#5bddaa', 'yellow', '#f0ce78', '#ff827d'],
          'line-width': ['case', ['==', ['get', 'zone_name'], snap.selectedZoneName ?? ''], 3.0, 1.5],
          'line-opacity': 0.92,
        },
      })

      syncSatellite(m)

      m.on('mouseenter', 'zone-fill', () => {
        m.getCanvas().style.cursor = 'pointer'
      })
      m.on('mouseleave', 'zone-fill', () => {
        m.getCanvas().style.cursor = ''
      })

      m.on('click', (e) => {
        const hits = m.queryRenderedFeatures(e.point, { layers: ['zone-fill'] })
        if (hits.length > 0 && hits[0].properties?.raw) {
          try {
            const parsed = JSON.parse(String(hits[0].properties.raw)) as ZoneProperties
            callbacksRef.current.onSelectZone(parsed)
            return
          } catch {
            // fall through to coordinate pick
          }
        }
        callbacksRef.current.onPickCoordinate(e.lngLat.lat, e.lngLat.lng)
      })
    })

    const observer = new ResizeObserver(() => {
      m.resize()
    })
    observer.observe(el.current)

    return () => {
      loadedRef.current = false
      observer.disconnect()
      markerRef.current?.remove()
      markerRef.current = null
      userMarkerRef.current?.remove()
      userMarkerRef.current = null
      m.remove()
      mapRef.current = null
    }
  }, [])

  useEffect(() => {
    const m = mapRef.current
    if (!m) return
    m.flyTo({ center, zoom: 12.3, duration: 900 })

    const dot = document.createElement('div')
    dot.className = 'map-dot selected'
    markerRef.current?.remove()
    markerRef.current = new maplibregl.Marker({ element: dot, anchor: 'center' })
      .setLngLat(center)
      .addTo(m)
  }, [center[0], center[1]])

  useEffect(() => {
    const m = mapRef.current
    if (!m) return
    userMarkerRef.current?.remove()
    userMarkerRef.current = null
    if (!userLocation) return

    const gpsEl = document.createElement('div')
    gpsEl.className = 'user-gps-dot'
    gpsEl.title = `Your live location (±${Math.round(userLocation.accuracy ?? 0)}m)`
    userMarkerRef.current = new maplibregl.Marker({ element: gpsEl, anchor: 'center' })
      .setLngLat([userLocation.lon, userLocation.lat])
      .addTo(m)
  }, [userLocation?.lat, userLocation?.lon, userLocation?.accuracy])

  useEffect(() => {
    const m = mapRef.current
    if (!m) return
    syncZonesAndPaint(m)
  }, [zones, layer, opacity, selectedZoneName])

  useEffect(() => {
    const m = mapRef.current
    if (!m) return
    syncSatellite(m)
  }, [showSatellite, satelliteTileUrl])

  return <div ref={el} className="map-canvas" />
}
