import { useEffect, useMemo, useRef, useState } from 'react'
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import * as THREE from 'three'

const GLOBE_RADIUS = 0.84
const CLOUD_RADIUS = 0.852

interface PlanetGlobeProps {
  lat?: number
  lon?: number
  showPin?: boolean
}

function latLonToVector3(lat: number, lon: number, radius: number): [number, number, number] {
  const phi = ((lon + 180) * Math.PI) / 180
  const theta = ((90 - lat) * Math.PI) / 180
  const x = -radius * Math.sin(theta) * Math.cos(phi)
  const y = radius * Math.cos(theta)
  const z = radius * Math.sin(theta) * Math.sin(phi)
  return [x, y, z]
}

function CameraAutoFit() {
  const { camera, size } = useThree()
  useEffect(() => {
    const aspect = size.width / Math.max(size.height, 1)
    const targetZ = aspect < 1 ? 3.12 / Math.max(aspect, 0.74) : 3.12
    camera.position.set(0, 0, targetZ)
    camera.updateProjectionMatrix()
  }, [camera, size.width, size.height])
  return null
}

function Starfield() {
  const geometry = useMemo(() => {
    const count = 340
    const positions = new Float32Array(count * 3)
    for (let i = 0; i < count; i++) {
      const r = 4.2 + (i % 17) * 0.16
      const theta = ((i * 137.5) % 360) * (Math.PI / 180)
      const u = ((i * 73) % 200) / 100 - 1
      const sinPhi = Math.sqrt(Math.max(0, 1 - u * u))
      positions[i * 3] = r * sinPhi * Math.cos(theta)
      positions[i * 3 + 1] = r * u
      positions[i * 3 + 2] = -Math.abs(r * sinPhi * Math.sin(theta)) - 0.6
    }
    const geo = new THREE.BufferGeometry()
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3))
    return geo
  }, [])

  useEffect(() => () => geometry.dispose(), [geometry])

  return (
    <points geometry={geometry}>
      <pointsMaterial color="#cfe9ff" size={0.022} sizeAttenuation transparent opacity={0.72} depthWrite={false} />
    </points>
  )
}

function AtmosphereGlow() {
  const innerMaterial = useMemo(
    () =>
      new THREE.ShaderMaterial({
        uniforms: {
          rimColor: { value: new THREE.Color('#7cd4ff') },
        },
        vertexShader: `
          varying vec3 vNormal;
          varying vec3 vViewPos;
          void main() {
            vNormal = normalize(normalMatrix * normal);
            vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
            vViewPos = -mvPos.xyz;
            gl_Position = projectionMatrix * mvPos;
          }
        `,
        fragmentShader: `
          uniform vec3 rimColor;
          varying vec3 vNormal;
          varying vec3 vViewPos;
          void main() {
            float fresnel = pow(1.0 - max(0.0, dot(normalize(vNormal), normalize(vViewPos))), 5.5);
            gl_FragColor = vec4(rimColor, fresnel * 0.16);
          }
        `,
        blending: THREE.AdditiveBlending,
        side: THREE.FrontSide,
        transparent: true,
        depthWrite: false,
      }),
    [],
  )

  useEffect(() => {
    return () => {
      innerMaterial.dispose()
    }
  }, [innerMaterial])

  return (
    <mesh material={innerMaterial}>
      <sphereGeometry args={[GLOBE_RADIUS + 0.004, 64, 64]} />
    </mesh>
  )
}

interface EarthTextures {
  day: THREE.Texture
  normal: THREE.Texture
  specular: THREE.Texture
  clouds: THREE.Texture
}

function PlanetMesh({ lat = 20.0, lon = 77.0, showPin = false }: PlanetGlobeProps) {
  const earthGroup = useRef<THREE.Group>(null)
  const cloudsRef = useRef<THREE.Mesh>(null)
  const draggingRef = useRef(false)
  const lastXRef = useRef(0)
  const [textures, setTextures] = useState<EarthTextures | null>(null)

  useEffect(() => {
    let active = true
    const loader = new THREE.TextureLoader()
    Promise.all([
      loader.loadAsync('/textures/earth_day.jpg'),
      loader.loadAsync('/textures/earth_normal.jpg'),
      loader.loadAsync('/textures/earth_specular.jpg'),
      loader.loadAsync('/textures/earth_clouds.png'),
    ])
      .then(([day, normal, specular, clouds]) => {
        if (!active) {
          day.dispose()
          normal.dispose()
          specular.dispose()
          clouds.dispose()
          return
        }
        day.colorSpace = THREE.SRGBColorSpace
        day.anisotropy = 8
        clouds.colorSpace = THREE.SRGBColorSpace
        setTextures({ day, normal, specular, clouds })
      })
      .catch(() => {
        // Fallback material remains visible if textures fail to load
      })

    return () => {
      active = false
    }
  }, [])

  useEffect(() => {
    return () => {
      if (!textures) return
      textures.day.dispose()
      textures.normal.dispose()
      textures.specular.dispose()
      textures.clouds.dispose()
    }
  }, [textures])

  useFrame((_, delta) => {
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    if (earthGroup.current && !draggingRef.current && !reduced) {
      earthGroup.current.rotation.y += delta * 0.055
    }
    if (cloudsRef.current && !reduced) {
      cloudsRef.current.rotation.y += delta * 0.018
    }
  })

  const pinPos = useMemo(() => latLonToVector3(lat, lon, GLOBE_RADIUS + 0.015), [lat, lon])
  const normalScale = useMemo(() => new THREE.Vector2(0.85, 0.85), [])
  const specularTint = useMemo(() => new THREE.Color('#77b9df'), [])
  const emissiveTint = useMemo(() => new THREE.Color('#091b2a'), [])

  return (
    <group
      rotation={[0.16, 0, 0.14]}
      onPointerDown={(e) => {
        draggingRef.current = true
        lastXRef.current = e.clientX
      }}
      onPointerMove={(e) => {
        if (!draggingRef.current || !earthGroup.current) return
        const dx = e.clientX - lastXRef.current
        lastXRef.current = e.clientX
        earthGroup.current.rotation.y += dx * 0.008
      }}
      onPointerUp={() => {
        draggingRef.current = false
      }}
      onPointerLeave={() => {
        draggingRef.current = false
      }}
    >
      <group ref={earthGroup} rotation={[0, -2.15, 0]}>
        <mesh>
          <sphereGeometry args={[GLOBE_RADIUS, 72, 72]} />
          {textures ? (
            <meshPhongMaterial
              map={textures.day}
              normalMap={textures.normal}
              normalScale={normalScale}
              specularMap={textures.specular}
              specular={specularTint}
              shininess={26}
              emissive={emissiveTint}
              emissiveIntensity={0.28}
            />
          ) : (
            <meshStandardMaterial color="#15475c" roughness={0.65} metalness={0.05} />
          )}
        </mesh>

        {textures && (
          <mesh ref={cloudsRef}>
            <sphereGeometry args={[CLOUD_RADIUS, 64, 64]} />
            <meshStandardMaterial
              map={textures.clouds}
              transparent
              opacity={0.44}
              depthWrite={false}
              roughness={0.95}
            />
          </mesh>
        )}

        {showPin && (
          <mesh position={pinPos}>
            <sphereGeometry args={[0.022, 16, 16]} />
            <meshBasicMaterial color="#68f5af" />
          </mesh>
        )}
      </group>

      <AtmosphereGlow />
    </group>
  )
}

export function PlanetGlobe({ lat = 20.0, lon = 77.0, showPin = false }: PlanetGlobeProps) {
  return (
    <Canvas
      className="earth-canvas"
      camera={{ position: [0, 0, 3.12], fov: 38 }}
      dpr={[1, 2]}
      gl={{ antialias: true, alpha: true }}
    >
      <CameraAutoFit />
      <ambientLight intensity={0.28} color="#9bc7e8" />
      <hemisphereLight args={['#a9dcff', '#06141f', 0.42]} />
      <directionalLight position={[4.5, 2.2, 4.2]} intensity={2.75} color="#fff7eb" />
      <directionalLight position={[-4.0, -1.5, -3.5]} intensity={0.45} color="#3b82b8" />
      <Starfield />
      <PlanetMesh lat={lat} lon={lon} showPin={showPin} />
    </Canvas>
  )
}
