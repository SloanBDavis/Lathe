import { useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { api } from '../api'
import {
  buildSelectionContext,
  getEdgeSegmentRange,
  getFaceTriangleRange,
  resolveEdgeAtSegment,
  resolveFaceAtTriangle,
} from '../lib/pickMap'
import type { PickMapBody, SelectionContext } from '../types'

const views = {
  Iso: [1, -1, 1],
  Front: [0, -1, 0],
  Top: [0, 0, 1],
  Right: [1, 0, 0],
}
type View = keyof typeof views
type Part = { body: PickMapBody; mesh: THREE.Mesh; edges: THREE.LineSegments }

function dispose(root: THREE.Object3D) {
  root.traverse((object) => {
    if (object instanceof THREE.Mesh || object instanceof THREE.LineSegments) {
      object.geometry.dispose()
      const materials = Array.isArray(object.material) ? object.material : [object.material]
      materials.forEach((material) => material.dispose())
    }
  })
  root.removeFromParent()
}

class Viewport {
  private renderer: THREE.WebGLRenderer
  private scene = new THREE.Scene()
  private camera = new THREE.OrthographicCamera()
  private controls: OrbitControls
  private observer: ResizeObserver
  private bounds = new THREE.Box3()
  private extent = 1
  private parts: Part[] = []
  private highlight?: THREE.Mesh | THREE.LineSegments
  private model?: THREE.Group
  private plane = new THREE.Plane(new THREE.Vector3(0, 0, -1))

  constructor(private canvas: HTMLCanvasElement) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true })
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2))
    this.camera.up.set(0, 0, 1)
    this.camera.position.set(1, -1, 1)
    this.controls = new OrbitControls(this.camera, canvas)
    this.controls.addEventListener('change', this.draw)
    const key = new THREE.DirectionalLight(0xfff6e6, 2.1)
    key.position.set(4, -6, 8)
    const rim = new THREE.DirectionalLight(0xd1e6ff, 1.6)
    rim.position.set(-5, 4, 2)
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0xb3c1d7, 1.65), key, rim)
    this.observer = new ResizeObserver(this.resize)
    this.observer.observe(canvas)
  }

  private draw = () => this.renderer.render(this.scene, this.camera)

  private resize = () => {
    const { clientWidth: width, clientHeight: height } = this.canvas
    if (!width || !height) return
    this.renderer.setSize(width, height, false)
    const scale = this.extent / Math.min(width, height)
    this.camera.left = -width * scale
    this.camera.right = width * scale
    this.camera.top = height * scale
    this.camera.bottom = -height * scale
    this.camera.updateProjectionMatrix()
    this.draw()
  }

  preset(view: View) {
    const center = this.bounds.getCenter(new THREE.Vector3())
    const direction = new THREE.Vector3().fromArray(views[view]).normalize()
    this.controls.target.copy(center)
    this.camera.position.copy(center).addScaledVector(direction, this.extent * 4)
    this.camera.zoom = 1
    this.controls.update()
    this.resize()
  }

  async load(hash: string, signal: AbortSignal) {
    this.clear()
    if (!hash) return
    const { binary, map } = await api.model(hash, signal)
    const { scene } = await new GLTFLoader().parseAsync(binary, '')
    if (signal.aborted) {
      dispose(scene)
      return
    }
    try {
      // T004 emits one untransformed, indexed mesh per scene node in mesh order.
      this.parts = map.bodies.map((body) => {
        const mesh = scene.children[body.mesh_index]
        if (!(mesh instanceof THREE.Mesh)) throw new Error('Missing mesh for ' + body.name)
        Object.assign(mesh.material, {
          side: THREE.DoubleSide,
          polygonOffset: true,
          polygonOffsetFactor: 1,
          polygonOffsetUnits: 1,
        })
        const geometry = new THREE.BufferGeometry()
        geometry.setAttribute('position', new THREE.Float32BufferAttribute(body.edge_positions, 3))
        const edges = new THREE.LineSegments(
          geometry,
          new THREE.LineBasicMaterial({ color: 0x243347 }),
        )
        mesh.add(edges)
        return { mesh, edges, body }
      })
    } catch (error) {
      dispose(scene)
      throw error
    }
    this.model = scene
    this.scene.add(scene)
    const previous = this.bounds.clone()
    this.bounds.setFromObject(scene)
    const size = this.bounds.getSize(new THREE.Vector3()).length() || 1
    if (!previous.intersectsBox(this.bounds) || size > this.extent * 2 || size < this.extent / 4) {
      this.extent = size * 0.59
      this.camera.near = this.extent / 100
      this.camera.far = this.extent * 12
      this.preset('Iso')
    }
    this.draw()
  }

  section(percent: number) {
    const { min, max } = this.bounds
    this.plane.constant = THREE.MathUtils.lerp(min.z, max.z, percent / 100)
    this.renderer.clippingPlanes = percent < 100 && !this.bounds.isEmpty() ? [this.plane] : []
    this.draw()
  }

  select(selection: SelectionContext | null) {
    if (this.highlight) dispose(this.highlight)
    this.highlight = undefined
    const part = this.parts.find((p) => p.body.name === selection?.body)
    if (selection && part) {
      const { body, mesh, edges } = part
      const face = selection.kind === 'face'
      const entity = (face ? body.faces : body.edges).find((e) => e.id === selection.entity_id)
      const range = (face ? getFaceTriangleRange : getEdgeSegmentRange)(body, selection.entity_id)
      if (range && entity?.signature === selection.face_signature) {
        const source = face ? mesh.geometry : edges.geometry
        const geometry = new THREE.BufferGeometry()
        // Own only the picked vertices so disposing an overlay cannot release
        // buffers still in use by the underlying GLB or edge list.
        const stride = face ? 3 : 2
        const positions = source.getAttribute('position')
        const selected = new THREE.BufferAttribute(new Float32Array(range[1] * stride * 3), 3)
        for (let i = 0; i < selected.count; i++) {
          const offset = range[0] * stride + i
          const vertex = source.index?.getX(offset) ?? offset
          selected.setXYZ(i, positions.getX(vertex), positions.getY(vertex), positions.getZ(vertex))
        }
        geometry.setAttribute('position', selected)
        this.highlight = face
          ? new THREE.Mesh(
              geometry,
              new THREE.MeshBasicMaterial({
                color: 0xffa43a,
                transparent: true,
                opacity: 0.75,
                side: THREE.DoubleSide,
              }),
            )
          : new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({ color: 0xff6200 }))
        this.highlight.renderOrder = 2
        mesh.add(this.highlight)
      }
    }
    this.draw()
  }

  pick(x: number, y: number) {
    const rect = this.canvas.getBoundingClientRect()
    const pointer = new THREE.Vector2(
      (2 * (x - rect.left)) / rect.width - 1,
      1 - (2 * (y - rect.top)) / rect.height,
    )
    const ray = new THREE.Raycaster()
    ray.setFromCamera(pointer, this.camera)
    const pixel = (this.camera.top - this.camera.bottom) / this.camera.zoom / rect.height
    ray.params.Line.threshold = 4 * pixel
    const visible = (hit: THREE.Intersection) =>
      this.renderer.clippingPlanes.every((plane) => plane.distanceToPoint(hit.point) >= 0)
    const meshes = this.parts.map((p) => p.mesh)
    const face = ray.intersectObjects(meshes, false).find(visible)
    // Snap within four screen pixels, testing occlusion at the segment itself.
    for (const hit of ray.intersectObjects(
      this.parts.map((p) => p.edges),
      false,
    )) {
      if (!visible(hit) || hit.index == null) continue
      const projected = hit.point.clone().project(this.camera)
      ray.setFromCamera(new THREE.Vector2(projected.x, projected.y), this.camera)
      const blocker = ray.intersectObjects(meshes, false).find(visible)
      if (blocker && blocker.distance + pixel * 0.1 < hit.distance) continue
      const { body } = this.parts.find((p) => p.edges === hit.object)!
      // LineSegments.index points at the first vertex of the pair.
      const edge = resolveEdgeAtSegment(body, hit.index / 2)
      if (edge) return buildSelectionContext(body, edge, hit.point.toArray())
    }
    if (face && face.faceIndex != null) {
      const { body } = this.parts.find((p) => p.mesh === face.object)!
      const entity = resolveFaceAtTriangle(body, face.faceIndex)
      if (entity) return buildSelectionContext(body, entity, face.point.toArray())
    }
    return null
  }

  private clear() {
    if (this.model) dispose(this.model)
    this.model = this.highlight = undefined
    this.parts = []
    this.draw()
  }

  destroy() {
    this.observer.disconnect()
    this.controls.dispose()
    this.clear()
    this.renderer.dispose()
  }
}

interface Props {
  hash: string
  selection: SelectionContext | null
  onSelect: (selection: SelectionContext) => void
}

export default function Viewport3D({ hash, selection, onSelect }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const viewer = useRef<Viewport | null>(null)
  const start = useRef<THREE.Vector2 | null>(null)
  const [section, setSection] = useState(100)
  const [status, setStatus] = useState('')

  useEffect(() => {
    try {
      viewer.current = new Viewport(canvas.current!)
    } catch {
      setStatus('WebGL 2 is unavailable. Enable hardware acceleration to view geometry.')
      return
    }
    return () => viewer.current?.destroy()
  }, [])

  useEffect(() => {
    if (!viewer.current) return
    const controller = new AbortController()
    setStatus(hash ? 'Loading geometry…' : 'Waiting for model geometry')
    viewer.current
      .load(hash, controller.signal)
      .then(() => {
        if (!controller.signal.aborted && hash) setStatus('')
      })
      .catch((error) => {
        if (!controller.signal.aborted) setStatus(String(error))
      })
    return () => controller.abort()
  }, [hash])

  useEffect(() => {
    if (!status) viewer.current?.section(section)
  }, [section, status])
  useEffect(() => {
    if (!status) viewer.current?.select(selection)
  }, [selection, status])

  return (
    <main>
      <canvas
        ref={canvas}
        aria-label="3D model"
        onPointerDown={(event) => {
          start.current =
            event.button === 0 && event.isPrimary
              ? new THREE.Vector2(event.clientX, event.clientY)
              : null
        }}
        onPointerMove={(event) => {
          if (
            start.current &&
            start.current.distanceTo(new THREE.Vector2(event.clientX, event.clientY)) >= 4
          ) {
            start.current = null
          }
        }}
        onPointerCancel={() => {
          start.current = null
        }}
        onPointerUp={({ clientX, clientY }) => {
          if (start.current && start.current.distanceTo(new THREE.Vector2(clientX, clientY)) < 4) {
            const hit = viewer.current?.pick(clientX, clientY)
            if (hit) onSelect(hit)
          }
          start.current = null
        }}
      />
      <nav aria-label="Camera presets">
        {(Object.keys(views) as View[]).map((view) => (
          <button key={view} onClick={() => viewer.current?.preset(view)}>
            {view}
          </button>
        ))}
      </nav>
      {status && (
        <p className="overlay" role="status">
          {status}
        </p>
      )}
      <footer>
        <label>
          Section Z
          <input
            type="range"
            value={section}
            onChange={(e) => setSection(e.target.valueAsNumber)}
          />
          <output>{section === 100 ? 'Off' : section + '%'}</output>
        </label>
        <small>Drag to orbit · Right-drag to pan · Scroll to zoom</small>
      </footer>
    </main>
  )
}
