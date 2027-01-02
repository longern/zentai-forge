import { LineSegments2 } from 'three/addons/lines/webgpu/LineSegments2.js'
import { LineSegmentsGeometry } from 'three/addons/lines/LineSegmentsGeometry.js'
import { texture, uv, varying, vec4, float, colorSpaceToWorking } from 'three/tsl'
import { fabricAt, fabricCutoff, surfaceAttributes } from './surface.ts'
import { mannequinColor } from './atlas.ts'
import type { Mannequin } from './mannequin.ts'
import type { Field } from '../simulation/field'
import { device } from './gpu'
import { bodyBounds, bodySpan, detailBounds } from './framing.ts'
import {
  BufferAttribute,
  BufferGeometry,
  Color,
  SphereGeometry,
  CanvasTexture,
  DataTexture,
  LinearFilter,
  LinearMipmapLinearFilter,
  MeshStandardNodeMaterial,
  DoubleSide,
  Group,
  Mesh,
  OrthographicCamera,
  Scene,
  MeshStandardMaterial,
  MeshBasicMaterial,
  LineSegments,
  LineBasicMaterial,
  Line2NodeMaterial,
  Raycaster,
  Vector2,
  Vector3,
  WebGPURenderer,
  SRGBColorSpace,
  HemisphereLight,
  DirectionalLight,
} from 'three/webgpu'
import type { MeshData } from './mesh.ts'
import { nextCorner, uncovered, type Cut } from '../cut/mapping.ts'
import { type Artwork } from './art.ts'
export const finishes = [
  { name: '深海蓝', color: '#3f69b4' },
  { name: '石墨黑', color: '#373b44' },
  { name: '珍珠白', color: '#eff0f5' },
  { name: '雾紫', color: '#a196ea' },
]
export const initialYaw = -0.24
export type CameraState = { yaw: number; pitch: number; zoom: number; spin: boolean }
// At a UV seam an MSAA sample may be inside a triangle even though the
// pixel centre lies outside its island. Sample within the covered portion
// so an empty gutter cannot discard the edge of the neighbouring cloth.
const clothUV = () => varying(uv()).setInterpolation('perspective', 'centroid')
export class Studio {
  private renderer: WebGPURenderer
  private active = false
  private disposed = false
  private camera = new OrthographicCamera(-1, 1, 1, -1, 0.1, 20)
  private scene = new Scene()
  private pivot = new Group()
  private surface = new MeshStandardNodeMaterial({
    side: DoubleSide,
    metalness: 0.05,
    roughness: 0.52,
  })
  private printed = new MeshStandardNodeMaterial({
    side: DoubleSide,
    metalness: 0.05,
    roughness: 0.55,
  })
  private paperMap?: DataTexture
  private skin = new Mesh(
    new BufferGeometry(),
    new MeshStandardMaterial({ color: mannequinColor, roughness: 0.8 }),
  )
  private body?: Mannequin
  private grid = new BufferGeometry()
  private pin = new Mesh(new SphereGeometry(1, 20, 14), new MeshBasicMaterial({ color: 0xff7620 }))
  private thermal = new MeshBasicMaterial({ side: DoubleSide, vertexColors: true })
  private model = new Mesh<BufferGeometry, MeshBasicMaterial | MeshStandardNodeMaterial>(
    this.grid,
    this.surface,
  )
  private stitches?: LineSegments<BufferGeometry, LineBasicMaterial> | LineSegments2
  private stitchOutline?: LineSegments2

  private height = 1.75
  private design?: Artwork
  private frame = 0
  private w = 1
  private h = 1
  private started = 0
  private span = 1
  private bounds = bodyBounds([], this.height)
  private detail?: {
    line: number[][]
    span: number
    isolate?: boolean
    bounds?: ReturnType<typeof detailBounds>
  }
  private request = 0
  onChange?: () => void
  onDisplay?: (view?: Artwork) => void
  state: CameraState = { yaw: initialYaw, pitch: 0.045, zoom: 1, spin: false }
  constructor(el: HTMLCanvasElement, fail: () => void) {
    // The viewer draws on demand. On WebKit the WebGL fallback can lose
    // the last static frame when the editor sheet moves or a canvas resizes.
    // Retain it there, without claiming the canvas before WebGPU can use it.
    const context =
      device || globalThis.navigator?.gpu
        ? undefined
        : (el.getContext('webgl2', { alpha: true, antialias: true, preserveDrawingBuffer: true }) ??
          undefined)
    this.renderer = new WebGPURenderer({
      canvas: el,
      device,
      alpha: true,
      antialias: true,
      context,
      forceWebGL: !!context,
    })
    this.renderer.setPixelRatio(Math.min(2.25, window.devicePixelRatio || 1))
    this.pin.visible = false
    this.skin.visible = false
    this.pivot.add(this.model, this.skin, this.pin)
    this.scene.add(this.pivot, new HemisphereLight(0xf8faff, 0xc1d1ee, 1.02))
    for (const [x, y, z, power, color] of [
      [-4, 6, 4, 2.05, 0xffffff],
      [4, 2, 1, 1, 0xe2ebff],
      [3, 3, -4, 3.45, 0xdfeeff],
      [-4, 2, -3, 2.7, 0xffffff],
      [0, -2, 3, 0.26, 0xcfe0ff],
    ]) {
      const light = new DirectionalLight(color, power)
      light.position.set(x, y, z)
      this.scene.add(light)
    }
    this.renderer.onDeviceLost = () => {
      if (!this.disposed) fail()
    }
    this.renderer
      .init()
      .then(() => {
        if (this.disposed) {
          this.renderer.dispose()
          return
        }
        this.active = true
        el.dataset.renderer = 'isWebGPUBackend' in this.renderer.backend ? 'WebGPU' : 'WebGL2'
        this.refresh()
      })
      .catch(fail)
    this.camera.position.z = 4
  }
  setSize(w: number, h: number) {
    this.w = Math.max(w, 2)
    this.h = Math.max(h, 2)
    this.renderer.setSize(this.w, this.h, false)
    this.refresh()
  }
  private clearStitches() {
    if (this.stitchOutline) {
      this.model.remove(this.stitchOutline)
      // The two strokes share geometry. Dispose it with the foreground.
      this.stitchOutline.material.dispose()
      this.stitchOutline = undefined
    }
    if (!this.stitches) return
    this.model.remove(this.stitches)
    this.stitches.geometry.dispose()
    this.stitches.material.dispose()
    this.stitches = undefined
  }
  pick(x: number, y: number) {
    const ray = new Raycaster()
    ray.setFromCamera(new Vector2((2 * x) / this.w - 1, 1 - (2 * y) / this.h), this.camera)
    const hits = ray.intersectObject(this.model, false)
    const print = this.design?.readback
    if (this.model.material !== this.printed || !print?.fabric) return hits[0]
    // Three's raycaster ignores alpha and numbers faces in draw order.
    // Keep the first visible fabric hit in front of the skin and map
    // the expanded corner back to the original trial's face.
    const skin =
      this.skin.visible && this.skin.material.visible
        ? ray.intersectObject(this.skin, false)[0]
        : undefined
    for (const hit of hits) {
      if (skin && hit.distance >= skin.distance) break
      if (hit.face && hit.uv && fabricAt(print, hit.uv.x, hit.uv.y))
        return { ...hit, faceIndex: Math.floor(hit.face.a / 3) }
    }
  }
  showMannequin(show: boolean) {
    this.skin.material.visible = show
    this.refresh()
  }
  private setBody(body?: Mannequin) {
    this.skin.position.y = -this.height / 2
    if (this.body === body) return
    this.body = body
    this.skin.visible = !!body
    this.skin.geometry.dispose()
    const geometry = (this.skin.geometry = new BufferGeometry())
    if (!body) return
    geometry.setAttribute('position', new BufferAttribute(body.positions, 3))
    geometry.setAttribute('normal', new BufferAttribute(body.normals, 3))
    geometry.setIndex(new BufferAttribute(body.index, 1))
  }
  setPin(point?: number[]) {
    this.pin.visible = !!point
    if (point)
      this.pin.position.set(point[0] / 100, point[1] / 100 - this.height / 2, point[2] / 100)
    this.refresh()
  }
  // A surface normal can point directly into the adjacent finger or leg.
  // Prefer upright views that have a clear ray from the pin to the camera.
  facePin([x, y, z]: number[]) {
    const yaw = Math.atan2(-x, z),
      pitch = Math.max(-0.8, Math.min(0.8, Math.atan2(y, Math.hypot(x, z))))
    const normal = new Vector3(x, y, z).normalize()
    const origin = this.model.localToWorld(this.pin.position.clone())
    const candidates = []
    for (const a of [yaw, 0, Math.PI, yaw + 0.6, yaw - 0.6, yaw + 1.15, yaw - 1.15]) {
      for (const p of [0.045, pitch, -0.65, 0.65]) {
        const dir = new Vector3(-Math.sin(a) * Math.cos(p), Math.sin(p), Math.cos(a) * Math.cos(p))
        const cos = normal.dot(dir)
        if (cos > 0.1)
          candidates.push({ a, p, dir, score: cos + 0.5 * Math.abs(dir.z) - 0.25 * Math.abs(p) })
      }
    }
    candidates.sort((a, b) => b.score - a.score)
    for (const { a, p, dir } of candidates) {
      const ray = new Raycaster(origin, dir.transformDirection(this.model.matrixWorld), 0.0001)
      if (!ray.intersectObject(this.model, false).length) return this.animate(a, 1, p)
    }
    this.animate(yaw, 1, pitch)
  }
  setGeometry(
    data: MeshData,
    height: number,
    field?: Field,
    art?: Artwork,
    cut?: Cut,
    panel?: number,
    shared?: number[],
    cutBody?: Mannequin,
  ) {
    this.height = height / 100
    this.setBody(cut ? cutBody : art?.body)
    this.bounds = bodyBounds(data.positions, this.height)
    const fabric = art?.readback?.fabric
    const sameChart =
      !!field?.print &&
      !cut &&
      this.grid.getAttribute('uv')?.array === field.print.uv &&
      fabric === this.design?.readback?.fabric
    if (!sameChart) {
      this.grid.dispose()
      this.grid = new BufferGeometry()
    }
    this.clearStitches()
    this.model.material =
      field && !field.print ? this.thermal : art?.readback ? this.printed : this.surface
    const coverage = art?.coverage
    this.surface.vertexColors = !!cut || !!art?.binding
    // Both meshes write to the same depth buffer. Discard at the cloth
    // edge, so the independent skin can occlude the far side of the neck.
    this.surface.alphaTest = cut || art?.body ? fabricCutoff : 0
    let segments = field?.lines?.slice()
    if (cut) {
      // Use face colours in the cut's own partition. The design UV may have
      // entirely different edges and cannot determine which panel was hit.
      const coords = new Float32Array(data.index.length * 3)
      const normals = new Float32Array(coords.length)
      const colors = new Float32Array(data.index.length * 4)
      const active = new Color(0x126cf5),
        rest = new Color(0xd1d8e4)
      for (let i = 0; i < data.index.length; i++) {
        const source = data.index[i] * 3
        for (let j = 0; j < 3; j++) {
          coords[3 * i + j] = data.positions[source + j]
          normals[3 * i + j] = data.normals[source + j]
        }
        const region = cut.piece[Math.floor(i / 3)]
        const color = region === panel ? active : rest
        color.toArray(colors, i * 4)
        colors[i * 4 + 3] = Number(region !== uncovered)
      }
      this.grid.setAttribute('position', new BufferAttribute(coords, 3))
      this.grid.setAttribute('normal', new BufferAttribute(normals, 3))
      this.grid.setAttribute('color', new BufferAttribute(colors, 4))
      if (shared) {
        segments = new Float32Array(shared.length * 3)
        for (let i = 0; i < shared.length; i += 2) {
          for (const j of [0, 1]) {
            const source = 3 * (j ? nextCorner(shared[i]) : shared[i])
            for (let d = 0; d < 3; d++)
              segments[(i + j) * 3 + d] = coords[source + d] + normals[source + d] * 0.0007
          }
        }
      }
    } else if (field) {
      if (sameChart && field.print) {
        // Retain GPU buffers during playback. Translation below always
        // starts from the new unshifted coordinates.
        this.grid.getAttribute('position').array.set(field.positions)
        this.grid.getAttribute('normal').array.set(field.print.normals)
      } else {
        this.grid.setAttribute('position', new BufferAttribute(field.positions.slice(), 3))
        if (field.print) {
          if (!art?.readback) throw Error('缺少本次印花的回读图')
          this.grid.setAttribute('uv', new BufferAttribute(field.print.uv, 2))
          this.grid.setAttribute('normal', new BufferAttribute(field.print.normals.slice(), 3))
          if (fabric) {
            const keep: number[] = []
            for (let f = 0; f < fabric.length; f++)
              if (fabric[f]) keep.push(3 * f, 3 * f + 1, 3 * f + 2)
            this.grid.setIndex(keep)
          }
        } else this.grid.setAttribute('color', new BufferAttribute(field.colors, 3))
      }
    } else if (art?.binding) {
      const { positions, normals, colors } = surfaceAttributes(data, art.binding)
      this.grid.setAttribute('position', new BufferAttribute(positions, 3))
      this.grid.setAttribute('normal', new BufferAttribute(normals, 3))
      this.grid.setAttribute('color', new BufferAttribute(colors, 4))
    } else {
      this.grid.setAttribute('position', new BufferAttribute(data.positions.slice(), 3))
      this.grid.setAttribute('normal', new BufferAttribute(data.normals.slice(), 3))
      this.grid.setAttribute('uv', new BufferAttribute(data.uv, 2))
      const index = coverage
        ? data.index.filter((_, i) => !!coverage[Math.floor(i / 3)])
        : data.index
      this.grid.setIndex(new BufferAttribute(index, 1))
    }
    if (segments && (field?.focus || (field?.print && !cut))) {
      for (let j = 1; j < segments.length; j += 3) segments[j] -= this.height * 0.5
      const geometry = new LineSegmentsGeometry().setPositions(segments)
      const focused = !!field.focus
      const paired = !!field.focus?.paired
      if (paired) {
        // trialField emits two consecutive segments per material edge.
        const shades = [new Color(0x49e2ff), new Color(0xff85c8)]
        const rgb = new Float32Array(segments.length)
        for (let j = 0; j < rgb.length; j += 3) shades[Math.floor(j / 6) % 2].toArray(rgb, j)
        geometry.setColors(rgb)
      }
      this.stitches = new LineSegments2(
        geometry,
        new Line2NodeMaterial({
          color: focused && !paired ? 0xfff46d : 0xffffff,
          linewidth: paired ? 2.6 : focused ? 3.5 : 1.45,
          vertexColors: paired,
        }),
      )
      if (field.locator || !paired) {
        // A slim contrasting edge keeps seams visible over light fabric.
        // Depth testing still hides stitches on the far side of the suit.
        this.stitchOutline = new LineSegments2(
          geometry,
          new Line2NodeMaterial({
            color: 0x182948,
            linewidth: field.locator ? 6.5 : focused ? 5.75 : 2.9,
            depthWrite: false,
          }),
        )
        this.stitchOutline.renderOrder = 1
        this.stitches.renderOrder = 2
        this.model.add(this.stitchOutline)
      }
      this.model.add(this.stitches)
    } else if (segments) {
      const edges = new BufferGeometry()
      edges.setAttribute('position', new BufferAttribute(segments, 3))
      edges.translate(0, -this.height * 0.5, 0)
      this.stitches = new LineSegments(
        edges,
        new LineBasicMaterial({
          color: cut ? 0x00bfae : 0xffffff,
          transparent: true,
          opacity: cut ? 1 : 0.89,
        }),
      )
      this.model.add(this.stitches)
    }
    this.grid.translate(0, -this.height * 0.5, 0)
    this.model.geometry = this.grid
    this.refresh()
  }
  setMaterial(id: number, art?: Artwork) {
    // The field can update on every pointer event. Reusing the same file
    // must not re-upload a multi-megapixel texture or rebuild its mipmaps.
    if (art?.readback && art.readback === this.design?.readback) {
      this.design = art
      this.refresh()
      return
    }
    if (this.design !== art || !art) {
      this.design = art
      this.surface.map?.dispose()
      this.surface.map = null
      this.surface.colorNode = null
      this.surface.color.set(art || this.surface.vertexColors ? '#ffffff' : finishes[id].color)
      this.paperMap?.dispose()
      this.paperMap = undefined
      this.printed.colorNode = null
      if (art?.readback) {
        const { width, height, rgba, fabric } = art.readback
        const map = new DataTexture(rgba, width, height)
        map.magFilter = LinearFilter
        map.minFilter = LinearMipmapLinearFilter
        map.generateMipmaps = true
        map.anisotropy = 4
        map.needsUpdate = true
        this.paperMap = map
        // Divide AFTER filtering so the sheet outside the printed piece
        // contributes neither colour nor weight at any viewing distance.
        const texel = texture(map, clothUV())
        this.printed.alphaTest = fabric ? fabricCutoff : 0
        this.printed.colorNode = colorSpaceToWorking(
          vec4(texel.rgb.div(texel.a.max(1 / 255)), fabric ? texel.level(float(0)).a : float(1)),
          SRGBColorSpace,
        )
        this.printed.needsUpdate = true
      } else if (art && !art.binding) {
        const map = new CanvasTexture(art.canvas)
        map.flipY = false
        map.colorSpace = SRGBColorSpace
        map.anisotropy = 4
        this.surface.map = map
        const texel = texture(map, clothUV())
        this.surface.colorNode = art.body ? vec4(texel.rgb, texel.level(float(0)).a) : texel
      }
      this.surface.needsUpdate = true
      this.surface.roughness = id === 1 && !art ? 0.49 : 0.55
    }
    this.refresh()
  }
  frameBoundary(
    mesh: MeshData,
    edges?: number[],
    focus?: Float32Array,
    isolate = false,
    span = 12,
  ) {
    if (focus?.length) {
      const line = Array.from({ length: focus.length / 3 }, (_, i) => [
        focus[3 * i] * 100,
        focus[3 * i + 1] * 100,
        focus[3 * i + 2] * 100,
      ])
      this.detail = { line, bounds: detailBounds(line), span, isolate }
    } else if (!edges) this.detail = undefined
    else {
      const line = edges.map((corner) => {
        const start = 3 * mesh.index[corner]
        return Array.from(mesh.positions.subarray(start, start + 3), (m) => m * 100)
      })
      this.detail = line.length ? { line, bounds: detailBounds(line), span: 32 } : undefined
    }
    this.refresh()
  }
  // Frame a measurement in a separate, fixed orthographic view. The drawing
  // uses the same surface and landmarks as the exported model.
  frameGuide(line: number[][], span: number, yaw: number, pitch: number) {
    this.detail = { line, span }
    this.state = { yaw, pitch, zoom: 1, spin: false }
    this.refresh()
  }
  private render() {
    if (!this.active || this.disposed) return
    const { yaw, pitch, zoom } = this.state
    const height = this.height
    this.span = bodySpan(this.bounds, this.w, this.h, zoom)
    this.pivot.rotation.set(pitch, yaw, 0, 'XYZ')
    this.camera.near = 0.1
    this.camera.far = 20
    let cx = 0,
      cy = 0
    if (this.detail) {
      const { line, span, bounds, isolate } = this.detail
      const rotate = ([x, y, z]: number[]) =>
        new Vector3(x / 100, y / 100 - height / 2, z / 100).applyEuler(this.pivot.rotation)
      if (bounds) {
        const center = rotate(bounds.center)
        cx = center.x
        cy = center.y
        this.span =
          Math.max(span, bounds.diameter * 1.22 * Math.max(1, this.h / this.w)) / (100 * zoom)
        // Keep the torso out of a sole close-up without changing its scale.
        if (isolate) {
          let near = Infinity,
            far = -Infinity
          for (const point of line) {
            const depth = this.camera.position.z - rotate(point).z
            near = Math.min(near, depth)
            far = Math.max(far, depth)
          }
          this.camera.near = Math.max(0.1, near - 0.055)
          this.camera.far = far + 0.055
        }
      } else {
        // Only the fixed, non-interactive measurement illustration can use
        // the projected width. This keeps long dimensions legible.
        const points = line.map(rotate)
        const xs = points.map((p) => p.x),
          ys = points.map((p) => p.y)
        cx = (Math.min(...xs) + Math.max(...xs)) / 2
        cy = (Math.min(...ys) + Math.max(...ys)) / 2
        this.span =
          Math.max(
            span / 100,
            (Math.max(...ys) - Math.min(...ys)) * 1.32,
            ((Math.max(...xs) - Math.min(...xs)) * 1.55 * this.h) / this.w,
          ) / zoom
      }
    }
    if (this.pin.visible) this.pin.scale.setScalar(Math.min(0.027, (this.span * 6) / this.h))
    const a = (this.span * this.w) / this.h / 2
    Object.assign(this.camera, {
      top: this.span / 2 + cy,
      bottom: -this.span / 2 + cy,
      left: cx - a,
      right: cx + a,
    })
    this.camera.updateProjectionMatrix()
    this.renderer.render(this.scene, this.camera)
    this.onDisplay?.(this.design)
    this.onChange?.()
  }
  project(point: number[]) {
    const [x, y, z] = point
    const v = new Vector3(x / 100, y / 100 - this.height / 2, z / 100)
      .applyMatrix4(this.pivot.matrixWorld)
      .project(this.camera)
    return [(v.x + 1) * this.w * 0.5, (1 - v.y) * this.h * 0.5, v.z]
  }
  refresh() {
    if (this.frame) return
    this.frame = requestAnimationFrame((t) => {
      this.frame = 0
      if (this.state.spin) {
        this.state.yaw += Math.min(40, t - this.started) * 0.00062
        this.started = t
        this.refresh()
      }
      this.render()
    })
  }
  stop() {
    cancelAnimationFrame(this.request)
    this.state.spin = false
  }
  animate(yaw: number, zoom = 1, pitch = 0.045) {
    this.stop()
    const from = { ...this.state },
      delta = Math.atan2(Math.sin(yaw - from.yaw), Math.cos(yaw - from.yaw))
    const start = performance.now(),
      duration = matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : 480
    const move = (t: number) => {
      const x = duration ? Math.min(1, (t - start) / duration) : 1
      const s = 1 - (1 - x) ** 4
      this.state = {
        yaw: from.yaw + delta * s,
        pitch: from.pitch + (pitch - from.pitch) * s,
        zoom: from.zoom + (zoom - from.zoom) * s,
        spin: false,
      }
      this.refresh()
      if (x < 1) this.request = requestAnimationFrame(move)
    }
    this.request = requestAnimationFrame(move)
  }
  destroy() {
    this.stop()
    cancelAnimationFrame(this.frame)
    this.grid.dispose()
    this.disposed = true
    this.surface.map?.dispose()
    this.surface.dispose()
    this.paperMap?.dispose()
    this.printed.dispose()
    this.clearStitches()
    this.pin.geometry.dispose()
    this.pin.material.dispose()
    this.thermal.dispose()
    this.skin.geometry.dispose()
    this.skin.material.dispose()
    if (this.active) this.renderer.dispose()
  }
}
