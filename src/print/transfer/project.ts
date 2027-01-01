import type { MeshData } from '../../engine/mesh.ts'
import type { SurfaceBinding } from '../../engine/surface.ts'
import regions from '../../engine/regions.json' with { type: 'json' }
import type { Block } from '../../simulation/sewn/template.ts'
import type { Source, InkMesh } from '../plan.ts'
import { bary } from '../proof.ts'
import { type Chart, intersectCharts } from './common.ts'
import { distortion } from './distortion.ts'
import { pigment, materialUV } from './pigment.ts'
import { stitchSamples } from './stitches.ts'
import type { Blank } from './template.ts'

class Triangles {
  count = 0
  vertices: Float32Array
  parents: Uint32Array
  panels: Uint8Array
  constructor(n: number) {
    this.vertices = new Float32Array(18 * n)
    this.parents = new Uint32Array(n)
    this.panels = new Uint8Array(n)
  }
  reserve(n: number) {
    if (n <= this.panels.length) return
    const capacity = Math.max(n, Math.ceil(this.panels.length * 1.25))
    const data = new Float32Array(18 * capacity),
      parents = new Uint32Array(capacity),
      panels = new Uint8Array(capacity)
    data.set(this.vertices)
    parents.set(this.parents)
    panels.set(this.panels)
    this.vertices = data
    this.parents = parents
    this.panels = panels
  }
  face(parent: number, panel: number, w: Float64Array, a: number, b: number, c: number) {
    this.reserve(this.count + 1)
    this.parents[this.count] = parent
    this.panels[this.count] = panel
    const i = 18 * this.count++
    for (let j = 0; j < 6; j++) {
      this.vertices[i + j] = w[a + j]
      this.vertices[i + 6 + j] = w[b + j]
      this.vertices[i + 12 + j] = w[c + j]
    }
  }
}

// Extrude the limiting colour of each cut half-edge into its allowance.
// Where two offsets meet, their distance to these source segments decides
// which border owns each sample. The cutting outline clips the outside.
function margin(b: Block, net: Float32Array, radius: number, out: Triangles, borders: number[]) {
  const n = b.paperNodes
  const edges = new Set<number>()
  const t = b.triangles
  for (let i = 0; i < t.length; i++) {
    const a = t[i],
      c = t[i % 3 === 2 ? i - 2 : i + 1]
    if (!edges.delete(c * n + a)) edges.add(a * n + c)
  }
  const next = new Int32Array(n).fill(-1)
  for (const k of edges) next[Math.floor(k / n)] = k % n
  const coords = new Float64Array(24)
  const angle = (a: number, c: number) =>
    Math.atan2((net[c * 2 + 1] - net[a * 2 + 1]) * 1600, (net[c * 2] - net[a * 2]) * 1200) +
    Math.PI / 2
  const move = (dst: number, src: number, alpha: number) => {
    coords[dst] = coords[src] + (Math.cos(alpha) * radius) / 1200
    coords[dst + 1] = coords[src + 1] + (Math.sin(alpha) * radius) / 1600
    for (let j = 2; j < 6; j++) coords[dst + j] = coords[src + j]
  }
  const at = (p: Float64Array, j: number, k: number) =>
    k === 0 ? 1 - p[j + 2] - p[j + 3] : p[j + 1 + k]
  return (
    p: Float64Array,
    tri: Float64Array,
    f: number,
    g: number,
    j: number,
    k: number,
    panel: number,
  ) => {
    for (let e = 0; e < 3; e++) {
      const a = t[g * 3 + e],
        c = t[g * 3 + ((e + 1) % 3)]
      if (next[a] !== c) continue
      const opp = (e + 2) % 3
      if (Math.abs(at(p, j * 4, opp)) > 1e-13 || Math.abs(at(p, k * 4, opp)) > 1e-13) continue
      const start = angle(a, c)
      for (let d = 0; d < 6; d++) {
        coords[d] = tri[j * 6 + d]
        coords[6 + d] = tri[k * 6 + d]
      }
      move(12, 0, start)
      move(18, 6, start)
      out.face(f, panel, coords, 0, 6, 12)
      out.face(f, panel, coords, 12, 6, 18)
      for (let i = 0; i < 2; i++) borders.push(coords[0], coords[1], coords[6], coords[7])
      if (at(p, k * 4, (e + 1) % 3) === 1) {
        const end = angle(c, next[c])
        const delta = Math.atan2(Math.sin(end - start), Math.cos(end - start))
        if (delta < 0) {
          const steps = Math.ceil((-delta * 6) / Math.PI)
          for (let s = 1; s <= steps; s++) {
            move(12, 6, start + (delta * s) / steps)
            out.face(f, panel, coords, 6, 18, 12)
            borders.push(coords[6], coords[7], coords[6], coords[7])
            for (let d = 0; d < 6; d++) coords[18 + d] = coords[12 + d]
          }
        }
      }
    }
  }
}

export function project(
  mesh: MeshData,
  block: Block,
  blank: Blank,
  source: Source,
  binding: SurfaceBinding | undefined,
  body: Chart,
  cloth: Chart,
  cm: number,
) {
  const { index: t, uv, positions } = mesh,
    { triangles: h, panels, panel: owners, sewn } = block
  const { net, settled } = blank
  if (net.length !== block.paperNodes * 2 || settled.length !== 4 * block.sewnNodes)
    throw Error('布料位置不完整。')
  const names = Object.keys(regions),
    ids = panels.map((p) => names.indexOf(p) + 1)
  if (ids.includes(0)) throw Error('转印裁片与模板不同。')
  const clothIndices = cloth.detail?.chart.index.length ?? h.length
  const surface = new Triangles((5 * (t.length + clothIndices)) / 3),
    edge = new Triangles(24000)
  const borders: number[] = []
  const collar = margin(block, net, ((blank.allowance * 1.06 + 1) * 120) / cm, edge, borders)
  const corners = new Float64Array(6 * 6)
  const probes = new Float64Array((t.length / 3) * bary.length * 2).fill(NaN)
  const distances = new Float64Array(probes.length / 2)
  const panelAt = new Uint8Array(distances.length)
  const coverage = new Float64Array(names.length)
  const stretched = new Float64Array(names.length)
  const total = new Float64Array(t.length / 3)
  const ratio = new Float32Array(total.length)
  const transfer = pigment(source, binding, t.length / 3)
  const worn = distortion(
    { index: t, points: positions, stride: 3, mmPerUnit: 1000 },
    { index: sewn, points: settled, stride: 4, mmPerUnit: 1 },
  )
  // Neither the source nor its UV layout participates in registration.
  const stats = intersectCharts(body, cloth, (f, g, p, n) => {
    worn.visit(f, g, p, n)
    const owner = ids[owners[g]]
    const a = 3 * f,
      b = 3 * g
    for (let j = 0; j < n; j++) {
      const x = p[4 * j],
        y = p[4 * j + 1],
        l = p[4 * j + 2],
        m = p[4 * j + 3],
        k = 6 * j
      for (let d = 0; d < 2; d++) {
        corners[k + d] =
          (1 - l - m) * net[2 * h[b] + d] + l * net[2 * h[b + 1] + d] + m * net[2 * h[b + 2] + d]
        corners[k + 4 + d] =
          (1 - x - y) * uv[2 * t[a] + d] + x * uv[2 * t[a + 1] + d] + y * uv[2 * t[a + 2] + d]
      }
      corners[k + 2] = x
      corners[k + 3] = y
    }
    for (let j = 0; j < n; j++) collar(p, corners, f, g, j, (j + 1) % n, owner)
    for (let j = 2; j < n; j++) {
      const u = 4 * j - 4,
        v = 4 * j,
        r = 6 * j - 6,
        s = 6 * j
      surface.face(f, owner, corners, 0, r, s)
      const dx = p[u] - p[0],
        dy = p[u + 1] - p[1],
        ex = p[v] - p[0],
        ey = p[v + 1] - p[1]
      const det = dx * ey - ex * dy
      // Full-area distortions compare the actual cut against the design.
      // Compose the map in the original parent's local basis.
      const px = (corners[r] - corners[0]) * 1200,
        py = (corners[r + 1] - corners[1]) * 1600
      const qx = (corners[s] - corners[0]) * 1200,
        qy = (corners[s + 1] - corners[1]) * 1600
      const ax = (px * ey - qx * dy) / det,
        ay = (py * ey - qy * dy) / det
      const bx = (qx * dx - px * ex) / det,
        by = (qy * dx - py * ex) / det
      let aa = 0,
        ab = 0,
        bb = 0
      for (let d = 0; d < 3; d++) {
        const p0 = positions[3 * t[a] + d],
          p1 = positions[3 * t[a + 1] + d] - p0,
          p2 = positions[3 * t[a + 2] + d] - p0
        aa += p1 * p1
        ab += p1 * p2
        bb += p2 * p2
      }
      const sum = (ax * ax + ay * ay) * bb + (bx * bx + by * by) * aa - 2 * (ax * bx + ay * by) * ab
      const twiceArea = Math.sqrt(Math.max(0, aa * bb - ab * ab))
      const tr = sum / (twiceArea * Math.abs(ax * by - bx * ay))
      coverage[owner - 1] += twiceArea * det
      if (tr > 2.5) {
        total[f] += det
        stretched[owner - 1] += twiceArea * det
      }
      ratio[f] += det * 0.5 * (tr + Math.sqrt(Math.max(0, tr * tr - 4)))
      // Independently address each original GLB proof point on the
      // production net. These are never inferred from raster colours.
      for (let i = 0; i < bary.length; i++) {
        const o = f * bary.length + i
        if (!Number.isNaN(probes[2 * o])) continue
        const x = bary[i][0],
          y = bary[i][1]
        const m = ((x - p[0]) * ey - (y - p[1]) * ex) / det
        const l = ((y - p[1]) * dx - (x - p[0]) * dy) / det
        if (Math.min(m, l, 1 - m - l) < -1e-10) continue
        const xx = p[2] * (1 - m - l) + p[u + 2] * m + p[v + 2] * l
        const yy = p[3] * (1 - m - l) + p[u + 3] * m + p[v + 3] * l
        for (let d = 0; d < 2; d++)
          probes[o * 2 + d] = corners[d] * (1 - m - l) + corners[r + d] * m + corners[s + d] * l
        let err = 0
        for (let d = 0; d < 3; d++) {
          const P =
            (1 - x - y) * positions[3 * t[a] + d] +
            x * positions[3 * t[a + 1] + d] +
            y * positions[3 * t[a + 2] + d]
          const Q =
            (1 - xx - yy) * settled[4 * sewn[b] + d] +
            xx * settled[4 * sewn[b + 1] + d] +
            yy * settled[4 * sewn[b + 2] + d]
          err += (P * 1000 - Q) ** 2
        }
        distances[o] = Math.sqrt(err)
        panelAt[o] = owner
      }
    }
  })
  if (
    !probes.every((x) => x > 0 && x < 1) ||
    !ratio.every(Number.isFinite) ||
    !coverage.every((x) => x > 0) ||
    panelAt.includes(0)
  )
    throw Error('部分设计没有对应的纸面位置。')
  const count = surface.count + edge.count
  surface.reserve(count)
  surface.vertices.set(edge.vertices.subarray(0, 18 * edge.count), 18 * surface.count)
  surface.parents.set(edge.parents.subarray(0, edge.count), surface.count)
  surface.panels.set(edge.panels.subarray(0, edge.count), surface.count)
  const model: InkMesh = {
    vertices: surface.vertices.subarray(0, 18 * count),
    panels: surface.panels.subarray(0, count),
    groups: [
      { start: surface.count * 3, count: edge.count * 3 },
      { start: 0, count: surface.count * 3 },
    ],
    transfer: {
      ...transfer,
      parents: surface.parents.subarray(0, count),
      borders: Float32Array.from(borders),
    },
    textures: [],
  }
  materialUV(model.vertices, model.transfer!)
  distances.sort()
  const deformation = stretched.map((value, i) => value / coverage[i])
  return {
    model,
    charts: { body, cloth },
    probes,
    panelAt,
    stitches: stitchSamples(block, blank),
    deformation,
    ratio,
    total,
    registration: {
      ...stats,
      worn: worn.result(),
      addedVertices: cloth.detail ? (cloth.detail.chart.nodes.length - cloth.nodes.length) / 3 : 0,
      median: distances[distances.length >> 1],
      p95: distances[Math.floor(0.95 * distances.length)],
      max: distances.at(-1)!,
    },
  }
}
export type Projection = ReturnType<typeof project>
