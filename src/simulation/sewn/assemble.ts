import { hinges } from './curvature.ts'
import { bendingRigidityMicroNm, materialSupport } from './criteria.ts'
import { Vector3 } from 'three'
import { fabrics, type Fabric } from '../stitch.ts'
import { packLinks, type Stepper } from '../stitchGPU.ts'
import type { Block } from './template.ts'
import type { Contacts } from './contact.ts'

export const length = (p: Float64Array | Float32Array, a: number, b: number) =>
  Math.hypot(p[2 * a] - p[2 * b], p[2 * a + 1] - p[2 * b + 1])

// Paired stations are tributary-length weighted. At multiway junctions
// each incident seam contributes its own physical interval once.
export function stations(block: Block, paper: Float64Array) {
  const result: { a: number; b: number; run: number; mm: number }[] = []
  block.seams.forEach(({ points: q }, run) => {
    for (let j = 0; j < q.length; j += 2) {
      const half = (k: number) =>
        (length(paper, q[k], q[j]) + length(paper, q[k + 1], q[j + 1])) * 0.25
      const mm = (j > 0 ? half(j - 2) : 0) + (j + 2 < q.length ? half(j + 2) : 0)
      if (q[j] !== q[j + 1]) result.push({ a: q[j], b: q[j + 1], mm, run })
    }
  })
  return result
}

export function pack(x: Vector3[]) {
  const buf = new Float32Array(4 * x.length)
  x.forEach((v, i) => v.toArray(buf, 4 * i))
  return buf
}
export function merge(b: Block, x: Vector3[]) {
  const p = Array.from({ length: b.sewnNodes }, () => new Vector3())
  const count = new Uint16Array(p.length)
  b.weld.forEach((j, i) => {
    p[j].add(x[i])
    count[j]++
  })
  return p.map((v, i) => v.divideScalar(count[i]))
}

// Refine the same independent lip geometry. Applying a fresh 2.5 mm
// offset to new boundary nodes can overstretch sub-mm elements before
// the first step. Keep loads and degrees of freedom on the fine mesh.
export function liftOpening(coarse: Vector3[], edges: Uint16Array, count: number) {
  const next = coarse.slice()
  if (edges.length !== 2 * (count - coarse.length)) throw Error('加密网格的边数不符')
  for (let j = 0; j < edges.length; j += 2) {
    const a = edges[j],
      b = edges[j + 1]
    if (a === b || a >= next.length || b >= next.length) throw Error('加密网格的父边无效')
    next.push(next[a].clone().lerp(next[b], 0.5))
  }
  return next
}

export function assemble(
  b: Block,
  paper: Float64Array,
  rest: Vector3[],
  normals: Vector3[],
  fabric: Fabric,
  startClosed?: Vector3[],
  backing: number = materialSupport.backing,
  line: number = materialSupport.line,
) {
  const open = !startClosed
  const t = open ? b.triangles : b.sewn
  const n = open ? b.paperNodes : b.sewnNodes
  const toSewn = (i: number) => (open ? b.weld[i] : i)
  const [kx, ky] = fabrics[fabric]
  const directional = kx * 1.2 + 750 * 0.68 + (2 * 25 * ky) / 290
  const cells = new Float32Array(8 * b.faces),
    ci = new Uint32Array(cells.buffer)
  const nodes = new Float32Array(12 * n),
    ni = new Uint32Array(nodes.buffer)
  const K = new Float64Array(n)
  const corners = Array.from({ length: n }, () => [] as number[])
  const ties = Array.from({ length: n }, () => [] as number[])
  for (let f = 0; f < b.faces; f++) {
    const k = 3 * f,
      a = b.triangles[k] * 2,
      h = b.triangles[k + 1] * 2,
      m = b.triangles[k + 2] * 2
    const x = paper[h] - paper[a],
      y = paper[h + 1] - paper[a + 1]
    const u = paper[m] - paper[a],
      v = paper[m + 1] - paper[a + 1]
    const det = y * u - x * v,
      A = det * 0.5
    if (!(A > 1e-7)) throw Error('放码后有翻折或退化的纸样面')
    const gx = [(v - y) / det, -v / det, y / det],
      gy = [(u - x) / det, -u / det, x / det]
    cells.set([A, gx[1], gy[1], gx[2], gy[2]], 8 * f + 3)
    for (let j = 0; j < 3; j++) {
      const i = t[k + j]
      ci[8 * f + j] = i
      corners[i].push(k + j)
      nodes[12 * i + 7] += A / 3
      K[i] += directional * A * (gx[j] ** 2 + gy[j] ** 2)
    }
  }
  const bend = hinges(paper, b.triangles, t, K, bendingRigidityMicroNm)
  const stitches = stations(b, paper)
  if (open)
    for (const { a, b: c, mm } of stitches) {
      const k = line * mm
      K[a] += k
      K[c] += k
      ties[a].push(c, k)
      ties[c].push(a, k)
    }
  const links: number[] = []
  const initial: Vector3[] = []
  const edgeVector = new Vector3()
  for (let i = 0; i < n; i++) {
    const j = 12 * i,
      v = toSewn(i),
      centre = rest[v],
      normal = normals[v]
    centre.toArray(nodes, j)
    normal.toArray(nodes, j + 4)
    nodes[j + 3] = 0.46 / (K[i] + backing * nodes[j + 7])
    ni[j + 8] = links.length
    links.push(...corners[i])
    ni[j + 9] = links.length
    links.push(...ties[i])
    // The WebGPU gather already handles weighted differences. A signed
    // pair weight is one entry of a positive semidefinite hinge matrix.
    for (const [neighbor, w] of bend[i]) links.push(neighbor, w)
    ni[j + 10] = links.length
    const pos = startClosed ? startClosed[i].clone() : centre.clone()
    if (ties[i].length) {
      const toward = new Vector3()
      for (const a of corners[i]) {
        const first = a - (a % 3)
        for (let d = 0; d < 3; d++)
          if (first + d !== a) toward.add(edgeVector.subVectors(rest[toSewn(t[first + d])], centre))
      }
      toward.addScaledVector(normal, -normal.dot(toward))
      pos.addScaledVector(toward.normalize(), 2.5)
    }
    initial.push(pos)
  }
  if (open && b.refinement) {
    const { coarse, paperEdges } = b.refinement
    if (coarse.refinement || coarse.paperNodes >= n) throw Error('加密网格层级无效')
    const original: Vector3[] = assemble(
      coarse,
      paper.subarray(0, 2 * coarse.paperNodes),
      rest,
      normals,
      fabric,
      undefined,
      backing,
      line,
    ).initial
    const lifted = liftOpening(original, paperEdges, n)
    for (let i = 0; i < n; i++) initial[i] = lifted[i]
  }
  const stepper: Stepper = {
    cells,
    nodes,
    links: packLinks(ni, links),
    start: pack(initial),
    kx,
    ky,
    backing,
  }
  return { stepper, initial, t, stitches }
}
export function packPlanes(data: Stepper, contacts: Contacts, extra?: Map<number, Vector3>) {
  if (12 * contacts.length !== data.nodes.length) throw Error('接触约束与顶点数不符')
  const buf = [0, 0, 0, 0] // Dummy slot keeps the binding nonempty in the first iteration.
  data.dualNormals = !!extra?.size
  if (extra?.size) {
    buf.length = data.cells.length / 2
    buf.fill(0)
    for (const [id, v] of extra) {
      if (
        !Number.isInteger(id) ||
        id < 0 ||
        id >= data.cells.length / 8 ||
        !(Math.abs(v.lengthSq() - 1) <= 1e-5)
      )
        throw Error('局部防翻折法线无效')
      v.toArray(buf, 4 * id)
      buf[4 * id + 3] = 1
    }
  }
  const ni = new Uint32Array(data.nodes.buffer)
  contacts.forEach((planes, i) => {
    ni[12 * i + 11] = buf.length / 4
    for (const { n, d } of planes) buf.push(n.x, n.y, n.z, d)
  })
  data.support = new Float32Array(buf)
}

// Keep the *last dispatched* sparse constraints in the exported trial.
// These include lip separators during closure, as well as numerical
// orientation guards. They must never be interpreted as skin pressure.
export function supportRecords(data: Stepper) {
  const s = data.support
  if (!s) throw Error('试缝尚无接触约束记录')
  const id = new Uint32Array(data.nodes.buffer)
  const halfspaces: number[] = []
  const areaNormals: number[] = []
  if (data.dualNormals)
    for (let face = 0; face < data.cells.length / 8; face++) {
      const i = 4 * face
      if (s[i + 3] > 0) areaNormals.push(face, s[i], s[i + 1], s[i + 2])
    }
  for (let i = 0; i < data.nodes.length; i += 12) {
    const end = i + 12 < id.length ? id[i + 23] * 4 : s.length
    for (let j = id[i + 11] * 4; j < end; j += 4)
      halfspaces.push(i / 12, s[j], s[j + 1], s[j + 2], s[j + 3])
  }
  return { halfspaces, areaNormals }
}
