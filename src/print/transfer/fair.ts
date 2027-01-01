import { Vector3 } from 'three'
import { overlay, type Chart } from './common.ts'
import type { Junctions } from './junctions.ts'
import { relax, type Overlay } from './relax.ts'

// Address all copies of a junction by topology, never by rounded positions.
// An edge of one convex spherical triangle can meet another edge at most
// once. Number edges on A so the combined id still fits a safe integer.
function junctionKeys(a: Chart, b: Chart) {
  const n = a.nodes.length / 3,
    m = b.nodes.length / 3
  const edges = new Map<number, number>()
  if (!Number.isSafeInteger(a.index.length * m * m)) throw Error('转印网格过大。')
  function edge(chart: Chart, count: number, f: number, i: number) {
    const x = chart.index[3 * f + i],
      y = chart.index[3 * f + ((i + 1) % 3)]
    return Math.min(x, y) * count + Math.max(x, y)
  }
  return (f: number, g: number, role: number) => {
    const r = role & 15
    if (r < 3) return -1 - a.index[3 * f + r]
    if (r < 6) return -1 - n - b.index[3 * g + r - 3]
    const x = edge(a, n, f, Math.floor((r - 6) / 3))
    let k = edges.get(x)
    if (k === undefined) {
      k = edges.size
      edges.set(x, k)
    }
    return k * m * m + edge(b, m, g, (r - 6) % 3)
  }
}

// Collect the two physical triangles and all incident fans once. Compact
// storage matters here: the working mesh has far more junctions than the
// input meshes. Only 'order' and 'shift' survive in the placement cache.
function assemble(a: Chart, b: Chart, A: Vector3[], B: Vector3[]) {
  const { faces, regions } = overlay(a, b, () => {})
  const count = faces / 2 + 2 // Euler characteristic of the closed sphere
  const order = new Uint32Array(faces + 2 * regions)
  const data: Overlay = {
    pos: new Float64Array(6 * count),
    basis: new Float64Array(6 * count),
    kind: new Uint8Array(count),
    index: new Uint32Array(faces * 3),
    next: new Int32Array(faces * 3),
    first: new Int32Array(count).fill(-1),
  }
  const { pos, basis, kind, index, next, first } = data
  const key = junctionKeys(a, b)
  const lookup = new Map<number, number>()
  const vec = new Vector3()
  let entry = 0,
    head = 0
  function point(
    chart: Chart,
    points: Vector3[],
    f: number,
    q: Float64Array,
    j: number,
    at: number,
  ) {
    const t = chart.index,
      k = f * 3
    vec
      .copy(points[t[k]])
      .multiplyScalar(1 - q[j] - q[j + 1])
      .addScaledVector(points[t[k + 1]], q[j])
      .addScaledVector(points[t[k + 2]], q[j + 1])
      .toArray(pos, at)
  }
  function along(chart: Chart, points: Vector3[], f: number, i: number, at: number) {
    const u = chart.index[3 * f + i],
      v = chart.index[3 * f + ((i + 1) % 3)]
    vec.subVectors(points[Math.max(u, v)], points[Math.min(u, v)]).toArray(basis, at)
  }
  function node(f: number, g: number, q: Float64Array, j: number, r: number) {
    const id = key(f, g, r)
    const known = lookup.get(id)
    if (known !== undefined) return known
    const k = lookup.size,
      at = 6 * k
    lookup.set(id, k)
    point(a, A, f, q, j, at)
    point(b, B, g, q, j + 2, at + 3)
    if (r >= 16) return k
    if (r < 6) {
      const chart = r < 3 ? b : a,
        points = r < 3 ? B : A,
        t = chart.index
      const start = 3 * (r < 3 ? g : f)
      kind[k] = r < 3 ? 2 : 1
      vec.subVectors(points[t[start + 1]], points[t[start]]).toArray(basis, at)
      vec.subVectors(points[t[start + 2]], points[t[start]]).toArray(basis, at + 3)
    } else {
      kind[k] = 3
      along(a, A, f, Math.floor((r - 6) / 3), at)
      along(b, B, g, (r - 6) % 3, at + 3)
    }
    return k
  }
  function corner(i: number) {
    const v = order[i] >>> 5
    index[head] = v
    next[head] = first[v]
    first[v] = head++
  }
  overlay(a, b, (f, g, q, n, roles) => {
    const base = entry
    for (let k = 0; k < n; k++) {
      const role = roles[k]
      order[entry++] = 32 * node(f, g, q, 4 * k, role) + role
    }
    for (let k = 2; k < n; k++) {
      corner(base)
      corner(base + k - 1)
      corner(base + k)
    }
  })
  if (lookup.size !== count || head !== index.length || entry !== order.length)
    throw Error('转印交点没有形成闭合表面。')
  return { data, order }
}

export function fair(source: Chart, target: Chart, A: Vector3[], B: Vector3[]): Junctions {
  const { data, order } = assemble(source, target, A, B)
  return { source, target, order, shift: relax(data) }
}
