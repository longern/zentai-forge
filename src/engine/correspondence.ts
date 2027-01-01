import type { MeshData } from './mesh.ts'

type Surface = Pick<MeshData, 'positions'>
type Triangle = { a: number[]; b: number[]; c: number[]; s: number; t: number; det: number }
const mismatch = '网格与标准模型不符。请保留尺寸和站姿，只在原三角面内细分。'
const tolerance = 0.0003
const epsilon = 1e-5

function point(m: Surface, i: number) {
  return [m.positions[3 * i], m.positions[3 * i + 1], m.positions[3 * i + 2]]
}

// Project onto the best conditioned pair of spatial axes. Texture islands,
// mirrored coordinates and coincident UVs play no part in correspondence.
function basis(a: number[], b: number[], c: number[]): Triangle {
  for (let i = 0; i < 3; i++) {
    b[i] -= a[i]
    c[i] -= a[i]
  }
  let det = 0,
    s = 0,
    t = 1
  for (let i = 0; i < 3; i++)
    for (let j = i + 1; j < 3; j++) {
      const d = b[i] * c[j] - b[j] * c[i]
      if (Math.abs(d) > Math.abs(det)) {
        s = i
        t = j
        det = d
      }
    }
  return { a, b, c, s, t, det }
}

function locate({ a, b, c, s, t, det }: Triangle, p: number[], out: number[], offset: number) {
  const u = p[s] - a[s],
    v = p[t] - a[t]
  const x = (u * c[t] - v * c[s]) / det,
    y = (b[s] * v - b[t] * u) / det
  // A short altitude amplifies Float32 rounding on the edge of a
  // subdivided face. Check against the actual 3D edge before evaluating
  // the interior. Accept only a point reproduced at Float32 precision.
  const edge = Math.min(1 - x - y, x, y)
  if (Math.abs(edge) < 0.003) {
    const opposite = edge === x ? 1 : edge === y ? 2 : 0
    const i = (opposite + 1) % 3,
      j = (opposite + 2) % 3
    const component = (v: number, d: number) => (v === 0 ? 0 : v === 1 ? b[d] : c[d])
    let dot = 0,
      length2 = 0
    for (let d = 0; d < 3; d++) {
      const start = component(i, d),
        delta = component(j, d) - start
      dot += (p[d] - a[d] - start) * delta
      length2 += delta * delta
    }
    // Quantise once at Float32 precision. Both z and 1-z then fit
    // exactly, including when the other face lists this edge in reverse.
    const z = Math.round((dot / length2) * 0x1000000) / 0x1000000
    if (
      z >= 0 &&
      z <= 1 &&
      p.every(
        (value, d) =>
          Math.abs(a[d] + (1 - z) * component(i, d) + z * component(j, d) - value) <= 1.2e-7,
      )
    ) {
      out[offset] = i === 1 ? 1 - z : j === 1 ? z : 0
      out[offset + 1] = i === 2 ? 1 - z : j === 2 ? z : 0
      return true
    }
  }
  if (!(x >= -tolerance && y >= -tolerance && x + y <= 1 + tolerance)) return false
  for (let j = 0; j < 3; j++) {
    if (Math.abs(a[j] + x * b[j] + y * c[j] - p[j]) > epsilon) return false
  }
  out[offset] = x
  out[offset + 1] = y
  return true
}

// Area alone would let a duplicate triangle hide a hole. After normalising
// winding, every internal edge must also have an opposite in this parent.
function checkPartition(parts: number[]) {
  let area = 0
  const edges = new Map<number, number>()
  // Match seam duplicates in local barycentric coordinates. Each component
  // needs 12 bits plus padding for the tolerance around the boundary.
  const bins = 4096
  const stride = bins + 4
  const id = (x: number, y: number) =>
    (Math.round(x * bins) + 1) * stride + Math.round(y * bins) + 1
  for (let i = 0; i < parts.length; i += 6) {
    const ax = parts[i],
      ay = parts[i + 1],
      bx = parts[i + 2],
      by = parts[i + 3],
      cx = parts[i + 4],
      cy = parts[i + 5]
    const signed = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    if (Math.abs(signed) < 1e-8) throw Error(mismatch)
    area += Math.abs(signed)
    for (let j = 0; j < 6; j += 2) {
      const k = i + ((j + 2) % 6)
      const x = parts[i + j],
        y = parts[i + j + 1],
        u = parts[k],
        v = parts[k + 1]
      if (
        (x <= tolerance && u <= tolerance) ||
        (y <= tolerance && v <= tolerance) ||
        (x + y >= 1 - tolerance && u + v >= 1 - tolerance)
      )
        continue
      const a = id(x, y),
        b = id(u, v)
      const key = Math.min(a, b) * stride * stride + Math.max(a, b)
      edges.set(key, (edges.get(key) ?? 0) + (a < b ? 1 : -1) * Math.sign(signed))
    }
  }
  if (Math.abs(area - 1) > 0.001 || [...edges.values()].some((v) => v !== 0)) throw Error(mismatch)
}

// Re-exporters split vertices at material boundaries and frequently reorder
// faces. The welded IDs give a collision-free triangle key for this 16-bit
// template. Always compare coordinates after probing the spatial hash.
function key(a: number, b: number, c: number) {
  const lo = Math.min(a, b, c),
    hi = Math.max(a, b, c)
  return (lo * 65536 + a + b + c - lo - hi) * 65536 + hi
}
function xyzHash(bits: Uint32Array, i: number) {
  // Treat signed zero identically.
  return (
    (Math.imul(bits[i] << 1, 73856093) ^
      Math.imul(bits[i + 1] << 1, 19349663) ^
      Math.imul(bits[i + 2] << 1, 83492791)) &
    131071
  )
}
function spatialIndex(mesh: MeshData) {
  const { positions: p, index: t, weld } = mesh
  const bits = new Uint32Array(p.buffer, p.byteOffset, p.length)
  const first = new Int32Array(131072).fill(-1)
  const next = new Int32Array(weld.length)
  for (let i = 0; i < weld.length; i++) {
    const h = xyzHash(bits, 3 * i)
    next[i] = first[h]
    first[h] = i
  }
  const faces = new Map<number, number>()
  for (let i = 0; i < t.length; i += 3) {
    const id = key(weld[t[i]], weld[t[i + 1]], weld[t[i + 2]])
    if (faces.has(id)) throw Error(mismatch)
    faces.set(id, i / 3)
  }
  return { first, next, faces }
}
const indexCache = new WeakMap<MeshData, ReturnType<typeof spatialIndex>>()
function vertexIds(mesh: MeshData, input: Surface, lookup: ReturnType<typeof spatialIndex>) {
  const p = input.positions,
    v = mesh.positions,
    bits = new Uint32Array(p.buffer, p.byteOffset, p.length)
  const ids = new Int32Array(p.length / 3).fill(-1)
  for (let i = 0; i < p.length; i += 3) {
    for (let j = lookup.first[xyzHash(bits, i)]; j >= 0; j = lookup.next[j]) {
      if (v[j * 3] !== p[i] || v[j * 3 + 1] !== p[i + 1] || v[j * 3 + 2] !== p[i + 2]) continue
      if (ids[i / 3] !== -1 && ids[i / 3] !== mesh.weld[j]) throw Error(mismatch)
      ids[i / 3] = mesh.weld[j]
    }
  }
  return ids
}

// Only needed for rounded coordinates or new points inside an original face.
// The grid selects candidates, never substitutes a nearest face for a match.
function spatialGrid(mesh: MeshData) {
  const cells = new Map<number, number[]>()
  const width = 0.014
  const cell = (v: number) => Math.floor(v / width)
  const id = (x: number, y: number, z: number) => (x * 4096 + y) * 4096 + z
  const triangles: Triangle[] = []
  for (let i = 0; i < mesh.index.length; i += 3) {
    const a = point(mesh, mesh.index[i]),
      b = point(mesh, mesh.index[i + 1]),
      c = point(mesh, mesh.index[i + 2])
    const start = a.map((v, k) => cell(Math.min(v, b[k], c[k]) - epsilon))
    const end = a.map((v, k) => cell(Math.max(v, b[k], c[k]) + epsilon))
    for (let x = start[0]; x <= end[0]; x++)
      for (let y = start[1]; y <= end[1]; y++)
        for (let z = start[2]; z <= end[2]; z++) {
          const h = id(x, y, z)
          let list = cells.get(h)
          if (!list) cells.set(h, (list = []))
          list.push(i / 3)
        }
    triangles.push(basis(a, b, c))
  }
  return (a: number[], b: number[], c: number[], coords: number[]) => {
    const center = (j: number) => cell((a[j] + b[j] + c[j]) / 3)
    const candidates = cells.get(id(center(0), center(1), center(2)))
    let face = -1
    const trial = new Array<number>(6)
    if (candidates)
      for (const f of candidates) {
        const t = triangles[f]
        if (t.det && locate(t, a, trial, 0) && locate(t, b, trial, 2) && locate(t, c, trial, 4)) {
          if (face !== -1) throw Error(mismatch)
          face = f
          for (let k = 0; k < 6; k++) coords[k] = trial[k]
        }
      }
    if (face < 0) throw Error(mismatch)
    return face
  }
}

export function matchFaces(mesh: MeshData, input: Surface, index: Uint32Array) {
  let lookup = indexCache.get(mesh)
  if (!lookup) indexCache.set(mesh, (lookup = spatialIndex(mesh)))
  const ids = vertexIds(mesh, input, lookup)
  const covered = new Uint8Array(mesh.index.length / 3)
  const parentOf = new Uint32Array(index.length / 3)
  const local = new Float32Array(index.length * 2)
  const pieces = new Map<number, number[]>()
  let find: ReturnType<typeof spatialGrid> | undefined
  const coords = new Array<number>(6)
  for (let i = 0; i < index.length; i += 3) {
    const a = ids[index[i]],
      b = ids[index[i + 1]],
      c = ids[index[i + 2]]
    const f = a >= 0 && b >= 0 && c >= 0 ? lookup.faces.get(key(a, b, c)) : undefined
    if (f !== undefined) {
      if (covered[f] || pieces.has(f)) throw Error(mismatch)
      covered[f] = 1
      parentOf[i / 3] = f
      const j = mesh.weld[mesh.index[3 * f + 1]],
        k = mesh.weld[mesh.index[3 * f + 2]]
      for (let v = i; v < i + 3; v++) {
        local[2 * v] = Number(ids[index[v]] === j)
        local[2 * v + 1] = Number(ids[index[v]] === k)
      }
      continue
    }
    find ??= spatialGrid(mesh)
    const face = find(
      point(input, index[i]),
      point(input, index[i + 1]),
      point(input, index[i + 2]),
      coords,
    )
    if (covered[face]) throw Error(mismatch)
    parentOf[i / 3] = face
    local.set(coords, i * 2)
    let part = pieces.get(face)
    if (!part) pieces.set(face, (part = []))
    if (part.length >= 6 * 64) throw Error('局部细分过密，请将每个原面内的子面数控制在 64 个以内。')
    part.push(...coords)
  }
  for (const [f, parts] of pieces) {
    checkPartition(parts)
    covered[f] = 1
  }
  return { parentOf, covered, local }
}
