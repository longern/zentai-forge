import type { MeshData } from './mesh.ts'

type Surface = Pick<MeshData, 'positions' | 'uv'>
type Triangle = { a: number[]; b: number[]; c: number[]; s: number; t: number; det: number }
const mismatch = '无法对应原网格和 UV。请保留原尺寸及 UV，只做线性细分，或导入原 UV 贴图。'
const grid = 192
const tolerance = 0.0003

function point(m: Surface, i: number) {
  return [
    m.positions[3 * i],
    m.positions[3 * i + 1],
    m.positions[3 * i + 2],
    m.uv[2 * i],
    m.uv[2 * i + 1],
  ]
}

// Solve for the same two barycentric weights in both position and texture
// space. Using the largest minor keeps thin UV triangles well conditioned.
function basis(a: number[], b: number[], c: number[]): Triangle {
  for (let i = 0; i < 5; i++) {
    b[i] -= a[i]
    c[i] -= a[i]
  }
  let det = 0,
    s = 0,
    t = 1
  for (let i = 0; i < 5; i++)
    for (let j = i + 1; j < 5; j++) {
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
  // subdivided face. Check against the actual 5D edge before evaluating
  // the interior. Accept only a point reproduced at Float32 precision.
  const edge = Math.min(1 - x - y, x, y)
  if (edge !== 0 && Math.abs(edge) < 0.003) {
    const opposite = edge === x ? 1 : edge === y ? 2 : 0
    const i = (opposite + 1) % 3,
      j = (opposite + 2) % 3
    const component = (v: number, d: number) => (v === 0 ? 0 : v === 1 ? b[d] : c[d])
    let dot = 0,
      length2 = 0
    for (let d = 0; d < 5; d++) {
      const start = component(i, d),
        delta = component(j, d) - start
      dot += (p[d] - a[d] - start) * delta
      length2 += delta * delta
    }
    const z = dot / length2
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
  for (let j = 0; j < 5; j++) {
    if (Math.abs(a[j] + x * b[j] + y * c[j] - p[j]) > (j < 3 ? 1e-5 : 1e-6)) return false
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
  const id = (x: number, y: number) => (Math.round(x * bins) + 1) * stride + Math.round(y * bins) + 1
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

// The UV centroid narrows the candidates. Acceptance always checks all three
// corners against the same original face, including each side of a UV seam.
export function matchFaces(mesh: MeshData, input: Surface, index: Uint32Array) {
  const cells: number[][] = Array.from({ length: grid * grid }, () => [])
  const parents: Triangle[] = []
  const pieces: number[][] = []
  for (let i = 0; i < mesh.index.length; i += 3) {
    const a = point(mesh, mesh.index[i]),
      b = point(mesh, mesh.index[i + 1]),
      c = point(mesh, mesh.index[i + 2])
    const x0 = Math.floor(Math.min(a[3], b[3], c[3]) * grid),
      x1 = Math.floor(Math.max(a[3], b[3], c[3]) * grid)
    const y0 = Math.floor(Math.min(a[4], b[4], c[4]) * grid),
      y1 = Math.floor(Math.max(a[4], b[4], c[4]) * grid)
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) cells[y * grid + x].push(i / 3)
    parents.push(basis(a, b, c))
    pieces.push([])
  }
  const parentOf = new Uint32Array(index.length / 3)
  const local = new Float32Array(index.length * 2)
  const coords = new Array<number>(6)
  for (let i = 0; i < index.length; i += 3) {
    const a = point(input, index[i]),
      b = point(input, index[i + 1]),
      c = point(input, index[i + 2])
    const x = Math.floor(((a[3] + b[3] + c[3]) * grid) / 3),
      y = Math.floor(((a[4] + b[4] + c[4]) * grid) / 3)
    const candidates = cells[y * grid + x]
    let face = -1
    if (candidates)
      for (const f of candidates) {
        const tri = parents[f]
        if (locate(tri, a, coords, 0) && locate(tri, b, coords, 2) && locate(tri, c, coords, 4)) {
          if (face !== -1) throw Error(mismatch)
          face = f
          pieces[f].push(...coords)
          local.set(coords, i * 2)
        }
      }
    if (face < 0) throw Error(mismatch)
    parentOf[i / 3] = face
    if (pieces[face].length > 6 * 64) throw Error('局部细分过密，请导入原 UV 贴图。')
  }
  const covered = new Uint8Array(parents.length)
  for (let f = 0; f < pieces.length; f++) {
    if (!pieces[f].length) continue
    checkPartition(pieces[f])
    covered[f] = 1
  }
  return { parentOf, covered, local }
}
