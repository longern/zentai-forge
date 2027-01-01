import { Vector3 } from 'three'
import { type Chart, type Detail } from './common.ts'
import { type Surface, xyz } from '../../simulation/sewn/surface.ts'

// Limit the extra overlay and sparse solver storage on mobile devices.
// At a sheet width of 1.8 m the finest output pixel spans about 0.1 mm.
const vertexBudget = 20480
const halfPixelMm = 0.05

// Estimate interpolation error in the current spherical coordinates. A
// nearest point is a measurement, never a new address. Large changes in
// the closest face may be caused by separate surfaces in close proximity.
// Always split the continuous chart and let the constrained fit decide.
export function adapt(body: Chart, cloth: Chart, design: Surface, worn: Vector3[]) {
  const { index: t } = cloth
  const directions = xyz(body.nodes),
    current = xyz(cloth.nodes)
  const target = (p: Vector3) => {
    const { face, w } = design.nearest(p)
    const j = 3 * face
    return directions[body.index[j]]
      .clone()
      .multiplyScalar(w.x)
      .addScaledVector(directions[body.index[j + 1]], w.y)
      .addScaledVector(directions[body.index[j + 2]], w.z)
      .normalize()
  }
  const hits = worn.map(target)
  const ranking: { a: number; b: number; score: number }[] = []
  const tmp = new Vector3()
  for (let i = 0; i < t.length; i++) {
    const a = t[i],
      b = t[i % 3 === 2 ? i - 2 : i + 1]
    if (a >= b) continue
    const length = worn[a].distanceTo(worn[b])
    const scale = length / current[a].distanceTo(current[b])
    const mid = target(tmp.lerpVectors(worn[a], worn[b], 0.5))
    // Curvature relative to the two projected endpoints, plus a weaker
    // term for drift from the transported seed. Discount very short edges.
    const curvature = mid.distanceTo(tmp.addVectors(hits[a], hits[b]).normalize())
    const drift = mid.distanceTo(tmp.addVectors(current[a], current[b]).normalize())
    const score = (curvature + 0.25 * drift) * scale * Math.min(1, length / 4)
    if (score > halfPixelMm) ranking.push({ a, b, score })
  }
  if (!ranking.length) return
  ranking.sort((a, b) => b.score - a.score)
  const edges: [number, number][] = ranking.slice(0, vertexBudget).map(({ a, b }) => [a, b])
  const detail = subdivide(cloth, edges)
  const points = worn.slice()
  for (const [a, b] of edges) points.push(worn[a].clone().lerp(worn[b], 0.5))
  return { detail, points }
}

// Bisect a shared edge once, including the neighbour across a UV cut.
// Red/green subdivision keeps the chart watertight without propagating a
// dense grid across the entire garment. No new simulation nodes are made.
export function subdivide(cloth: Chart, edges: [number, number][]): Detail {
  const { index: t, nodes } = cloth,
    count = nodes.length / 3
  const key = (a: number, b: number) => Math.min(a, b) * count + Math.max(a, b)
  const mid = new Map<number, number>()
  edges.forEach(([a, b], i) => mid.set(key(a, b), count + i))
  const childNodes = new Float64Array(nodes.length + 3 * edges.length)
  childNodes.set(nodes)
  const x = new Vector3(),
    y = new Vector3()
  edges.forEach(([a, b], i) => {
    x.fromArray(nodes, 3 * a)
      .add(y.fromArray(nodes, 3 * b))
      .normalize()
      .toArray(childNodes, 3 * (count + i))
  })
  // A midpoint on a closed triangulation adds one vertex and two faces.
  const index = new Uint32Array(t.length + 6 * edges.length)
  const parent = new Uint32Array(index.length / 3),
    corners = new Uint8Array(index.length)
  const local = new Uint32Array(6)
  let head = 0
  function emit(face: number, a: number, b: number, c: number) {
    parent[head / 3] = face
    for (const code of [a, b, c]) {
      corners[head] = code
      index[head++] = local[code]
    }
  }
  for (let j = 0; j < t.length; j += 3) {
    const f = j / 3
    let splits = 0,
      cut = 0,
      whole = 0
    for (let k = 0; k < 3; k++) {
      local[k] = t[j + k]
      const m = mid.get(key(t[j + k], t[j + ((k + 1) % 3)]))
      if (m === undefined) whole = k
      else {
        splits++
        cut = k
        local[k + 3] = m
      }
    }
    if (!splits) emit(f, 0, 1, 2)
    else if (splits === 1) {
      const b = (cut + 1) % 3,
        c = (cut + 2) % 3
      emit(f, cut, cut + 3, c)
      emit(f, cut + 3, b, c)
    } else if (splits === 2) {
      const b = (whole + 1) % 3,
        c = (whole + 2) % 3
      emit(f, c, c + 3, b + 3)
      emit(f, whole, b, b + 3)
      emit(f, whole, b + 3, c + 3)
    } else {
      emit(f, 0, 3, 5)
      emit(f, 1, 4, 3)
      emit(f, 2, 5, 4)
      emit(f, 3, 4, 5)
    }
  }
  if (head !== index.length) throw Error('转印曲面边界不完整。')
  return { chart: { nodes: childNodes, index }, parent, corners }
}
