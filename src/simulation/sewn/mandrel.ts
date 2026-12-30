import { Triangle, Vector3 } from 'three'
import type { Pattern } from '../pattern.ts'

// One point per pointer event. Rebuilding the solver's entire contact BVH
// on the UI thread just for this probe stalls the first interaction. Cull
// against packed bounding boxes, then use the same closest-point primitive.
// The GNM vertices are in metres. Keep every query and result in mm.
export function mandrelProbe({
  body,
  triangles,
  zones,
}: Pick<Pattern, 'body' | 'triangles' | 'zones'>) {
  const n = triangles.length / 3
  if (!Number.isInteger(n) || !n || n !== zones.length) throw Error('人台分区不完整')
  const step = 32
  const groups = Math.ceil(n / step)
  const xyz = Float64Array.from(body, (x) => 1000 * x)
  const boxes = new Float64Array(6 * (groups + n))
  for (let f = 0; f < n; f++) {
    const ai = 3 * triangles[3 * f],
      bi = 3 * triangles[3 * f + 1],
      ci = 3 * triangles[3 * f + 2]
    const k = 6 * (groups + f),
      block = Math.floor(f / step) * 6
    for (let a = 0; a < 3; a++) {
      const x = xyz[ai + a],
        y = xyz[bi + a],
        z = xyz[ci + a]
      const l = (boxes[k + a] = Math.min(x, y, z)),
        h = (boxes[k + 3 + a] = Math.max(x, y, z))
      boxes[block + a] = f % step === 0 ? l : Math.min(boxes[block + a], l)
      boxes[block + 3 + a] = f % step === 0 ? h : Math.max(boxes[block + 3 + a], h)
    }
  }
  const p = new Vector3(),
    work = new Vector3(),
    q = new Vector3(),
    tri = new Triangle()
  const bound = (i: number) => {
    const j = 6 * i
    const x = Math.max(0, boxes[j] - p.x, p.x - boxes[j + 3])
    const y = Math.max(0, boxes[j + 1] - p.y, p.y - boxes[j + 4])
    const z = Math.max(0, boxes[j + 2] - p.z, p.z - boxes[j + 5])
    return x * x + y * y + z * z
  }
  function read(f: number) {
    tri.a.fromArray(xyz, 3 * triangles[3 * f])
    tri.b.fromArray(xyz, 3 * triangles[3 * f + 1])
    tri.c.fromArray(xyz, 3 * triangles[3 * f + 2])
  }
  return (pointMm: ArrayLike<number>) => {
    p.fromArray(pointMm)
    let best = Infinity,
      face = -1
    for (let g = 0; g < groups; g++) {
      if (bound(g) > best) continue
      const end = Math.min((1 + g) * step, n)
      for (let f = g * step; f < end; f++) {
        if (bound(groups + f) > best) continue
        read(f)
        const d = tri.closestPointToPoint(p, work).distanceToSquared(p)
        if (d < best) {
          q.copy(work)
          best = d
          face = f
        }
      }
    }
    if (face < 0) throw Error('找不到人台对应位置')
    read(face)
    const w = tri.getBarycoord(q, work)
    if (!w) throw Error('人台对应面已退化')
    return {
      face,
      zone: zones[face],
      distanceMm: Math.sqrt(best),
      pointMm: q.toArray(),
      bary: w.toArray(),
    }
  }
}
