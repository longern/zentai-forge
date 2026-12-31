import { Ray, Vector3 } from 'three'
import { Surface } from '../simulation/sewn/surface.ts'
import type { V3 } from './mesh.ts'

// The two walls of a fold need not share an edge. Cast from the welded
// reference skin once and keep the opposite point as barycentric weights.
// All distances here use the same cm as the GNM fit, before GLB conversion.
export type Opening = {
  vertex: number
  wall: V3
  weights: V3
  axis: V3
  rest: number
}

export function openings(points: V3[], index: Uint16Array): Opening[] {
  const body = new Surface(
    points.map((p) => new Vector3(...p)),
    index,
  )
  const ray = new Ray(),
    end = new Vector3(),
    hit = new Vector3()
  const list: Opening[] = []
  const reach = 2.5 // cm. Only track narrow creases of the reference pose.
  let distance: number, face: number
  function scan(node: Surface['root']) {
    const { box, left, right } = node
    const { min, max } = box,
      o = ray.origin
    if (
      Math.max(o.x, end.x) < min.x ||
      Math.min(o.x, end.x) > max.x ||
      Math.max(o.y, end.y) < min.y ||
      Math.min(o.y, end.y) > max.y ||
      Math.max(o.z, end.z) < min.z ||
      Math.min(o.z, end.z) > max.z ||
      !ray.intersectsBox(box)
    )
      return
    if (left && right) {
      scan(left)
      scan(right)
      return
    }
    for (let i = node.start; i < node.stop; i++) {
      const f = body.order[i],
        t = body.faces[f]
      if (!ray.intersectTriangle(t.a, t.b, t.c, true, hit)) continue
      const d = hit.distanceTo(o)
      if (d > 1e-5 && d < distance) {
        distance = d
        face = f
      }
    }
  }
  for (let vertex = 0; vertex < points.length; vertex++) {
    ray.set(body.points[vertex], body.normals[vertex])
    distance = reach
    ray.at(reach, end)
    face = -1
    scan(body.root)
    if (face < 0) continue
    const t = body.faces[face],
      n = t.getNormal(new Vector3())
    // Exclude grazing hits. Use the normal bisector so both walls
    // contribute and tangential motion does not count as clearance.
    if (n.dot(ray.direction) > -0.3) continue
    const w = t.getBarycoord(ray.at(distance, hit), new Vector3())
    if (!w) continue
    const axis = ray.direction.clone().sub(n).normalize()
    const j = 3 * face
    list.push({
      vertex,
      wall: [index[j], index[j + 1], index[j + 2]],
      weights: w.toArray(),
      axis: axis.toArray(),
      rest: axis.dot(ray.direction) * distance,
    })
  }
  return list
}

export function clearance({ vertex, wall, weights, axis }: Opening, p: V3[]) {
  const [a, b, c] = wall
  let d = 0
  for (let j = 0; j < 3; j++)
    d +=
      axis[j] * (weights[0] * p[a][j] + weights[1] * p[b][j] + weights[2] * p[c][j] - p[vertex][j])
  return d
}

// These ratios only control initial placement. Leave the blend unchanged
// outside a compressed fold. Aim past the trigger, with an early stop for
// quantized steps. The sewn result must pass the normal acceptance tests.
export const openingRatio = { trigger: 0.4, target: 0.6, stop: 0.48 } as const
export function crowded(probes: Opening[], p: V3[]) {
  if (!probes.some((t) => clearance(t, p) < openingRatio.trigger * t.rest)) return []
  return probes.filter((t) => clearance(t, p) < openingRatio.target * t.rest)
}
