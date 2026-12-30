import { Ray, Vector3 } from 'three'
import { Surface, xyz, type Indices } from './surface.ts'

// A seam can turn a corner and may be occluded by the neighbouring finger
// even if its normal faces the camera. Count visible projected length with
// the same offset and orthographic camera as the viewer.
const surfaces = new WeakMap<Float32Array, Surface>()
export function seamView(
  points: Float32Array,
  triangles: Indices,
  segments: Float32Array,
  outward?: Float32Array,
) {
  let mesh = surfaces.get(points)
  if (!mesh) {
    mesh = new Surface(xyz(points, 0.001, 4), triangles)
    surfaces.set(points, mesh)
  }
  const ray = new Ray(),
    hit = new Vector3()
  function blocked(n: Surface['root']): boolean {
    if (!ray.intersectsBox(n.box)) return false
    if (n.left && n.right) return blocked(n.left) || blocked(n.right)
    for (let j = n.start; j < n.stop; j++) {
      const t = mesh!.faces[mesh!.order[j]]
      if (ray.intersectTriangle(t.a, t.b, t.c, false, hit)) return true
    }
    return false
  }
  const path = xyz(segments)
  const normal = outward ? xyz(outward) : undefined
  const steps = []
  for (let i = 0; i < path.length; i += 2) {
    const tangent = path[i + 1].clone().sub(path[i])
    steps.push({
      mid: path[i].lerp(path[i + 1], 0.5),
      size: tangent.length(),
      axis: tangent.normalize(),
      normal: normal?.[i].add(normal[i + 1]).normalize(),
    })
  }
  let best = { yaw: 0, pitch: 0, score: -Infinity }
  for (const pitch of [0, 0.4, -0.4, 0.8, -0.8, 1.25, -1.25]) {
    for (let i = 0; i < 16; i++) {
      const yaw = (2 * Math.PI * i) / 16
      const v = ray.direction.set(
        -Math.sin(yaw) * Math.cos(pitch),
        Math.sin(pitch),
        Math.cos(yaw) * Math.cos(pitch),
      )
      let score = 0
      for (const { mid, size, axis, normal } of steps) {
        ray.origin.copy(mid)
        // Maximizing line length by itself favours a silhouette. A
        // face-on view also exposes the space between the two lips.
        const front = normal?.dot(v) ?? 1
        if (front > 0 && !blocked(mesh.root))
          score += size * Math.sqrt(Math.max(0, 1 - v.dot(axis) ** 2)) * (0.15 + 0.85 * front)
      }
      score *= 1 - 0.06 * Math.abs(pitch)
      if (score > best.score) best = { yaw, pitch, score }
    }
  }
  return best
}
