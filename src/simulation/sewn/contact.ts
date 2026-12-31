import { Triangle, Vector3 } from 'three'
import { middle, Surface, vertices, type Pair, type Indices } from './surface.ts'
import { nearestFeasible } from './projection.ts'

export type Plane = { n: Vector3; d: number; lip?: boolean }
export type Contacts = Plane[][]

// One point now belongs to all incident panels. Keep the unilateral
// body constraints from each side, never the two mutually opposed
// separation planes that the unsewn lips were subject to.
export function weldContacts(open: Contacts, weld: Uint16Array, count: number): Contacts {
  const joined: Contacts = Array.from({ length: count }, () => [])
  open.forEach((planes, i) => {
    const dest = joined[weld[i]]
    for (const { n, d, lip } of planes) {
      if (lip) continue
      const prior = dest.find((p) => p.n.dot(n) > 0.9999999)
      if (!prior) dest.push({ n, d })
      else if (d > prior.d) {
        prior.n = n
        prior.d = d
      }
    }
  })
  return joined
}

// Separating axis of the *starting* triangles. A halfspace for each moving
// vertex keeps the entire face on the safe side, including its edge interior.
export function separatingPlane(
  a: Triangle,
  b: Triangle,
  separator: 'margin' | 'normal' = 'normal',
) {
  function edges(t: Triangle) {
    const v = vertices(t)
    return v.map((p, i) => v[(i + 1) % 3].clone().sub(p))
  }
  const u = edges(a),
    v = edges(b)
  const n = a.getNormal(new Vector3()),
    m = b.getNormal(new Vector3())
  const cross = (p: Vector3, q: Vector3) => new Vector3().crossVectors(p, q).normalize()
  const axes = [
    n,
    m,
    ...u.flatMap((e) => v.map((f) => cross(e, f))),
    ...u.map((e) => cross(n, e)),
    ...v.map((f) => cross(m, f)),
  ]
  let best: Plane | undefined,
    sep = -Infinity
  for (const axis of axes) {
    if (axis.lengthSq() < 0.9) continue
    for (const dir of [axis, axis.clone().negate()]) {
      const r = Math.max(...vertices(b).map((x) => x.dot(dir)))
      const l = Math.min(...vertices(a).map((x) => x.dot(dir)))
      if (l - r > sep) {
        sep = l - r
        best = { n: dir, d: r + Math.min(0.2, 0.75 * sep) }
      }
    }
  }
  if (!(sep > 1e-6) || !best) return
  if (separator === 'margin') return best
  // Largest separation between two small facets is often *tangential*
  // to a curved body. Retaining such a plane through relaxation can act
  // like a pin when the fabric slides onto a neighbouring body facet.
  // Find the feasible separator closest to the outward body normal.
  // Every corner difference must have a strictly positive projection.
  const margin = Math.min(0.2, 0.5 * sep)
  const conditions = vertices(a).flatMap((x) =>
    vertices(b).map((y) => {
      const dir = x.clone().sub(y)
      return { d: margin / dir.length(), n: dir.normalize() }
    }),
  )
  const preferred = nearestFeasible(m, conditions, 1e-10)?.normalize()
  if (preferred && preferred.dot(m) > Math.max(0, best.n.dot(m))) {
    const near = Math.min(...vertices(a).map((x) => x.dot(preferred)))
    const far = Math.max(...vertices(b).map((x) => x.dot(preferred)))
    if (near - far > 1e-6) return { n: preferred, d: far + Math.min(0.2, 0.75 * (near - far)) }
  }
  return best
}

type Projection = { point: Vector3; normal: Vector3 }
type History = {
  nodes: { x: number; y: number; z: number; normal: Vector3 }[]
  centres: Projection[]
  index: Indices
  hits: Pair[]
}

// The body is fixed throughout one phase. A hit is reusable only when
// *all three* corners agree exactly. Always redo self tests: the other
// triangle moves independently. Welding starts a separate history.
export function contactInspector(body: Surface) {
  const history: History = { nodes: [], centres: [], hits: [], index: new Uint16Array(0) }
  return (surface: Surface) => inspectContact(surface, body, history)
}

export function examine(surface: Surface, body: Surface) {
  return inspectContact(surface, body)
}

function inspectContact(surface: Surface, body: Surface, history?: History) {
  const query = surface.faceQuery(body)
  const collisions: Pair[] = []
  let cursor = 0
  const close: { face: number; here: Vector3; normal: Vector3 }[] = []
  const sensitive = new Set<number>()
  const reversed: { face: number; normal: Vector3 }[] = []
  let inverted = 0,
    centreFlips = 0,
    nodeFlips = 0
  const unchanged = new Uint8Array(surface.points.length)
  const normals = surface.points.map((v, i) => {
    const prior = history?.nodes[i]
    if (prior && prior.x === v.x && prior.y === v.y && prior.z === v.z) {
      unchanged[i] = 1
      return prior.normal
    }
    const { normal } = body.nearest(v)
    if (history) history.nodes[i] = { x: v.x, y: v.y, z: v.z, normal }
    return normal
  })
  let minNormal = 1
  const a = new Vector3(),
    n = new Vector3()
  for (let f = 0; f < surface.faces.length; f++) {
    const t = surface.faces[f],
      at = 3 * f,
      indices = surface.indices
    let cached = history?.centres[f]
    if (cached && history) {
      for (let j = at; j < at + 3; j++)
        if (history.index[j] !== indices[j] || !unchanged[indices[j]]) {
          cached = undefined
          break
        }
    }
    // Keep positive as well as negative hits, in the original face order.
    if (history) {
      while (history.hits[cursor]?.[0] === f) {
        if (cached) collisions.push(history.hits[cursor])
        cursor++
      }
    }
    if (!cached) {
      query(f, collisions)
      const { point, normal } = body.nearest(middle(t))
      cached = { point, normal }
      if (history) history.centres[f] = cached
    }
    const p = cached
    t.getNormal(n)
    a.set(0, 0, 0)
    for (let j = 0; j < 3; j++) a.add(normals[surface.indices[3 * f + j]])
    const c = n.dot(p.normal),
      v = n.dot(a.normalize())
    if (c < 0.075) close.push({ face: f, here: p.point.clone(), normal: p.normal.clone() })
    if (v < 0.075) for (let j = 0; j < 3; j++) sensitive.add(3 * f + j)
    minNormal = Math.min(minNormal, c, v)
    if (c <= 0) centreFlips++
    if (v <= 0) nodeFlips++
    if (Math.min(c, v) <= 0) {
      reversed.push({ face: f, normal: (c <= v ? p.normal : a).clone() })
      inverted++
    }
  }
  if (history) {
    history.index = surface.indices.slice()
    history.hits = collisions.map(([f, k]) => [f, k])
  }
  return { collisions, close, sensitive, reversed, inverted, centreFlips, nodeFlips, minNormal }
}

// Linearize n · ((b-a) × (c-a)) in the current contact frame. A small
// positive area margin avoids hovering exactly edge-on. The solver must
// equilibrate again and independently pass all three orientation checks.
export function orientationPlanes(
  face: Triangle,
  rest: Triangle,
  normal: Vector3,
  constraints?: Vector3[][],
) {
  const x = vertices(face)
  const y = vertices(rest)
  if (normal.lengthSq() < 0.99) return []
  const opposing = rest.getNormal(new Vector3()).dot(normal) <= 0
  if (opposing && !constraints) return []
  const area = new Vector3().subVectors(x[1], x[0]).cross(x[2].clone().sub(x[0]))
  const shortage = 0.045 * area.length() - area.dot(normal)
  if (shortage <= 0) return []
  const grad = x.map((_, i) =>
    new Vector3().subVectors(x[(i + 1) % 3], x[(i + 2) % 3]).cross(normal),
  )
  // At a narrow concavity the normal at the centre can already oppose
  // a subdivided reference face. The old reference is then not a valid
  // bound. Restrict each corrective direction to the tangent cone of the
  // current unilateral constraints before requesting a positive area.
  if (opposing && constraints) {
    grad.forEach((g, i) => {
      for (let k = 0; k < 8; k++)
        for (const u of constraints[i]) g.addScaledVector(u, -Math.min(0, u.dot(g)))
      if (constraints[i].some((u) => g.dot(u) < -1e-6)) g.set(0, 0, 0)
    })
  }
  const denom = grad.reduce((s, g) => s + g.lengthSq(), 0)
  const planes: (Plane & { corner: number })[] = []
  grad.forEach((g, i) => {
    const size = g.length()
    if (size < 1e-8) return
    const n = g.divideScalar(size)
    const here = n.dot(x[i]) - n.dot(y[i])
    // Keep the registered surface feasible. Do not constrain a corner
    // already on the outward side of its rest plane.
    if (opposing) {
      const edge = Math.min(x[i].distanceTo(x[(i + 1) % 3]), x[i].distanceTo(x[(i + 2) % 3]))
      const step = Math.min(edge * 0.22, (size * shortage) / denom)
      if (step > 1e-6) planes.push({ corner: i, n, d: here + step })
    } else if (here < -1e-5)
      planes.push({ corner: i, n, d: Math.min(0, here + (size * shortage) / denom) })
  })
  return planes
}

// Keep the previously reached side of a narrow gap. If the fixed
// registration site says even the start of this phase was on the wrong
// side, the cloth has slid. Reproject the start before placing a guard.
// A separation plane remains in displacement coordinates of the rest mesh.
function medialPlane(x: Vector3, start: Vector3 | undefined, site: Projection, body: Surface) {
  const old = body.nearest(x)
  if (site.normal.dot(old.normal) >= 0) return
  const bisector = (p: Vector3) => {
    const n = p.clone().sub(site.point).normalize()
    const offset = p.clone().lerp(site.point, 0.5)
    const gap = (v: Vector3) => v.clone().sub(offset).dot(n)
    return { n, gap }
  }
  const base = bisector(old.point)
  const slack = base.gap(x)
  if (slack <= 1e-4) return
  if (start && base.gap(start) <= 0) {
    const near = body.nearest(start)
    const current = bisector(near.point)
    // Measure the buffer from the closer of the two valid positions.
    // The GPU's bounds are relative to x even though contact has moved.
    const atBase = current.gap(x),
      atStart = current.gap(start)
    if (near.normal.dot(site.normal) < 0 && Math.min(atBase, atStart) > 1e-4)
      return { n: current.n, d: 0.4 * Math.min(atBase, atStart) - atBase }
  }
  return { n: base.n, d: -0.6 * slack }
}

export function addSupports(
  supports: Contacts,
  rest: Surface,
  moved: Surface,
  body: Surface,
  audit: ReturnType<typeof examine>,
  extra: Map<number, Vector3>,
  separator?: 'margin' | 'normal',
  previous?: Vector3[],
) {
  let changes = 0
  const touched = audit.reversed.length ? new Uint8Array(moved.points.length) : undefined
  const add = (i: number, n: Vector3, d: number) => {
    const entry = supports[i].find((p) => !p.lip && p.n.dot(n) > 0.9999)
    if (entry && entry.d >= d - 1e-6) return
    if (entry) {
      entry.n = n
      entry.d = d
    } else supports[i].push({ n, d })
    if (touched) touched[i] = 1
    changes++
  }
  for (const [f, b] of audit.collisions) {
    const face = rest.faces[f],
      plane = separatingPlane(face, body.faces[b], separator)
    if (!plane) continue
    vertices(face).forEach((x, k) =>
      add(moved.indices[3 * f + k], plane.n, plane.d - x.dot(plane.n)),
    )
  }
  // A different digit can become the closest surface before actual
  // intersection. Retain the reference side of the medial bisector, only
  // if the registered and new body features are genuinely distinct.
  for (const { face, here, normal } of audit.close) {
    const x = middle(rest.faces[face])
    const k = 3 * face
    const t = moved.indices
    const start = previous
      ? middle(new Triangle(previous[t[k]], previous[t[k + 1]], previous[t[k + 2]]))
      : undefined
    const plane = medialPlane(x, start, { point: here, normal }, body)
    if (plane) for (let j = k; j < k + 3; j++) add(t[j], plane.n, plane.d)
  }
  // A vertex may change its closest digit without the centroid changing.
  for (const corner of audit.sensitive) {
    const id = moved.indices[corner],
      x = vertices(rest.faces[Math.floor(corner / 3)])[corner % 3]
    const plane = medialPlane(x, previous?.[id], body.nearest(moved.points[id]), body)
    if (plane) add(id, plane.n, plane.d)
  }
  // A refreshed body constraint takes precedence in the affected one-ring,
  // including both lips of an open seam. Use the common rest indices for
  // this test. Delaying *all* orientation corrections until the last body
  // contact settles makes a fingertip depend on the timing of a heel contact.
  if (touched) {
    const pending = changes ? new Uint8Array(rest.points.length) : undefined
    if (pending) {
      const t = moved.indices
      for (let i = 0; i < t.length; i += 3) {
        if (!touched[t[i]] && !touched[t[i + 1]] && !touched[t[i + 2]]) continue
        for (let k = i; k < i + 3; k++) pending[rest.indices[k]] = 1
      }
    }
    for (const { face, normal } of audit.reversed) {
      const j = 3 * face
      if (
        pending &&
        (pending[rest.indices[j]] || pending[rest.indices[j + 1]] || pending[rest.indices[j + 2]])
      )
        continue
      const original = rest.faces[face]
      const at = vertices(original)
      const sameSide = normal.dot(body.nearest(middle(original)).normal) >= 0
      // Try a coupled signed-area barrier first. Corner planes can
      // interfere with one another, so add them only if it is insufficient.
      if (sameSide && !extra.has(face)) {
        extra.set(face, normal.clone())
        changes++
        continue
      }
      const cones =
        sameSide && original.getNormal(new Vector3()).dot(normal) <= 0
          ? at.map((v, k) => {
              const id = moved.indices[3 * face + k]
              const delta = moved.points[id].clone().sub(v)
              const active = supports[id].filter((p) => delta.dot(p.n) - p.d < 0.01)
              return [body.nearest(v).normal, ...active.map((p) => p.n)]
            })
          : undefined
      const planes = orientationPlanes(moved.faces[face], original, normal, cones)
      for (const { corner, n, d } of planes) add(moved.indices[3 * face + corner], n, d)
    }
  }
  return changes
}
