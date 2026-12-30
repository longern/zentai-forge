import { Vector3 } from 'three'
import type { Block } from './template.ts'
import type { Pair, Surface } from './surface.ts'
import { merge } from './assemble.ts'
import type { Contacts, Plane } from './contact.ts'
import { localWitness, nearestFeasible, withTangent } from './projection.ts'
import { screens } from './criteria.ts'

const clearanceMm = 0.02

type Site = { sign: number; base: Vector3; planes: Plane[]; current: Vector3; continuous?: boolean }

// At the apex of a dart both triangles already use the *same paper
// vertex*. There is one degree of freedom, not two independent lips.
// Allow it a thin slab around the plane. All distinct corners stay
// strictly outside the slab, on opposite sides. Convexity then keeps
// the interiors disjoint while allowing them to meet at the apex.
const margin = (continuous: boolean) => (continuous ? -clearanceMm / 2 : clearanceMm)

// Use one separator for both faces. Moving its offset along the normal
// defines a 1D convex problem. Minimize the sum of squared corrections
// of the vertices, projected onto their existing cones. This avoids
// pulling either lip far along a wedge just to keep a fixed midpoint.
export function feasibleSeparator(sites: Site[], n: Vector3, requested: number) {
  let lo = requested,
    hi = requested
  const frames: {
    sign: number
    dir: Vector3
    offset: number
    planes: Plane[]
    current: Vector3
  }[] = []
  for (const { sign, base, planes, current, continuous = false } of sites) {
    const dir = n.clone().multiplyScalar(sign)
    const offset = dir.dot(base) - margin(continuous)
    const closest = nearestFeasible(current, planes)
    const witness =
      closest && closest.lengthSq() < screens.travelMaxMm ** 2 ? closest : localWitness(planes)
    if (!witness) return undefined
    const bound = sign * (offset + dir.dot(witness))
    if (sign > 0) lo = Math.min(lo, bound)
    else hi = Math.max(hi, bound)
    frames.push({ sign, dir, offset, planes, current })
  }
  const objective = (where: number) => {
    let loss = 0
    for (const { sign, dir, offset, planes, current } of frames) {
      const d = sign * where - offset
      const constraints = [...planes, { n: dir, d }]
      const q = nearestFeasible(current, constraints)
      if (!q || (q.lengthSq() >= screens.travelMaxMm ** 2 && !localWitness(constraints)))
        return { cost: Infinity, blocked: sign }
      loss += q.distanceToSquared(current)
    }
    return { cost: loss, blocked: 0 }
  }
  let target = requested,
    best = objective(target).cost
  for (const end of [lo, hi]) {
    const { cost } = objective(end)
    if (cost < best) {
      best = cost
      target = end
    }
  }
  // The feasible domains are half-lines. A positive-side failure
  // excludes every larger offset, and conversely for the other side.
  for (let k = 0; k < 32 && hi - lo > 1e-6; k++) {
    const a = lo + (hi - lo) / 3,
      b = hi - (hi - lo) / 3
    const x = objective(a)
    if (x.blocked) {
      if (x.blocked > 0) hi = a
      else lo = a
      continue
    }
    if (x.cost < best) {
      target = a
      best = x.cost
    }
    const y = objective(b)
    if (y.blocked) {
      if (y.blocked > 0) hi = b
      else lo = b
      continue
    }
    if (y.cost < best) {
      target = b
      best = y.cost
    }
    if (x.cost < y.cost) hi = b
    else lo = a
  }
  return Number.isFinite(best) ? target : undefined
}

// A separating plane is computed in the frame of the two *current*
// lips. Do not freeze that frame while either side has yet to move to
// a newly discovered body constraint. Other seams can proceed normally.
export function unsettledSites(
  weld: Uint16Array,
  rest: Vector3[],
  open: Vector3[],
  contacts: Contacts,
) {
  const pending = new Set<number>()
  const delta = new Vector3()
  contacts.forEach((row, i) => {
    if (!row.length) return
    delta.subVectors(open[i], rest[weld[i]])
    if (row.some((p) => !p.lip && delta.dot(p.n) < p.d - clearanceMm)) pending.add(weld[i])
  })
  return pending
}

// A spring can pull a free lip through the opposing panel. For actual
// crossings, seek a separator through the shared seam feature, without
// imposing a target spring length. Non-neighbours are never exempted.
function separator(shared: Vector3[], left: Vector3[], right: Vector3[]) {
  const o = shared[0].clone()
  if (shared.length === 2) {
    const axis = shared[1].clone().sub(o).normalize()
    o.lerp(shared[1], 0.5)
    const a = left[0].clone().sub(o).projectOnPlane(axis)
    const b = right[0].clone().sub(o).projectOnPlane(axis)
    const n = a.clone().normalize().sub(b.clone().normalize()).normalize()
    if (Math.min(a.dot(n), -b.dot(n)) < 1e-5) return
    return { n, o }
  }
  if (shared.length !== 1) return
  const rays = [
    ...left.map((x) => x.clone().sub(o).normalize()),
    ...right.map((x) => o.clone().sub(x).normalize()),
  ]
  // Maximise the smallest angular margin. The closest point on the hull
  // of four unit vectors lies on an edge or a triangular facet.
  let best = 1e-5,
    n: Vector3 | undefined
  function test(q: Vector3) {
    q.normalize()
    const margin = Math.min(...rays.map((x) => x.dot(q)))
    if (margin > best) {
      best = margin
      n = q
    }
  }
  for (let i = 0; i < 4; i++)
    for (let j = i + 1; j < 4; j++) {
      test(rays[i].clone().add(rays[j]))
      for (let k = j + 1; k < 4; k++) {
        const q = rays[i].clone().sub(rays[j]).cross(rays[i].clone().sub(rays[k]))
        test(q)
        test(q.clone().negate())
      }
    }
  if (n) return { n, o }
}

export function separateLips(
  block: Block,
  rest: Surface,
  open: Surface,
  hits: Pair[],
  contacts: Contacts,
  normals: Vector3[],
  reprojecting = false,
) {
  const centres = merge(block, open.points)
  const { triangles: t, sewn: w } = block
  const pending = reprojecting
    ? unsettledSites(block.weld, rest.points, open.points, contacts)
    : undefined
  let added = 0
  for (const [i, j] of hits) {
    const a = Array.from(w.subarray(i * 3, i * 3 + 3)),
      b = Array.from(w.subarray(j * 3, j * 3 + 3))
    const shared = a.filter((v) => b.includes(v))
    if (shared.length !== 1 && shared.length !== 2) continue
    if (pending && (a.some((v) => pending.has(v)) || b.some((v) => pending.has(v)))) continue
    const points = (v: number[]) => v.map((k) => centres[k])
    const plane = separator(
      points(shared),
      points(a.filter((v) => !shared.includes(v))),
      points(b.filter((v) => !shared.includes(v))),
    )
    if (!plane) continue
    const { n, o } = plane
    const sides = [
      [i, 1],
      [j, -1],
    ] as const
    const continuous = (site: number) =>
      (site === t[3 * i] || site === t[3 * i + 1] || site === t[3 * i + 2]) &&
      (site === t[3 * j] || site === t[3 * j + 1] || site === t[3 * j + 2])
    const sites = sides.flatMap(([face, sign]) =>
      [0, 1, 2].map((j) => {
        const corner = 3 * face + j
        const site = t[corner],
          joined = w[corner]
        return {
          sign,
          continuous: continuous(site),
          base: rest.points[joined],
          current: open.points[site].clone().sub(rest.points[joined]),
          planes: withTangent(normals[joined], contacts[site]),
        }
      }),
    )
    const offset = feasibleSeparator(sites, n, n.dot(o))
    if (offset === undefined) continue
    // Distinct lips are separated by at least 40 microns in float32.
    for (const [f, sign] of sides) {
      const dir = n.clone().multiplyScalar(sign)
      for (let k = 3 * f; k < 3 * f + 3; k++) {
        const site = t[k],
          d0 = sign * offset + margin(continuous(site))
        if (!shared.includes(w[k]) && dir.dot(open.points[site]) > d0) continue
        const d = d0 - dir.dot(rest.points[w[k]])
        const prior = contacts[site].find((x) => x.lip && x.n.dot(dir) > 0.9999)
        if (prior && prior.d >= d - 1e-6) continue
        if (prior) {
          prior.n = dir
          prior.d = d
        } else contacts[site].push({ n: dir, d, lip: true })
        added++
      }
    }
  }
  return added
}
