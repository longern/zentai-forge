import { Vector3 } from 'three'
import type { MeshData } from '../../engine/mesh.ts'
import { xyz } from '../../simulation/sewn/surface.ts'
import { extentConstraint } from './extent.ts'
import type { Mark } from './marks.ts'
import { auditSphere, type Chart } from './common.ts'

function dot(a: Float64Array, b: Float64Array) {
  let r = 0
  for (let i = 0; i < a.length; i++) r += a[i] * b[i]
  return r
}
function add(a: Float64Array, b: Float64Array, s: number) {
  for (let i = 0; i < a.length; i++) a[i] += s * b[i]
}
// Limited-memory quasi-Newton steps. Reject trial steps at the area
// barrier, including ones that cross the silhouette of a nearby limb.
function solve(n: number, energy: (x: Float64Array, g: Float64Array) => number) {
  let x = new Float64Array(n),
    dx = new Float64Array(n)
  let loss = energy(x, dx)
  if (!(loss > 1e-6 && Number.isFinite(loss))) return
  const start = loss
  const list: { s: Float64Array; y: Float64Array; rho: number; alpha: number }[] = []
  for (let it = 0; it < 65; it++) {
    const d = dx.slice()
    for (let i = list.length - 1; i >= 0; i--) {
      const h = list[i]
      h.alpha = dot(d, h.s) * h.rho
      add(d, h.y, -h.alpha)
    }
    const last = list.at(-1)
    const step = last ? 1 / (last.rho * dot(last.y, last.y)) : 1 / Math.sqrt(dot(d, d))
    for (let i = 0; i < n; i++) d[i] *= step
    for (const h of list) add(d, h.s, h.alpha - dot(d, h.y) * h.rho)
    const slope = dot(dx, d)
    if (!(slope > 1e-10)) break
    let a = 1,
      next = Infinity
    const v = x.slice(),
      g = new Float64Array(n)
    while (a > 1e-5) {
      v.set(x)
      add(v, d, -a)
      g.fill(0)
      next = energy(v, g)
      if (next <= loss - a * 0.0001 * slope) break
      a *= 0.5
    }
    if (a <= 1e-5) break
    const s = v.slice(),
      y = g.slice()
    add(s, x, -1)
    add(y, dx, -1)
    const sy = dot(s, y)
    if (sy > 1e-12) {
      if (list.length === 8) list.shift()
      list.push({ s, y, rho: 1 / sy, alpha: 0 })
    }
    x = v
    dx = g
    if (loss - next < start * 1e-8) {
      loss = next
      break
    }
    loss = next
  }
  if (loss < 0.99 * start && Number.isFinite(energy(x, dx))) return x
}

// Walk the closed oriented chart. For each design sample on the unit
// sphere, evaluate the worn position and the derivative of that position
// with respect to the chart direction. The exact overlay is rebuilt after
// the solve. This ray calculation only chooses a registration.
function walk(cloth: Chart, worn: Float32Array, p: Vector3[]) {
  const t = cloth.index,
    pos = xyz(worn, 1, 4)
  const opposite = new Int32Array(t.length).fill(-1)
  const unpaired = new Map<number, number>()
  const dual = Array.from({ length: t.length }, (_, i) => {
    const a = i - (i % 3),
      u = t[a + ((i + 1) % 3)],
      v = t[a + ((i + 2) % 3)]
    const key = p.length * v + u,
      k = unpaired.get(key)
    if (k !== undefined) {
      opposite[i] = k - (k % 3)
      opposite[k] = a
      unpaired.delete(key)
    } else unpaired.set(p.length * u + v, i)
    return new Vector3()
  })
  const refresh = () => {
    for (let i = 0; i < t.length; i++) {
      const a = i - (i % 3)
      dual[i].crossVectors(p[t[a + ((i + 1) % 3)]], p[t[a + ((i + 2) % 3)]])
    }
  }
  refresh()
  return {
    refresh,
    sample: (x: Vector3, i: number, y: Vector3, grad?: Vector3, acc?: Vector3[]) => {
      for (let j = 0; j < 512 && i >= 0; j++) {
        const a = dual[i].dot(x),
          b = dual[i + 1].dot(x),
          c = dual[i + 2].dot(x)
        const d = Math.min(a, b, c)
        if (d < -1e-14) {
          i = opposite[i + (a === d ? 0 : b === d ? 1 : 2)]
          continue
        }
        const factor = 1 / (a + b + c)
        if (!(factor > 0 && Number.isFinite(factor))) return -1
        if (!grad)
          y.set(0, 0, 0)
            .addScaledVector(pos[t[i]], a * factor)
            .addScaledVector(pos[t[i + 1]], b * factor)
            .addScaledVector(pos[t[i + 2]], c * factor)
        else {
          const q = y.dot(grad)
          const u = pos[t[i]].dot(grad) - q,
            v = pos[t[i + 1]].dot(grad) - q,
            w = pos[t[i + 2]].dot(grad) - q
          grad
            .set(0, 0, 0)
            .addScaledVector(dual[i], u * factor)
            .addScaledVector(dual[i + 1], v * factor)
            .addScaledVector(dual[i + 2], w * factor)
          if (acc) {
            acc[t[i]].addScaledVector(grad, -a * factor)
            acc[t[i + 1]].addScaledVector(grad, -b * factor)
            acc[t[i + 2]].addScaledVector(grad, -c * factor)
          }
        }
        return i
      }
      return -1
    },
  }
}

// Match the physical dimensions of compact emblems while allowing depth
// along their mean normal. Solve only for a continuous coordinate change on
// both charts. The body, cloth, stitches and material UVs are fixed.
export function preserve(
  mesh: Pick<MeshData, 'positions' | 'weld'>,
  body: Chart,
  cloth: Chart,
  worn: Float32Array,
  marks: Mark[],
) {
  if (!marks.length) return { body, cloth }
  const split = body.nodes.length / 3
  const t = new Uint32Array(body.index.length + cloth.index.length)
  t.set(body.index)
  t.set(
    Uint32Array.from(cloth.index, (i) => i + split),
    body.index.length,
  )
  const base = xyz(body.nodes).concat(xyz(cloth.nodes)),
    z = base.map((p) => p.clone())
  const { refresh, sample } = walk(cloth, worn, z.slice(split))
  const phys = base.map(() => new Vector3())
  mesh.weld.forEach((i, j) => phys[i].fromArray(mesh.positions, 3 * j).multiplyScalar(1000))
  xyz(worn, 1, 4).forEach((p, i) => (phys[i + split] = p))
  const size = z.length
  const active = new Set<number>()
  const groups = marks.map(({ normal, sites, length, curved }) => {
    const start = new Vector3()
    const points = sites.map((site) => {
      const idx = [0, 1, 2].map((k) => t[site.face * 3 + k])
      for (const j of idx) active.add(j)
      return { ...site, idx, face3: 0, x: new Vector3(), y: new Vector3(), gradient: new Vector3() }
    })
    return {
      normal,
      length,
      start,
      points,
      curved,
      extent: extentConstraint(points, length, curved),
    }
  })
  let origin = 0
  for (const group of groups)
    for (const point of group.points) {
      const {
        bary: w,
        idx: [a, b, c],
      } = point
      point.x
        .set(0, 0, 0)
        .addScaledVector(base[a], w[0])
        .addScaledVector(base[b], w[1])
        .addScaledVector(base[c], w[2])
      origin = sample(point.x, origin, point.y)
      if (origin < 0) return { body, cloth }
      for (let i = origin; i < origin + 3; i++) active.add(cloth.index[i] + split)
    }
  // A four-ring transition moves the surrounding base colour, with
  // everything beyond it still fixed to the physical registration.
  for (let h = 0; h < 4; h++) {
    const next = new Set<number>()
    for (let i = 0; i < t.length; i += 3)
      if (active.has(t[i]) || active.has(t[i + 1]) || active.has(t[i + 2])) {
        next.add(t[i])
        next.add(t[i + 1])
        next.add(t[i + 2])
      }
    next.forEach((k) => active.add(k))
  }
  const ids = Array.from(active)
  const ix = new Int32Array(size).fill(-1)
  ids.forEach((k, i) => (ix[k] = 3 * i))
  const scale = new Float64Array(size),
    area = new Float64Array(size)
  const tris: { a: number; b: number; c: number; det: number }[] = []
  const links: { a: number; b: number; weight: number }[] = []
  const cross = new Vector3(),
    u = new Vector3(),
    v = new Vector3()
  const determinant = (a: number, b: number, c: number) =>
    z[a].dot(cross.crossVectors(u.subVectors(z[b], z[a]), v.subVectors(z[c], z[a])))
  for (let i = 0; i < t.length; i += 3) {
    const a = t[i],
      b = t[i + 1],
      c = t[i + 2]
    if (ix[a] < 0 && ix[b] < 0 && ix[c] < 0) continue
    const det = determinant(a, b, c)
    const A = cross
      .crossVectors(u.subVectors(phys[b], phys[a]), v.subVectors(phys[c], phys[a]))
      .length()
    tris.push({ a, b, c, det })
    for (let j = 0; j < 3; j++) {
      const a = t[i + j],
        b = t[i + ((j + 1) % 3)]
      if (ix[a] < 0) continue
      const length = phys[a].distanceTo(phys[b])
      scale[a] += det
      area[a] += A
      links.push({ a, b, weight: 0.075 * Math.min(3, Math.max(0.25, 3 / length)) })
    }
  }
  for (const i of ids) scale[i] = Math.sqrt(scale[i] / area[i])
  const grad = base.map(() => new Vector3()),
    offset = base.map(() => new Vector3())
  let init = true
  const clothGrad = grad.slice(split)
  function energy(x: Float64Array, g: Float64Array) {
    for (const i of ids) {
      grad[i].set(0, 0, 0)
      const s = offset[i].fromArray(x, ix[i])
      z[i].copy(base[i]).addScaledVector(s, scale[i]).normalize()
    }
    let E = 0
    for (const { a, b, c, det } of tris) {
      const ratio = determinant(a, b, c) / det
      // The bounds apply to angular area relative to the already fitted
      // design chart. Drive the cost to infinity at either limit.
      const min = 0.34
      const l = (ratio - min) / (0.7 - min),
        r = (2.1 - ratio) / 0.7
      if (!(l > 0 && r > 0)) return Infinity
      if (l >= 1 && r >= 1) continue
      const y = Math.min(l, r)
      E += 2 * (y - 1 - Math.log(y))
      const ds = ((1 - 1 / y) * (l < r ? 1 / (0.7 - min) : -1 / 0.7)) / det
      grad[a].addScaledVector(cross.crossVectors(z[b], z[c]), ds)
      grad[b].addScaledVector(cross.crossVectors(z[c], z[a]), ds)
      grad[c].addScaledVector(cross.crossVectors(z[a], z[b]), ds)
    }
    refresh()
    let cursor = 0
    for (const { points, length, normal, start, curved, extent } of groups) {
      const centroid = new Vector3()
      for (const p of points) {
        p.x.set(0, 0, 0)
        for (let i = 0; i < 3; i++) p.x.addScaledVector(z[p.idx[i]], p.bary[i])
        const face = sample(p.x, init ? cursor : p.face3, p.y)
        if (face < 0) return Infinity
        cursor = p.face3 = face
        centroid.addScaledVector(u.subVectors(p.y, p.point), p.weight / length)
      }
      if (init) start.copy(centroid)
      centroid.sub(start)
      // Match the extent from all sides. A compact emblem also has
      // a well-defined front, along which depth is allowed to vary.
      const weight = curved ? 0.3 : 0.1
      const stiffness = curved ? 1 : 12
      E += weight * length * centroid.lengthSq() + extent(start)
      for (const p of points) {
        u.subVectors(p.y, p.point).addScaledVector(start, curved ? -0.65 : -0.35)
        const h = curved ? 0 : u.dot(normal)
        E += stiffness * p.weight * (u.lengthSq() - h * h)
        u.addScaledVector(normal, -h)
          .multiplyScalar(stiffness)
          .addScaledVector(centroid, weight)
          .multiplyScalar(p.weight)
          .add(p.gradient)
        if (sample(p.x, p.face3, p.y, u, clothGrad) < 0) return Infinity
        for (let k = 0; k < 3; k++) grad[p.idx[k]].addScaledVector(u, p.bary[k])
      }
    }
    init = false
    for (const i of ids) {
      const d = grad[i],
        s = offset[i],
        scale0 = scale[i]
      const factor = scale0 / u.copy(base[i]).addScaledVector(s, scale0).length()
      d.addScaledVector(z[i], -d.dot(z[i])).multiplyScalar(factor).addScaledVector(s, 0.045)
      E += 0.045 * s.lengthSq()
    }
    for (const { a, b, weight } of links) {
      u.subVectors(offset[a], offset[b])
      E += weight * u.lengthSq()
      grad[a].addScaledVector(u, weight)
      if (ix[b] >= 0) grad[b].addScaledVector(u, -weight)
    }
    for (const i of ids) grad[i].toArray(g, ix[i])
    return 0.5 * E
  }
  if (!solve(ids.length * 3, energy)) return { body, cloth }
  const nodes = new Float64Array(base.length * 3)
  nodes.set(body.nodes)
  nodes.set(cloth.nodes, body.nodes.length)
  for (const i of ids) z[i].toArray(nodes, 3 * i)
  const result = { ...body, nodes: nodes.subarray(0, body.nodes.length) }
  auditSphere(result)
  const second = { ...cloth, nodes: nodes.subarray(body.nodes.length) }
  auditSphere(second)
  return { body: result, cloth: second }
}
