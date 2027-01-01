import type { MeshData } from '../../engine/mesh.ts'
import { Surface, xyz } from '../../simulation/sewn/surface.ts'
import { fair } from './fair.ts'
import { adapt } from './subdivide.ts'
import { couple } from './tangent.ts'
import { side, type Chart } from './common.ts'

// Transport the material coordinates with the measured motion in the
// equilibrium solve. A nearest point is just a target, never the map.
export function transport(chart: Chart, initial: Float32Array, worn: Float32Array, stride = 4) {
  const { index: t, nodes: base } = chart
  const n = base.length / 3
  if (
    initial.length !== stride * n ||
    worn.length !== stride * n ||
    !initial.every(Number.isFinite) ||
    !worn.every(Number.isFinite)
  )
    throw Error('缺少这次试穿的布料位置')
  const shell = new Surface(xyz(initial, 1, stride), t)
  const moved = xyz(worn, 1, stride)
  const goal = base.slice()
  const rings = Array.from({ length: n }, () => [] as number[])
  const mass = new Float64Array(n)
  for (let i = 0; i < t.length; i += 3) {
    const d = side(base, 3 * t[i], 3 * t[i + 1], base, 3 * t[i + 2])
    for (let k = 0; k < 3; k++) {
      const j = t[i + k]
      rings[j].push(3 * t[i + ((k + 1) % 3)], 3 * t[i + ((k + 2) % 3)], d)
      mass[j] += d
    }
  }
  for (let i = 0; i < n; i++) {
    const { face, w } = shell.nearest(moved[i])
    const a = 3 * t[face * 3],
      b = 3 * t[face * 3 + 1],
      c = 3 * t[face * 3 + 2]
    for (let k = 0; k < 3; k++)
      goal[3 * i + k] = base[a + k] * w.x + base[b + k] * w.y + base[c + k] * w.z
    const s = Math.hypot(goal[3 * i], goal[3 * i + 1], goal[3 * i + 2])
    for (let k = 0; k < 3; k++) goal[3 * i + k] /= s
    mass[i] *= 2 / rings[i].length
  }
  return { nodes: register(base, goal, rings, mass), index: t }
}

// Block-coordinate descent on the sphere. Hold neighbours fixed so
// signed area is linear along each (unnormalized) trial step. A positive
// area barrier moves neighbours too. The entire arc stays in the same
// oriented fan, even if a target lies on the wrong side of a finger.
function register(
  base: Float64Array,
  goal: Float64Array,
  rings: number[][],
  mass: Float64Array,
  graph?: Float64Array[],
) {
  const u = base.slice()
  const n = mass.length
  const stride = 4
  const cache = new Float64Array(Math.max(...rings.map((a) => a.length / 3)) * stride)
  const loops = graph ? 30 : 28
  for (let loop = 0; loop < loops; loop++) {
    const relax = graph ? 0.022 : loop < 8 ? 0.14 : loop < 16 ? 0.035 : 0.005
    for (let q = 0; q < n; q++) {
      const v = loop % 2 ? q : n - 1 - q,
        i = 3 * v
      const radius = mass[v],
        k = radius * relax
      const x = u[i],
        y = u[i + 1],
        z = u[i + 2]
      // Orthonormal tangent basis at the current point.
      const inv = 1 / Math.sqrt(x * x + (Math.abs(z) < 0.8 ? y * y : z * z))
      const a = (Math.abs(z) < 0.8 ? y : -z) * inv,
        b = Math.abs(z) < 0.8 ? -x * inv : 0,
        c = Math.abs(z) < 0.8 ? 0 : x * inv
      const d = y * c - z * b,
        e = z * a - x * c,
        f = x * b - y * a
      let tx = goal[i],
        ty = goal[i + 1],
        tz = goal[i + 2]
      if (graph) {
        const l = graph[v],
          r = l[0]
        tx *= r
        ty *= r
        tz *= r
        for (let j = 1; j < l.length; j += 2) {
          const at = l[j],
            factor = l[j + 1]
          tx += u[at] * factor
          ty += u[at + 1] * factor
          tz += u[at + 2] * factor
        }
      }
      const w = x * tx + y * ty + z * tz
      let gx = a * tx + b * ty + c * tz,
        gy = d * tx + e * ty + f * tz
      let r = 0,
        xx = 1,
        yy = 1,
        xy = 0
      const ring = rings[v]
      for (let j = 0; j < ring.length; j += 3) {
        const p = ring[j],
          q = ring[j + 1]
        const dx = u[q] - u[p],
          dy = u[q + 1] - u[p + 1],
          dz = u[q + 2] - u[p + 2]
        const X = u[p + 1] * dz - u[p + 2] * dy,
          Y = u[p + 2] * dx - u[p] * dz,
          Z = u[p] * dy - u[p + 1] * dx
        const det = side(u, p, q, u, i)
        if (!(det > 0)) throw Error('布料对应点异常，无法转印')
        const alpha = (X * a + Y * b + Z * c) / det,
          beta = (X * d + Y * e + Z * f) / det
        const ratio = det / ((graph ? 0.65 : 0.62) * ring[j + 2])
        cache[r++] = alpha
        cache[r++] = beta
        cache[r++] = ratio
        cache[r++] = penalty(ratio)
        if (ratio < 1) {
          const gain = k * (1 - ratio)
          gx += gain * alpha
          gy += gain * beta
          xx += k * alpha * alpha + gain
          xy += k * alpha * beta
          yy += k * beta * beta + gain
        }
      }
      const D = xx * yy - xy * xy
      const m = (yy * gx - xy * gy) / D,
        l = (xx * gy - xy * gx) / D
      if (m * m + l * l < radius * 1e-20) continue
      const px = m * a + l * d,
        py = m * b + l * e,
        pz = m * c + l * f
      const dw = px * tx + py * ty + pz * tz
      let step = 1.25
      for (let j = 0; j < r; j += stride) {
        const delta = cache[j] * m + cache[j + 1] * l
        if (delta < 0) step = Math.min(step, -0.85 / delta)
      }
      for (let attempt = 0; attempt < 12; attempt++, step *= 0.5) {
        const norm = Math.sqrt(1 + step * step * (m * m + l * l))
        let diff = (w * (norm - 1)) / norm - (dw * step) / norm
        for (let j = 0; j < r; j += stride) {
          const next = (cache[j + 2] * (1 + step * (cache[j] * m + cache[j + 1] * l))) / norm
          diff += k * (penalty(next) - cache[j + 3])
        }
        if (diff <= 1e-18) {
          u[i] = (x + step * px) / norm
          u[i + 1] = (y + step * py) / norm
          u[i + 2] = (z + step * pz) / norm
          break
        }
      }
    }
  }
  return u
}
function penalty(x: number) {
  return x < 1 ? x - 1 - Math.log(x) : 0
}

// Both embeddings move. Express each vertex as its closest-face barycentre
// on the opposite surface. Penalise the jump in the first derivative of the
// address map across physical edges (unfolded locally without scaling).
export function refine(
  body: Chart,
  cloth: Chart,
  worn: Float32Array,
  mesh: Pick<MeshData, 'weld' | 'positions'>,
) {
  const src = new Float64Array(body.nodes.length)
  mesh.weld.forEach((v, i) => {
    for (let axis = 0; axis < 3; axis++) src[3 * v + axis] = 1000 * mesh.positions[3 * i + axis]
  })
  const A = new Surface(xyz(src), body.index)
  const points = xyz(worn, 1, 4)
  const refinement = adapt(body, cloth, A, points)
  const leaf = refinement?.detail.chart ?? cloth
  const lifted = refinement?.points ?? points
  const result = align(body, leaf, A, new Surface(lifted, leaf.index))
  const junctions = fair(result.body, result.cloth, A.points, lifted)
  if (!refinement) return { body: result.body, cloth: { ...result.cloth, junctions } }
  // Keep the physical topology as the public domain of the map. Only
  // the overlay uses the fitted child directions and their exact parents.
  return {
    body: result.body,
    cloth: {
      ...cloth,
      junctions,
      detail: { ...refinement.detail, chart: result.cloth },
    },
  }
}

function align(body: Chart, cloth: Chart, A: Surface, B: Surface) {
  const p = A.points.concat(B.points)
  const n = p.length,
    split = A.points.length
  const base = new Float64Array(n * 3)
  base.set(body.nodes)
  base.set(cloth.nodes, 3 * split)
  const t = new Uint32Array(body.index.length + cloth.index.length)
  t.set(body.index)
  for (let j = 0; j < cloth.index.length; j++) t[j + body.index.length] = cloth.index[j] + split
  const rings = Array.from({ length: n }, () => [] as number[])
  const mass = new Float64Array(n),
    area = new Float64Array(n)
  const edge = new Map<number, number>()
  const L = Array.from({ length: n }, () => new Map<number, number>())
  const diag = new Float64Array(n)
  for (let j = 0; j < t.length; j += 3) {
    const det = side(base, t[j] * 3, t[j + 1] * 3, base, t[j + 2] * 3)
    const a = p[t[j]],
      b = p[t[j + 1]],
      c = p[t[j + 2]]
    const norm = b.clone().sub(a).cross(c.clone().sub(a)).length()
    if (!(norm > 0 && det > 0)) throw Error('试穿表面有退化的三角面，已停止转印。')
    for (let k = 0; k < 3; k++) {
      const x = t[j + k],
        y = t[j + ((k + 1) % 3)],
        z = t[j + ((k + 2) % 3)]
      rings[x].push(y * 3, z * 3, det)
      mass[x] += det
      area[x] += norm
      edge.set(x * n + y, z)
    }
  }
  function row(indices: number[], w: number[], weight: number) {
    for (let j = 0; j < indices.length; j++) {
      const a = indices[j]
      const q = weight * w[j]
      diag[a] += q * w[j]
      const col = L[a]
      for (let k = 0; k < indices.length; k++)
        if (k !== j) {
          const b = indices[k]
          col.set(b, (col.get(b) ?? 0) - q * w[k])
        }
    }
  }
  // Normalise the least squares rows to physical mm². Smooth across
  // neighbouring faces and keep a weak tether to the transported seed
  // where two sides of a finger have ambiguous closest points.
  const sm = 0.105,
    reg = 0.004
  const sigma = Float64Array.from(mass, (m, i) => area[i] / m)
  // Where edges are very short compared with the air gap, neighbouring
  // body points can otherwise all aim at a single point of the fabric.
  // Diffuse just the offset field along the body and reproject onto the
  // cloth. The original body and the settled fabric never move.
  const targets = A.points.map((x) => B.nearest(x))
  const offsets = A.points.map((x, i) => targets[i].point.clone().sub(x))
  const scratch = A.points.map((x) => x.clone())
  const scale = 46 // twice the local triangle area in mm² at half strength
  for (let it = 0; it < 3; it++) {
    for (let i = 0; i < split; i++) {
      const r = rings[i],
        local = (area[i] * 3) / r.length
      if (local > scale * 10) continue
      const x = scratch[i].set(0, 0, 0)
      let sum = 0
      for (let j = 0; j < r.length; j += 3) {
        const k = r[j] / 3
        const w = 1 / Math.max(0.15, p[i].distanceTo(p[k]))
        sum += w
        x.addScaledVector(offsets[k], w)
      }
      x.multiplyScalar((0.975 * scale) / ((scale + local) * sum)).add(p[i])
    }
    for (let i = 0; i < split; i++) {
      if ((area[i] * 3) / rings[i].length > scale * 10) continue
      const hit = B.nearest(scratch[i])
      offsets[i].copy(hit.point).sub(p[i])
      if (it === 2) targets[i] = hit
    }
  }
  function match(
    indices: number[],
    weights: number[],
    m: number,
    hit: ReturnType<Surface['nearest']>,
    weight: number,
  ) {
    const { face, w } = hit
    const start = 3 * face + (indices[0] < split ? body.index.length : 0)
    const a = t[start],
      b = t[start + 1],
      c = t[start + 2]
    const r = w.x * sigma[a] + w.y * sigma[b] + w.z * sigma[c]
    const total = Math.sqrt(m * r)
    const ratio = Math.max(0.02, Math.min(1, 3 / Math.max(1, Math.abs(Math.log(m / r)))))
    indices.push(a, b, c)
    weights.push(-w.x, -w.y, -w.z)
    row(indices, weights, weight * ratio * total)
  }
  for (let i = 0; i < n; i++) {
    match([i], [1], sigma[i], i < split ? targets[i] : A.nearest(p[i]), i < split ? 0.25 : 1)
    diag[i] += reg * sigma[i]
  }
  // Each of the three degree-two sites gets the same weight as a worn
  // vertex. This gives the material interior a voice even if the design edge misses all three
  // corners. These rows guide the fit. Exact clipping follows in project.
  for (let j = body.index.length; j < t.length; j += 3) {
    const i = t[j],
      l = t[j + 1],
      k = t[j + 2]
    const center = p[i]
      .clone()
      .add(p[l])
      .add(p[k])
      .multiplyScalar(1 / 3)
    const m = (sigma[i] + sigma[l] + sigma[k]) / 3
    for (let s = 0; s < 3; s++) {
      const hit = A.nearest(center.clone().lerp(p[t[j + s]], 0.5))
      const w = [1 / 6, 1 / 6, 1 / 6]
      w[s] = 2 / 3
      match([i, l, k], w, m, hit, 1)
    }
  }
  for (const [id, k] of edge) {
    const i = Math.floor(id / n),
      j = id % n
    if (i >= j) continue
    const l = edge.get(j * n + i)
    if (l === undefined) throw Error('试穿表面没有闭合，已停止转印。')
    // Vanishing affine residual across an edge is equivalent to
    // matching gradients on the two locally unfolded triangles.
    const a = p[i],
      e = p[j].clone().sub(a)
    const c = p[k].clone().sub(a),
      d = p[l].clone().sub(a)
    const u = c.dot(e) / e.lengthSq(),
      v = d.dot(e) / e.lengthSq()
    const g = d.cross(e).length() / c.cross(e).length()
    const w = [1, -(1 - v + g * (1 - u)), -(v + g * u), g]
    const weight = Math.min(...[k, l, i, j].map((a) => sigma[a]))
    row([l, i, j, k], w, (sm * 2 * weight) / w.reduce((s, x) => s + x * x, 0))
  }
  for (let i = 0; i < n; i++) mass[i] *= 3 / rings[i].length
  const graph = () =>
    L.map((r, i) => {
      const res = new Float64Array(r.size * 2 + 1)
      res[0] = (reg * sigma[i]) / diag[i]
      let k = 1
      for (const [b, x] of r) {
        res[k++] = 3 * b
        res[k++] = x / diag[i]
      }
      return res
    })
  const charts = (nodes: Float64Array) => ({
    body: { ...body, nodes: nodes.subarray(0, split * 3) },
    cloth: { ...cloth, nodes: nodes.subarray(3 * split) },
  })
  // Fit positions first. Use the resulting overlaps to compare local
  // tangents, then fit again with both sets of constraints.
  const seed = register(base, base, rings, mass, graph())
  const coarse = charts(seed)
  couple(coarse.body, coarse.cloth, p, sigma, row)
  return charts(register(seed, base, rings, mass, graph()))
}
