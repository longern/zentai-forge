import { stations, type Station } from '../cut/registration.ts'
import { nextCorner } from '../cut/mapping.ts'
import type { BoundaryRun } from '../cut/seams.ts'
import { traces, type SheetTraces } from '../cut/traces.ts'
import regions from '../engine/regions.json' with { type: 'json' }
import type { Pattern } from './pattern.ts'

type Point = [number, number]
// A distance sample every ~1 source pixel, using the convex hull length
// as an upper bound. Z closes the already coincident ends in this atlas.
export function samples(d: string) {
  const out: Point[] = []
  for (const s of d.match(/[MLC][^MLCZ]+/g) ?? []) {
    const v = s.slice(1).trim().split(/[ ,]+/).map(Number)
    const [x, y] = out.at(-1) ?? [0, 0]
    const [a, b, c, e, u, w] = v
    if (s[0] === 'M') out.push([a, b])
    else if (s[0] === 'L') {
      const n = Math.ceil(Math.hypot(x - a, y - b))
      for (let i = 1; i <= n; i++) out.push([x + ((a - x) * i) / n, y + ((b - y) * i) / n])
    } else {
      const n = Math.ceil(
        Math.hypot(x - a, y - b) + Math.hypot(a - c, b - e) + Math.hypot(c - u, e - w),
      )
      for (let i = 1; i <= n; i++) {
        const t = i / n,
          r = 1 - t
        out.push([
          x * r ** 3 + 3 * a * r * r * t + 3 * c * r * t * t + u * t ** 3,
          y * r ** 3 + 3 * b * r * r * t + 3 * e * r * t * t + w * t ** 3,
        ])
      }
    }
  }
  return out
}
function nearest(ps: Point[], x: number, y: number) {
  const d = ([a, b]: Point) => (a - x) ** 2 + (b - y) ** 2
  return ps.reduce((p, q) => (d(p) < d(q) ? p : q))
}
// Regularized thin-plate interpolation extends rim displacements through
// each piece. The affine tail preserves rigid changes of scale/orientation.
function fit(rows: Station[]) {
  const n = rows.length,
    m = n + 3
  function basis(x: number, y: number) {
    const b = rows.map(([u, v]) => {
      const r = (u - x) ** 2 + (v - y) ** 2
      return r ? 0.5 * r * Math.log(r) : 0
    })
    return [...b, 1, x, y]
  }
  const A = rows.map(([x, y, u, v], i) => {
    const b = basis(x, y)
    b[i] += 120
    return [...b, u - x, v - y]
  })
  for (let k = 0; k < 3; k++) A.push([...rows.map((r) => (k === 0 ? 1 : r[k - 1])), 0, 0, 0, 0, 0])
  for (let i = 0; i < m; i++) {
    let k = i
    for (let j = i + 1; j < m; j++) if (Math.abs(A[j][i]) > Math.abs(A[k][i])) k = j
    const row = A[k],
      diag = row[i]
    if (Math.abs(diag) < 1e-16) throw Error('缝线对位点不足或重复')
    A[k] = A[i]
    A[i] = row
    for (let j = i; j < m + 2; j++) row[j] /= diag
    for (let j = 0; j < m; j++)
      if (i !== j) {
        const h = A[j][i]
        for (let l = i; l < m + 2; l++) A[j][l] -= h * row[l]
      }
  }
  return (x: number, y: number): Point => {
    let a = x,
      b = y
    basis(x, y).forEach((v, i) => {
      a += A[i][m] * v
      b += A[i][m + 1] * v
    })
    return [a, b]
  }
}

export function traceWarp(id: keyof SheetTraces) {
  const right = id.endsWith('-R')
  const rim = samples(regions[id]),
    lines = samples(Object.values(traces[id]).join(' '))
  const marks = stations[id[0]].flatMap(([x, y, u, v]): Station[] => {
    const reflect: Station = [1174 - x, y, 1174 - u, v]
    if (right) return [reflect]
    if (id === 'M' && x !== 587) return [[x, y, u, v], reflect]
    return [[x, y, u, v]]
  })
  const rows = marks.map(([x, y, u, v]): Station => [
    ...nearest(rim, x, y),
    ...nearest(lines, u, v),
  ])
  // No visible lower palm contour. Estimate the wrist edge from the
  // inset of the four fingertip marks, leaving it out of the ink layer.
  if (id.startsWith('C-')) {
    const inset = rows.reduce((s, [, y, , v]) => s + v - y, 0) / rows.length
    for (const [x, y] of [
      [296, 571],
      [414, 555],
      [390, 621],
      [382, 657],
      [326, 640],
    ]) {
      const u = x + ((355 - x) * inset) / 65,
        v = y + ((571 - y) * inset) / 80
      rows.push(right ? [1174 - x, y, 1174 - u, v] : [x, y, u, v])
    }
  }
  return fit(rows)
}

export function traceNet(p: Pattern, rest: Float64Array, scale: number) {
  const warps = p.pieces.map((piece) => traceWarp(piece.name as keyof SheetTraces))
  const adjusted = new Float64Array(rest.length)
  const seen = new Uint8Array(rest.length / 2)
  p.mesh.index.forEach((v, i) => {
    if (seen[v]) return
    seen[v] = 1
    const warp = warps[p.island[Math.floor(i / 3)]]
    const [x, y] = warp(rest[v * 2] / scale, rest[v * 2 + 1] / scale)
    adjusted[2 * v] = x * scale
    adjusted[2 * v + 1] = y * scale
  })
  // Long narrow triangles approximate a curve by a chord. A smooth warp
  // can still turn that chord through the third vertex. Project only those
  // elements onto a positive signed-area constraint, preserving their centre.
  // Rendering splits vertices at attribute seams. A single paper point must
  // receive one correction even when it occurs under multiple draw indices.
  // Only XY is shared here; the cloth solver still keeps the slit lips apart.
  const paper = new Map<string, number>()
  const canonical = Uint32Array.from(seen, (_, v) => {
    const key = rest[v * 2] + ',' + rest[v * 2 + 1]
    if (!paper.has(key)) paper.set(key, v)
    return paper.get(key)!
  })
  const idx = Uint32Array.from(p.mesh.index, (i) => canonical[i])
  const goal = adjusted.slice()
  adjusted.set(rest)
  const steps = 6
  for (let stage = 0; stage < steps; stage++) {
    for (let i = 0; i < adjusted.length; i++) adjusted[i] += (goal[i] - rest[i]) / steps
    for (let pass = 0; ; pass++) {
      let bad = 0
      // Prevent a short edge from reversing along its original tangent at a
      // tight turn. A positive triangle area alone does not guarantee that.
      for (let i = 0; i < idx.length; i++) {
        const a = idx[i] * 2,
          b = idx[i % 3 === 2 ? i - 2 : i + 1] * 2
        const x = rest[b] - rest[a],
          y = rest[b + 1] - rest[a + 1]
        const ratio =
          (x * (adjusted[b] - adjusted[a]) + y * (adjusted[b + 1] - adjusted[a + 1])) /
          (x * x + y * y)
        if (ratio >= 0.08) continue
        const step = (0.16 - ratio) * 0.5
        adjusted[b] += step * x
        adjusted[b + 1] += step * y
        adjusted[a] -= step * x
        adjusted[a + 1] -= step * y
        bad++
      }
      for (let i = 0; i < idx.length; i += 3) {
        const a = idx[i] * 2,
          b = idx[i + 1] * 2,
          c = idx[i + 2] * 2
        const twice = (q: Float64Array) =>
          (q[c] - q[a]) * (q[b + 1] - q[a + 1]) - (q[b] - q[a]) * (q[c + 1] - q[a + 1])
        const before = twice(rest),
          now = twice(adjusted)
        if (now >= 0.2 * before) continue
        bad++
        const q = adjusted
        const gradient = [
          q[c + 1] - q[b + 1],
          q[b] - q[c],
          q[a + 1] - q[c + 1],
          q[c] - q[a],
          q[b + 1] - q[a + 1],
          q[a] - q[b],
        ]
        const step = (0.28 * before - now) / gradient.reduce((s, x) => s + x * x, 0)
        for (const [j, k] of [a, b, c].entries()) {
          q[k] += gradient[j * 2] * step
          q[k + 1] += gradient[j * 2 + 1] * step
        }
      }
      if (!bad) break
      if (pass >= 160) throw Error('内线对位会导致纸样翻面，已停止试缝。')
    }
  }
  return Float64Array.from(adjusted, (_, i) => adjusted[2 * canonical[i >> 1] + (i % 2)])
}

// A positive determinant on every element does not rule out crossing
// non-adjacent edges. Test proper intersections on each paper panel. Shared
// endpoints and coincident slit lips are expected and are not intersections.
export function verifyRims(
  flat: Float64Array,
  index: Pattern['mesh']['index'],
  runs: BoundaryRun[],
) {
  const segments = runs.flatMap((run) =>
    run.edges.map((e, i) => {
      const a = index[e] * 2,
        b = index[nextCorner(e)] * 2
      return {
        a,
        b,
        piece: i % 2 ? run.b : run.a,
        lo: Math.min(flat[a], flat[b]),
        hi: Math.max(flat[a], flat[b]),
      }
    }),
  )
  segments.sort((x, y) => x.piece - y.piece || x.lo - y.lo)
  function side(a: number, b: number, c: number) {
    return (
      (flat[b] - flat[a]) * (flat[c + 1] - flat[a + 1]) -
      (flat[b + 1] - flat[a + 1]) * (flat[c] - flat[a])
    )
  }
  for (let i = 0; i < segments.length; i++) {
    const { piece, a, b, hi } = segments[i]
    for (let j = i + 1; j < segments.length; j++) {
      const { a: c, b: d, piece: other, lo } = segments[j]
      if (other !== piece || lo > hi) break
      if (side(a, b, c) * side(a, b, d) < -1e-9 && side(c, d, a) * side(c, d, b) < -1e-9)
        throw Error('内线拟合后存在交叉边，已停止试缝。')
    }
  }
}
