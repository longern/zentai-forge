import { traceNet, verifyRims } from './traceNet.ts'
import { width, height } from '../engine/atlas.ts'
import paths from '../engine/paths.json' with { type: 'json' }
import regions from '../engine/regions.json' with { type: 'json' }
import { nextCorner } from '../cut/mapping.ts'
import { boundaryRuns, bodyPath } from '../cut/seams.ts'
import { torso } from './sections.ts'
import type { Pattern } from './pattern.ts'

// Displacements of a coarse control lattice in mm. The objective contains
// local material gradients, seam increments and integral body sections.
// Matrix-free conjugate gradients on the regularised normal equations.
type Row = Map<number, number>
function add(row: Row, j: number, d: number) {
  row.set(j, (row.get(j) ?? 0) + d)
}
function system(n: number) {
  const rhs = new Float64Array(n),
    diag = new Float64Array(n).fill(0.0001)
  const terms: { ids: number[]; coeff: number[]; weight: number }[] = []
  function term(row: Row, target: number, weight: number) {
    const ids = [...row.keys()],
      coeff = [...row.values()]
    terms.push({ ids, coeff, weight })
    row.forEach((v, j) => {
      rhs[j] += weight * target * v
      diag[j] += weight * v * v
    })
  }
  function solve() {
    const x = new Float64Array(n),
      d = new Float64Array(n),
      y = new Float64Array(n)
    const norm = () => rhs.reduce((s, v, j) => s + (v * v) / diag[j], 0)
    let rr = norm()
    const stop = Math.max(1e-15, rr * 1e-12)
    for (let i = 0; i < n; i++) d[i] = rhs[i] / diag[i]
    for (let step = 0; step < 220 && rr > stop; step++) {
      for (let i = 0; i < n; i++) y[i] = 0.0001 * d[i]
      for (const { ids, coeff, weight } of terms) {
        let value = 0
        for (let k = 0; k < ids.length; k++) value += coeff[k] * d[ids[k]]
        for (let k = 0; k < ids.length; k++) y[ids[k]] += value * weight * coeff[k]
      }
      const a = rr / d.reduce((s, v, j) => s + v * y[j], 0)
      for (let j = 0; j < n; j++) {
        x[j] += a * d[j]
        rhs[j] -= a * y[j]
      }
      const next = norm()
      for (let j = 0; j < n; j++) d[j] = rhs[j] / diag[j] + (next / rr) * d[j]
      rr = next
    }
    return x
  }
  return { term, solve }
}

export function grade(
  p: Pattern,
  mmPerPixel = 1.25,
  reduction = 8,
  boundary: 'outline' | 'trace' = 'outline',
) {
  if (
    !Number.isFinite(mmPerPixel) ||
    mmPerPixel <= 0 ||
    !Number.isFinite(reduction) ||
    reduction < 0 ||
    reduction >= 100
  )
    throw Error('放码比例或缩量无效')
  const { mesh, triangles, island, pieces } = p
  const { uv, index, rasterUV, positions, values } = mesh
  const base = mesh.block ?? mesh
  // Undo the two opposing anti-aliasing offsets in tools/refine.py. The
  // traced perimeter is a provisional stitch line, not an added allowance.
  const print = Float64Array.from(
    uv,
    (v, i) => (v + (rasterUV[i] - v) * (0.036 / 0.091)) * (i % 2 ? height : width) * mmPerPixel,
  )
  const rest = boundary === 'trace' ? traceNet(p, print, mmPerPixel) : print
  // Keep both sides and the run order identical to the standard cut inspector.
  const names = Object.keys(regions)
  const order = pieces.map((part) => names.indexOf(part.name))
  const cut = {
    width,
    height,
    body: Uint16Array.from(triangles),
    piece: Uint16Array.from(island, (i) => order[i]),
    uv: Float32Array.from({ length: index.length * 2 }, (_, i) => uv[2 * index[i >> 1] + (i % 2)]),
  }
  const runs = boundaryRuns(cut)
  const step = 55 * mmPerPixel
  const nodes = new Map<number, number>()
  const cells = new Map<number, { ids: number[]; area: number; dx: number; dy: number }>()
  const support: { ids: number[]; weights: number[] }[] = []
  for (let i = 0; i < index.length; i++) {
    const v = index[i]
    if (support[v]) continue
    const a = rest[2 * v] / step,
      b = rest[2 * v + 1] / step,
      x = Math.floor(a),
      y = Math.floor(b)
    const root = (island[Math.floor(i / 3)] * 64 + y) * 64 + x
    let cell = cells.get(root)
    if (!cell) {
      const ids = [root, root + 1, root + 64, root + 65].map((k) => {
        if (!nodes.has(k)) nodes.set(k, 2 * nodes.size)
        return nodes.get(k)!
      })
      cell = { ids, area: 0, dx: 0, dy: 0 }
      cells.set(root, cell)
    }
    const u = a - x,
      w = b - y
    support[v] = {
      ids: cell.ids,
      weights: [(1 - u) * (1 - w), u * (1 - w), (1 - u) * w, u * w],
    }
  }
  const lookup = new Map(Array.from(cells.values(), (cell) => [cell.ids[0], cell]))
  const { term, solve } = system(nodes.size * 2)
  // Compare the same warp and weft directions on the two fitted bodies.
  // Integrate by paper area, so fine subdivisions don't acquire extra weight.
  for (let f = 0; f < island.length; f++) {
    const i = f * 3,
      a = index[i],
      b = index[i + 1],
      c = index[i + 2]
    const x = rest[b * 2] - rest[a * 2],
      y = rest[b * 2 + 1] - rest[a * 2 + 1],
      u = rest[c * 2] - rest[a * 2],
      v = rest[c * 2 + 1] - rest[a * 2 + 1]
    const area = (u * y - x * v) / 2
    if (!(area > 0)) throw Error('基准版型三角形退化')
    const span = (q: Float32Array, s: number, t: number) => {
      let sum = 0
      for (let j = 0; j < 3; j++)
        sum += ((q[3 * b + j] - q[3 * a + j]) * s + (q[3 * c + j] - q[3 * a + j]) * t) ** 2
      return Math.sqrt(sum)
    }
    const dx = span(positions, v, -y) / span(base.positions, v, -y) - 1
    const dy = span(positions, -u, x) / span(base.positions, -u, x) - 1
    for (const j of [a, b, c]) {
      const h = support[j].ids[0]
      const cell = lookup.get(h)!
      cell.area += area / 3
      cell.dx += (dx * area) / 3
      cell.dy += (dy * area) / 3
    }
  }
  for (const { ids, area, dx, dy } of cells.values()) {
    for (const [a, b, h] of [
      [0, 1, 0],
      [2, 3, 0],
      [0, 2, 1],
      [1, 3, 1],
    ]) {
      for (let d = 0; d < 2; d++) {
        const row: Row = new Map([
          [ids[b] + d, 1],
          [ids[a] + d, -1],
        ])
        term(
          row,
          d === h ? (step * (h ? dy : dx)) / area : 0,
          Math.max(0.02, area / (2 * step * step)) * (d === h ? 1 : 0.45),
        )
      }
    }
  }
  const equation = (row: Row, coords: number[], fractions: number[], sign = 1, q = rest) => {
    let x = 0,
      y = 0
    coords.forEach((v, k) => {
      x += fractions[k] * q[2 * v]
      y += fractions[k] * q[2 * v + 1]
    })
    const len = Math.hypot(x, y)
    if (len > 1e-9)
      coords.forEach((v, k) => {
        const { ids, weights } = support[v]
        ids.forEach((id, j) => {
          const w = (sign * fractions[k] * weights[j]) / len
          add(row, id, w * x)
          add(row, id + 1, w * y)
        })
      })
    return len
  }
  // Match changes in paired seam lengths. Never silently erase a mismatch
  // that was already in the block, nor scale a panel to fit the roll width.
  for (const run of runs) {
    const row: Row = new Map()
    run.edges.forEach((i, j) =>
      equation(row, [index[i], index[nextCorner(i)]], [1, -1], j % 2 ? -1 : 1),
    )
    term(row, 0, 2)
  }
  const sections = torso.map((key) => {
    const row: Row = new Map()
    const spans = paths[key].map(([f, a, b, c, d, e, g]) => ({
      v: [index[3 * f], index[3 * f + 1], index[3 * f + 2]],
      w: [a - d, b - e, c - g],
    }))
    const start = spans.reduce((s, z) => s + equation(row, z.v, z.w), 0)
    const target = values[key] * 10 * (1 - reduction / 100)
    const increment = (values[key] - base.values[key]) * 10 * (1 - reduction / 100)
    term(row, increment, 30)
    return { key, start, target, increment, spans }
  })
  const shift = solve()
  // Active area constraints on the SAME lattice. A small triangle crossing
  // a cell boundary can invert even when the four control corners don't.
  // Project the control displacement along the signed-area differential.
  const flat = rest.slice()
  for (let pass = 0; ; pass++) {
    for (let i = 0; i < flat.length; i++) {
      const { ids, weights } = support[i >> 1]
      flat[i] = rest[i] + ids.reduce((s, j, k) => s + weights[k] * shift[j + (i % 2)], 0)
    }
    // Lattice strain changes the direction of each measured segment. Correct
    // the nonlinear length residual before the last orientation check. This
    // projects the requested increment only, never the absolute size error.
    if (boundary === 'trace' && pass < 5) {
      let changed = false
      for (const { spans, start, increment } of sections) {
        const row: Row = new Map()
        const length = spans.reduce((s, z) => s + equation(row, z.v, z.w, 1, flat), 0)
        const delta = start + increment - length
        if (Math.abs(delta) < 0.05) continue
        const square = [...row.values()].reduce((s, x) => s + x * x, 0)
        if (square < 1e-12) continue
        row.forEach((v, k) => {
          shift[k] += (0.65 * delta * v) / square
        })
        changed = true
      }
      if (changed) continue
    }
    let violated = 0
    for (let i = 0; i < index.length; i += 3) {
      const a = 2 * index[i],
        b = 2 * index[i + 1],
        c = 2 * index[i + 2]
      const area = (q: Float64Array) =>
        (q[c] - q[a]) * (q[b + 1] - q[a + 1]) - (q[c + 1] - q[a + 1]) * (q[b] - q[a])
      const old = area(rest),
        now = area(flat)
      if (now >= 0.15 * old) continue
      if (!Number.isFinite(now) || pass >= 16) throw Error('放码出现翻面，已停止试缝。请核对尺寸。')
      violated++
      const row: Row = new Map()
      for (const [j, l, r] of [
        [a, b, c],
        [b, c, a],
        [c, a, b],
      ]) {
        const { ids, weights } = support[j >> 1]
        ids.forEach((id, k) => {
          add(row, id, weights[k] * (flat[r + 1] - flat[l + 1]))
          add(row, id + 1, weights[k] * (flat[l] - flat[r]))
        })
      }
      const square = [...row.values()].reduce((s, v) => s + v * v, 0)
      if (square > 0)
        row.forEach((v, k) => {
          shift[k] += ((0.3 * old - now) * v) / square
        })
    }
    if (!violated) break
  }
  if (boundary === 'trace') verifyRims(flat, index, runs)
  const length = (i: number) => {
    const a = 2 * index[i],
      b = 2 * index[nextCorner(i)]
    return Math.hypot(flat[a] - flat[b], flat[a + 1] - flat[b + 1])
  }
  const seams = runs.map((r) => {
    const a = names[r.a],
      b = names[r.b]
    let left = 0,
      right = 0
    for (let j = 0; j < r.edges.length; j += 2) {
      left += length(r.edges[j])
      right += length(r.edges[j + 1])
    }
    const chord = 10 * bodyPath(mesh, r).chordCm
    return {
      a,
      b,
      left,
      right,
      chord,
      loop: r.closed,
      mismatch: Math.max(left, right) / Math.min(left, right) - 1,
    }
  })
  const rings = sections.map(({ spans, ...z }) => {
    const actual = spans.reduce(
      (sum, { v, w }) =>
        sum +
        Math.hypot(...[0, 1].map((d) => v.reduce((q, i, k) => q + flat[i * 2 + d] * w[k], 0))),
      0,
    )
    return { ...z, actual }
  })
  return { flat, rest, boundary, runs, seams, rings, mmPerPixel, reduction }
}
export type Grade = ReturnType<typeof grade>
