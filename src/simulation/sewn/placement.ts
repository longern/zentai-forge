import type { Block } from './template.ts'

export type XY = [number, number]
export type Outline = { name: string; ids: number[]; net: XY[] }
export const edgeGap = 2

export function outlines(b: Block, paper: Float64Array): Outline[] {
  if (paper.length !== 2 * b.paperNodes || !paper.every(Number.isFinite))
    throw Error('纸样坐标无效')
  const owner = new Int32Array(b.paperNodes).fill(-1)
  b.triangles.forEach((v, i) => {
    const id = b.panel[Math.floor(i / 3)]
    if (owner[v] !== -1 && owner[v] !== id) throw Error('裁片边界不独立')
    owner[v] = id
  })
  const adjacent = new Map<number, number[]>()
  const start = new Int32Array(b.panels.length).fill(-1)
  function link(i: number, j: number) {
    if (owner[i] === -1 || owner[i] !== owner[j] || i === j) throw Error('缝线跨片或退化')
    if (!adjacent.has(i)) adjacent.set(i, [])
    adjacent.get(i)!.push(j)
    start[owner[i]] = i
  }
  for (const { points: q } of b.seams)
    for (let j = 2; j < q.length; j++) {
      link(q[j - 2], q[j])
      link(q[j], q[j - 2])
    }
  const result = b.panels.map((name, k) => {
    const ids: number[] = []
    let prev = -1,
      i = start[k]
    do {
      const pair = adjacent.get(i)
      if (!pair || pair.length !== 2 || pair[0] === pair[1]) throw Error('净线没有围成独立闭环')
      ids.push(i)
      adjacent.delete(i)
      const next = pair[0] === prev ? pair[1] : pair[0]
      prev = i
      i = next
    } while (i !== start[k])
    const net = ids.map((j): XY => [paper[2 * j], paper[2 * j + 1]])
    return { name, ids, net }
  })
  if (adjacent.size) throw Error('存在未处理的净线')
  return result
}

export function limits(path: XY[]) {
  let left = Infinity,
    right = -Infinity,
    top = Infinity,
    bottom = -Infinity
  for (const [x, y] of path) {
    left = Math.min(left, x)
    right = Math.max(right, x)
    top = Math.min(top, y)
    bottom = Math.max(bottom, y)
  }
  return { left, right, top, bottom }
}
export function translate(path: XY[], [u, v]: XY): XY[] {
  return path.map(([x, y]) => [x + u, y + v])
}

export function far(a: ReturnType<typeof limits>, b: ReturnType<typeof limits>, d: number) {
  return (
    a.left - b.right > d || b.left - a.right > d || a.top - b.bottom > d || b.top - a.bottom > d
  )
}

type Layout = { net: XY[]; cut: XY[]; shift: XY }

// Translate whole panels. At the cutting stage the net lines are disjoint.
// A custom grade may already overlap: take the separating direction from
// the corresponding point and edge on the ungraded pattern. Use the worse
// *graded* endpoint along this axis, so the whole graded edge clears it.
// The caller always rechecks the resulting polygons before accepting them.
export function arrange(pieces: Layout[], min: number, sheet: XY, reference?: Outline[]) {
  const rows: number[] = []
  const box = pieces.map((p) => limits(p.cut))
  const limit = Math.max(35, 2 * min)
  const reach = min + 2 * limit
  for (const [i, p] of pieces.entries())
    for (const [j, q] of pieces.entries()) {
      if (i === j || far(box[i], box[j], reach)) continue
      const origin = reference?.[j].net ?? q.net
      for (let k = 0; k < p.net.length; k++) {
        const [x, y] = p.net[k],
          [x0, y0] = reference?.[i].net[k] ?? p.net[k]
        for (let m = 0, prev = q.net.length - 1; m < q.net.length; prev = m++) {
          const a = q.net[prev],
            b = q.net[m]
          if (
            Math.abs(x - a[0]) > reach + Math.abs(b[0] - a[0]) ||
            Math.abs(y - a[1]) > reach + Math.abs(b[1] - a[1])
          )
            continue
          const start = origin[prev],
            end = origin[m]
          const dx = end[0] - start[0],
            dy = end[1] - start[1],
            u = x0 - start[0],
            v = y0 - start[1]
          const t = Math.max(0, Math.min(1, (u * dx + v * dy) / (dx * dx + dy * dy)))
          const ex = u - t * dx,
            ey = v - t * dy,
            d = Math.hypot(ex, ey)
          if (d < 1e-7) continue
          const nx = ex / d,
            ny = ey / d
          const clearance = reference
            ? Math.min((x - a[0]) * nx + (y - a[1]) * ny, (x - b[0]) * nx + (y - b[1]) * ny)
            : d
          if (clearance <= reach) rows.push(i, j, nx, ny, min - clearance)
        }
      }
    }
  const fit = (x: number, a: number, b: number) => Math.max(a, Math.min(b, x))
  for (let it = 0; it < 100; it++) {
    let delta = 0
    for (let k = 0; k < rows.length; k += 5) {
      const a = pieces[rows[k]].shift,
        b = pieces[rows[k + 1]].shift
      const nx = rows[k + 2],
        ny = rows[k + 3]
      const d = rows[k + 4] - nx * (a[0] - b[0]) - ny * (a[1] - b[1])
      if (d <= 1e-6) continue
      delta = Math.max(delta, d)
      a[0] += (nx * d) / 2
      a[1] += (ny * d) / 2
      b[0] -= (nx * d) / 2
      b[1] -= (ny * d) / 2
    }
    for (let j = 0; j < box.length; j++) {
      const s = pieces[j].shift,
        b = box[j]
      const x = fit(s[0], edgeGap - b.left, sheet[0] - edgeGap - b.right)
      const y = fit(s[1], edgeGap - b.top, sheet[1] - edgeGap - b.bottom)
      const c = Math.min(1, limit / Math.max(0.001, Math.hypot(x, y)))
      delta = Math.max(delta, Math.abs(s[0] - x * c), Math.abs(s[1] - y * c))
      s[0] = x * c
      s[1] = y * c
    }
    if (delta < 1e-5) break
  }
}

// Only for newly graded nets. Keep all material vertices in a panel in
// lockstep, including interior points and both sides of a dart.
function separatePanels(b: Block, paper: Float64Array<ArrayBuffer>, standard: Float64Array) {
  const sheet: XY = [1200 * b.mmPerPixel, 1600 * b.mmPerPixel]
  const parts = outlines(b, paper).map(({ net }): Layout => ({ net, cut: net, shift: [0, 0] }))
  arrange(parts, edgeGap + 0.04, sheet, outlines(b, standard))
  const owner = new Uint8Array(b.paperNodes)
  b.triangles.forEach((v, i) => {
    owner[v] = b.panel[Math.floor(i / 3)]
  })
  const moved = Float64Array.from(paper, (v, i) => v + parts[owner[i >> 1]].shift[i % 2])
  for (let j = 0; j < moved.length; j++) {
    if (!(moved[j] >= edgeGap - 1e-5 && moved[j] <= sheet[j % 2] - edgeGap + 1e-5)) return paper
  }
  return moved
}

// A simple polygon for each paper panel is required even when the Jacobian
// of every triangle is positive. Also count inter-panel crossings separately.
export function inspectRims(b: Block, p: Float64Array) {
  const parts = new Uint8Array(b.paperNodes)
  b.triangles.forEach((x, i) => {
    parts[x] = b.panel[Math.floor(i / 3)]
  })
  const edges: { a: number; b: number; x: number; end: number; y: number; top: number }[] = []
  for (const { points: q } of b.seams)
    for (let i = 2; i < q.length; i++) {
      const a = q[i - 2],
        d = q[i]
      edges.push({
        a,
        b: d,
        x: Math.min(p[a * 2], p[d * 2]),
        end: Math.max(p[a * 2], p[d * 2]),
        y: Math.min(p[a * 2 + 1], p[d * 2 + 1]),
        top: Math.max(p[a * 2 + 1], p[d * 2 + 1]),
      })
    }
  edges.sort((a, b) => a.x - b.x)
  function side(a: number, c: number, d: number) {
    return (
      (p[2 * c] - p[2 * a]) * (p[2 * d + 1] - p[2 * a + 1]) -
      (p[2 * c + 1] - p[2 * a + 1]) * (p[2 * d] - p[2 * a])
    )
  }
  let self = 0,
    between = 0
  for (let j = 0; j < edges.length; j++) {
    const u = edges[j]
    for (let i = j + 1; i < edges.length && edges[i].x <= u.end; i++) {
      const v = edges[i]
      if (u.y > v.top || u.top < v.y || u.a === v.a || u.b === v.a || u.a === v.b || u.b === v.b)
        continue
      if (
        side(u.a, u.b, v.a) * side(u.a, u.b, v.b) <= 0 &&
        side(v.a, v.b, u.a) * side(v.a, v.b, u.b) <= 0
      ) {
        if (parts[u.a] === parts[v.a]) self++
        else between++
      }
    }
  }
  // Two disjoint boundaries can still have overlapping interiors: a small
  // piece may have moved completely inside a larger piece during grading.
  if (!self && !between) {
    const rims = b.panels.map((_, i) => edges.filter((e) => parts[e.a] === i))
    for (const ring of rims) {
      const v = ring[0].a,
        y = p[2 * v + 1],
        x = p[2 * v]
      for (const other of rims) {
        if (ring === other) continue
        let inside = false
        for (const { a, b: d } of other) {
          const y0 = p[2 * a + 1],
            y1 = p[2 * d + 1]
          if (y0 > y === y1 > y) continue
          if (x < p[2 * a] + ((p[2 * d] - p[2 * a]) * (y - y0)) / (y1 - y0)) inside = !inside
        }
        if (inside) between++
      }
    }
  }
  return { self, between }
}

// Do not change the requested print or the fixed net used by a retest.
// A failed placement leaves the original overlap visible to all screens.
export function checkedLayout(b: Block, paper: Float64Array<ArrayBuffer>, standard?: Float64Array) {
  const rims = inspectRims(b, paper)
  if (standard && !rims.self && rims.between) {
    const candidate = separatePanels(b, paper, standard)
    const checked = inspectRims(b, candidate)
    if (!checked.self && !checked.between) return { paper: candidate, rims: checked }
  }
  return { paper, rims }
}
