import type { Vector3 } from 'three'
import type { Block } from './template.ts'
import type { Pattern } from '../pattern.ts'
import { torso } from '../sections.ts'
import { bandPlanes, localFrame, type Plane } from './planes.ts'
import type { Surface, Indices } from './surface.ts'

type End = { id: number; face: number; x: Vector3; a: number; b: number; t: number }
type Segment = [End, End]

// Intersect the actual shell, then follow the largest closed contour.
// This excludes the arms without relying on panel names or fixed vertex ids.
// Intersections are shared in space but have two paper addresses at a seam.
type Shell = { sewn: Indices; triangles: Indices; sewnNodes: number }
function slice(b: Shell, y: Vector3[], level: number, throughOrigin = false) {
  const links = new Map<number, Segment[]>()
  for (let k = 0; k < b.sewn.length; k += 3) {
    let start: End | undefined
    for (let j = 0; j < 3; j++) {
      const ia = k + j,
        ib = k + ((j + 1) % 3)
      const a = b.sewn[ia],
        c = b.sewn[ib],
        p = y[a],
        q = y[c]
      if (p.y < level === q.y < level) continue
      const t = (level - p.y) / (q.y - p.y)
      const point = {
        id: Math.min(a, c) * b.sewnNodes + Math.max(a, c),
        face: k / 3,
        x: p.clone().lerp(q, t),
        a: b.triangles[ia],
        b: b.triangles[ib],
        t,
      }
      if (!start) {
        start = point
        continue
      }
      const edge: Segment = [start, point]
      for (const { id } of edge) {
        const list = links.get(id) ?? []
        list.push(edge)
        links.set(id, list)
      }
      break
    }
  }
  const seen = new Set<Segment>()
  let selected: Segment[] = [],
    maximum = 0
  for (const edges of links.values()) {
    if (edges.length !== 2) throw Error('截线没有闭合')
    if (seen.has(edges[0])) continue
    const section = new Set<Segment>(edges)
    let sum = 0
    let contains = false
    for (const edge of section) {
      seen.add(edge)
      sum += edge[0].x.distanceTo(edge[1].x)
      if (throughOrigin) {
        const [a, c] = edge
        if (a.x.z < 0 !== c.x.z < 0 && (c.x.x * a.x.z - a.x.x * c.x.z) / (a.x.z - c.x.z) > 0)
          contains = !contains
      }
      for (const p of edge) for (const next of links.get(p.id)!) section.add(next)
    }
    if (throughOrigin && contains && selected.length) throw Error('截线绕过多层')
    if (throughOrigin ? contains : sum > maximum) {
      selected = Array.from(section)
      maximum = sum
    }
  }
  if (!selected.length) throw Error('截线未与人台相交')
  return { segments: selected, worn: maximum, links }
}

// The paper-length primitive is linear between adjacent cut points. The
// length inside a moving gauge can attain an extremum only as either end
// passes a cut point. Concatenate two copies so the last arc can wrap.
function gaugeIntervals(space: number[], paper: number[], width: number) {
  const a = [0],
    b = [0]
  if (space.length !== paper.length || !Number.isFinite(width) || width <= 0)
    throw Error('局部量尺无效')
  for (let copy = 0; copy < 2; copy++) {
    for (let i = 0; i < space.length; i++) {
      const x = space[i],
        y = paper[i]
      if (!Number.isFinite(x + y) || x <= 0 || y <= 0) throw Error('截线局部退化')
      a.push(a[a.length - 1] + x)
      b.push(b[b.length - 1] + y)
    }
  }
  const total = a[space.length]
  if (!(width < total)) throw Error('量尺超过截线长度')
  function intervalAt(s: number) {
    let left = 0,
      right = a.length - 1
    while (right - left > 1) {
      const i = (left + right) >>> 1
      if (a[i] < s) left = i
      else right = i
    }
    return left
  }
  function at(s: number) {
    const left = intervalAt(s),
      right = left + 1
    return b[left] + (b[right] - b[left]) * ((s - a[left]) / (a[right] - a[left]))
  }
  let min = Infinity,
    max = -Infinity
  let low = 0,
    high = 0
  for (let i = 0; i < space.length; i++) {
    const end = a[i] < width ? a[i] + total : a[i]
    for (const [flat, start] of [
      [at(a[i] + width) - b[i], a[i]],
      [at(end) - at(end - width), end - width],
    ]) {
      if (!(flat > 0)) throw Error('局部纸样长度无效')
      const e = width / flat - 1
      if (e < min) {
        min = e
        low = start
      }
      if (e > max) {
        max = e
        high = start
      }
    }
  }
  return { min, max, low, high, total, knots: a, at, intervalAt }
}

export function localRange(space: number[], paper: number[], width: number) {
  const { min, max } = gaugeIntervals(space, paper, width)
  return { min, max }
}

function ordered(path: Segment[], links: Map<number, Segment[]>, paper: Float64Array) {
  // The component search in slice() does not preserve contour order.
  // Walk by *spatial edge*, keeping each segment's two separate UVs.
  const visited = new Set<Segment>()
  const space: number[] = [],
    rest: number[] = []
  const chain: Segment[] = []
  let current = path[0],
    from = current[0].id
  for (let i = 0; i < path.length; i++) {
    if (visited.has(current)) throw Error('截线重复经过同一段')
    visited.add(current)
    const length = current[0].x.distanceTo(current[1].x)
    if (length > 1e-7) {
      space.push(length)
      rest.push(measure([current], paper))
      chain.push(current[0].id === from ? current : [current[1], current[0]])
    }
    from = current[0].id === from ? current[1].id : current[0].id
    const [a, b] = links.get(from)!
    current = a === current ? b : a
  }
  if (current !== path[0] || from !== current[0].id) throw Error('局部截线未闭合')
  return { space, rest, chain }
}

function gauges(path: Segment[], links: Map<number, Segment[]>, paper: Float64Array) {
  const { space, rest } = ordered(path, links, paper)
  return { mm30: localRange(space, rest, 30), mm60: localRange(space, rest, 60) }
}

// Intersect using the welded edge ID. A closest-point lookup could land
// on the next finger, a different lip of a dart, or the other side of a
// tight bend. The 3D inspector uses distance along the entire closed seam.
function seamCrossings(b: Block, y: Vector3[], segments: Segment[]) {
  const locations = new Map<number, End>()
  for (const ends of segments) for (const v of ends) locations.set(v.id, v)
  return b.seams.flatMap(({ key, points }, run) => {
    let length = 0
    const marks = []
    for (let i = 2; i < points.length; i += 2) {
      const a = b.weld[points[i - 2]],
        c = b.weld[points[i]]
      const d = y[a].distanceTo(y[c])
      const q = locations.get(Math.min(a, c) * b.sewnNodes + Math.max(a, c))
      if (q) {
        const t = b.weld[q.a] === a ? q.t : 1 - q.t
        const mm = length + d * t
        if (Math.abs((marks.at(-1)?.mm ?? -1) - mm) > 1e-7) marks.push({ run, key, mm, xyz: q.x })
      }
      length += d
    }
    if (marks.length && length <= 0) throw Error('截线对应缝边退化')
    return marks.map((mark) => ({ ...mark, fraction: mark.mm / length }))
  })
}

// The cursor is the middle of a curved tape. Its ends travel equal
// distances around the sewn contour. Paper positions never interpolate
// across a seam, even for an interval wrapping through the first face.
export function sectionGauge(
  b: Block,
  y: Vector3[],
  paper: Float64Array,
  level: number,
  width: number,
  plane?: Plane,
) {
  const { segments, links } = slice(b, plane ? y.map(localFrame(plane)) : y, level, !!plane)
  const { space, rest, chain } = ordered(segments, links, paper)
  const { total, intervalAt, at, knots, low, high } = gaugeIntervals(space, rest, width)
  const wrap = (v: number) => ((v % total) + total) % total
  function point(s: number) {
    const here = wrap(s)
    const i = intervalAt(here)
    const [a, c] = chain[i]
    const t = (here - knots[i]) / space[i]
    const flat = (v: End, j: number) => (1 - v.t) * paper[2 * v.a + j] + v.t * paper[2 * v.b + j]
    return {
      panel: b.panels[b.panel[a.face]],
      face: a.face,
      paper: [0, 1].map((k) => flat(a, k) * (1 - t) + flat(c, k) * t),
      xyz: a.x.clone().lerp(c.x, t),
    }
  }
  function sample(center: number) {
    if (!Number.isFinite(center)) throw Error('量尺位置无效')
    const start = wrap(center - width * 0.5)
    const relaxed = at(start + width) - at(start)
    return { ...point(center), relaxed, extension: width / relaxed - 1 }
  }
  return {
    total,
    low: wrap(low + width * 0.5),
    high: wrap(high + width * 0.5),
    sample,
    point,
    crossings: seamCrossings(b, y, segments),
  }
}

function measure(path: Segment[], p: Float64Array, gradient?: Float64Array) {
  const at = (v: End, d: number) => p[2 * v.a + d] * (1 - v.t) + p[2 * v.b + d] * v.t
  let len = 0
  for (const [a, c] of path) {
    const x = at(c, 0) - at(a, 0),
      y = at(c, 1) - at(a, 1),
      l = Math.hypot(x, y)
    len += l
    if (gradient && l > 1e-9) {
      for (const v of [a, c]) {
        const w = (v === c ? 1 : -1) / l
        gradient[2 * v.a] += (1 - v.t) * x * w
        gradient[2 * v.a + 1] += (1 - v.t) * y * w
        gradient[2 * v.b] += v.t * x * w
        gradient[2 * v.b + 1] += v.t * y * w
      }
    }
  }
  return len
}

export function sections(
  b: Block,
  p: Pattern,
  y: Vector3[],
  standard: Float64Array,
  paper: Float64Array,
  raw: Float64Array,
) {
  return torso.map((key) => {
    const ring = p.mesh.guides[key]
    const level = ring.reduce((s, v) => s + v[1] * 10, 0) / ring.length
    const { segments, worn, links } = slice(b, y, level)
    const shape = new Float64Array(paper.length)
    const base = measure(segments, standard),
      relaxed = measure(segments, paper, shape)
    const body = p.mesh.values[key] * 10
    const delta = body - (p.mesh.block?.values[key] ?? p.mesh.values[key]) * 10
    const target = base + 0.92 * delta
    return {
      key,
      shape,
      rawVectors: () => {
        const at = (v: End, j: number) => raw[2 * v.a + j] * (1 - v.t) + raw[2 * v.b + j] * v.t
        return segments.map(([a, c]) => [at(c, 0) - at(a, 0), at(c, 1) - at(a, 1)] as const)
      },
      gauges: () => gauges(segments, links, paper),
      sample: (q: Float64Array) => measure(segments, q),
      level,
      body,
      raw: measure(segments, raw),
      base,
      target,
      relaxed,
      worn,
      extension: worn / relaxed - 1,
    }
  })
}
export type Ring = ReturnType<typeof sections>[number]
export type GradeConstraint = Pick<Ring, 'base' | 'target' | 'sample' | 'shape'>

// Transport the reference *ratio* of relaxed to placed circumference,
// not a body-measurement label. The new plane may traverse completely
// different faces, especially when calf length and ankle girth change.
export function bandTargets(
  b: Block,
  oldSkin: Vector3[],
  oldY: Vector3[],
  skin: Vector3[],
  y: Vector3[],
  standard: Float64Array,
) {
  const prior = Array.from(bandPlanes(oldSkin))
  const paths = Array.from(bandPlanes(skin), ({ key, side, plane }, i) => {
    const prev = prior[i]
    if (prev.key !== key || prev.side !== side) throw Error('截线对应不一致')
    const old = slice(b, oldY.map(localFrame(prev.plane)), 0, true)
    const current = slice(b, y.map(localFrame(plane)), 0, true)
    const original = measure(old.segments, standard)
    const target = (original * current.worn) / old.worn
    const segments = current.segments
    const base = measure(segments, standard)
    if (!(target > 0 && Number.isFinite(target))) throw Error('截线目标无效')
    return {
      key,
      side,
      segments,
      target,
      base,
      original,
      worn: current.worn,
      originalWorn: old.worn,
    }
  })
  const constraints = (paper: Float64Array): GradeConstraint[] =>
    paths.map(({ segments, target, base }) => {
      const shape = new Float64Array(paper.length)
      measure(segments, paper, shape)
      return { base, target, shape, sample: (q) => measure(segments, q) }
    })
  // Also measure retained paper without running the optimizer or
  // allocating its gradients. A repeat can fail on a pre-sewing target.
  const inspect = (paper: Float64Array) =>
    paths.map(({ segments, ...row }) => ({
      ...row,
      relaxed: measure(segments, paper),
    }))
  return { constraints, inspect }
}

// Independently cut both meshes with each measurement plane. Select
// the loop enclosing the guide centre even with a larger torso nearby.
export function extremitySections(b: Block, body: Surface, y: Vector3[], paper: Float64Array) {
  const skin = { sewn: body.indices, triangles: body.indices, sewnNodes: body.points.length }
  return Array.from(bandPlanes(body.points), ({ key, side, plane }) => {
    const transform = localFrame(plane)
    const bare = slice(skin, body.points.map(transform), 0, true)
    const { segments, links, worn } = slice(b, y.map(transform), 0, true)
    const relaxed = measure(segments, paper)
    const extension = worn / relaxed - 1
    if (!Number.isFinite(extension)) throw Error('截线长度无效')
    return {
      key,
      side,
      level: 0,
      plane,
      body: bare.worn,
      worn,
      relaxed,
      extension,
      local: gauges(segments, links, paper),
      skin: bare.segments.map(([a, c]) => [a.x.x, a.x.z, c.x.x, c.x.z]),
    }
  })
}
