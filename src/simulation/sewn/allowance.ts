import { nearestEdge } from './nearestEdge.ts'
// The paper is the stitch line in mm. Offset complete cycles so a dart
// closing on the same panel is handled exactly like a cross-panel seam.
import ClipperLib from 'clipper-lib'
import type { Block } from './template.ts'

export type XY = [number, number]
export type Outline = { name: string; ids: number[]; net: XY[] }
export type Piece = Outline & {
  cut: XY[]
  shift: XY
  minimumMm: number
  // Stations where the outward offset bridges a notch or an inside corner.
  extra: { id: number; clearanceMm: number }[]
}
export type CuttingPlan = {
  widthMm: number
  sheetMm: XY
  pieces: Piece[]
  clearanceMm: number
  gapMm: number
  borderMm: number
  problems: string[]
  productionReady: false
}

const unit = 1000 // micrometres
const integer = ([x, y]: XY) => ({ X: Math.round(unit * x), Y: Math.round(unit * y) })
const real = ({ X, Y }: ClipperLib.IntPoint): XY => [X / unit, Y / unit]
const { Clipper, ClipperOffset, JoinType, EndType, PolyType, ClipType } = ClipperLib
const guard = 0.015
const edgeGap = 2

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

// The exact polygonal minimum of two disjoint boundaries is attained by
// an endpoint and a segment. Treat crossing and containment separately.
function gap(a: XY[], b: XY[]) {
  let minimum = Infinity
  for (const point of a) minimum = Math.min(minimum, nearestEdge(point, b).distance)
  for (const point of b) minimum = Math.min(minimum, nearestEdge(point, a).distance)
  return minimum
}
function intersection(a: XY[], b: XY[], outside = false) {
  const op = new Clipper()
  if (
    !op.AddPath(a.map(integer), PolyType.ptSubject, true) ||
    !op.AddPath(b.map(integer), PolyType.ptClip, true)
  )
    throw Error('裁片轮廓退化')
  const output: ClipperLib.Paths = []
  if (!op.Execute(outside ? ClipType.ctDifference : ClipType.ctIntersection, output))
    throw Error('无法核对裁片边界')
  return output.length > 0
}
export function offsetPiece(item: Outline, widthMm: number): Piece {
  if (!Number.isFinite(widthMm) || widthMm < 1 || widthMm > 30)
    throw Error('缝份须在 1 至 30 mm 之间')
  const { net, ids } = item
  if (
    net.length < 3 ||
    net.length !== ids.length ||
    net.some(([x, y]) => !Number.isFinite(x + y) || Math.max(Math.abs(x), Math.abs(y)) > 100000)
  )
    throw Error('净线无效')
  const path = net.map(integer)
  if (
    path.some((v, i) => {
      const u = path[(i + 1) % path.length]
      return u.X === v.X && u.Y === v.Y
    })
  )
    throw Error('净线存在重合点')
  if (!Clipper.Orientation(path)) path.reverse()
  const offset = new ClipperOffset(2, unit * 0.004)
  offset.AddPath(path, JoinType.jtRound, EndType.etClosedPolygon)
  const paths: ClipperLib.Paths = []
  // Compensate for the sagitta of the inscribed round joins. Independently
  // measure the resulting polygon, never assume the requested margin exists.
  offset.Execute(paths, unit * (widthMm + guard))
  const shells = paths.filter((p) => Clipper.Area(p) > 0)
  if (shells.length !== 1) throw Error('无法生成一片连续的裁剪外轮廓')
  // Keep enclosed scraps for the sewing operation. Do not add through cuts
  // between fingers, at dart tips, or in other sub-width slots.
  const cut = shells[0].map(real)
  if (intersection(net, cut, true)) throw Error('裁剪线未包含整条净线')
  const minimumMm = gap(net, cut)
  const extra = net
    .map((point, i) => ({ id: ids[i], clearanceMm: nearestEdge(point, cut).distance }))
    .filter((p) => p.clearanceMm > widthMm + 1)
  return { ...item, cut, shift: [0, 0], minimumMm, extra }
}

function limits(path: XY[]) {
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

function far(a: ReturnType<typeof limits>, b: ReturnType<typeof limits>, d: number) {
  return (
    a.left - b.right > d || b.left - a.right > d || a.top - b.bottom > d || b.top - a.bottom > d
  )
}

// Conservative separating half-planes between vertices and opposing net
// edges. Translate the whole piece, including its seam ids and cut line.
// Never scale or rotate it. Recheck the actual cut polygons afterwards.
function arrange(pieces: Piece[], width: number, sheet: XY) {
  const min = 2 * (width + guard) + edgeGap + 0.04
  const rows: number[] = []
  const box = pieces.map((p) => limits(p.cut))
  const limit = Math.max(35, 2 * min),
    reach = min + 2 * limit
  for (const [i, p] of pieces.entries())
    for (const [j, q] of pieces.entries()) {
      if (i === j || far(box[i], box[j], reach)) continue
      for (const [x, y] of p.net) {
        let a = q.net.at(-1)!
        for (const b of q.net) {
          const dx = b[0] - a[0],
            dy = b[1] - a[1],
            u = x - a[0],
            v = y - a[1]
          a = b
          if (Math.abs(u) > reach + Math.abs(dx) || Math.abs(v) > reach + Math.abs(dy)) continue
          const t = Math.max(0, Math.min(1, (u * dx + v * dy) / (dx * dx + dy * dy)))
          const ex = u - t * dx,
            ey = v - t * dy,
            d = Math.hypot(ex, ey)
          if (d > reach || d < 1e-7) continue
          rows.push(i, j, ex / d, ey / d, min - d)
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

export function planCut(outlines: Outline[], widthMm: number, sheetMm: XY): CuttingPlan {
  if (!sheetMm.every((s) => Number.isFinite(s) && s > 0) || !outlines.length)
    throw Error('纸张尺寸无效')
  const pieces = outlines.map((item) => offsetPiece(item, widthMm))
  arrange(pieces, widthMm, sheetMm)
  const placed = pieces.map((p) => translate(p.cut, p.shift))
  const boxes = placed.map(limits)
  const problems: string[] = []
  let borderMm = Infinity,
    gapMm = Infinity,
    clearanceMm = Infinity
  for (let i = 0; i < pieces.length; i++) {
    const p = pieces[i],
      b = boxes[i]
    const border = Math.min(b.left, b.top, sheetMm[0] - b.right, sheetMm[1] - b.bottom)
    borderMm = Math.min(borderMm, border)
    clearanceMm = Math.min(clearanceMm, p.minimumMm)
    if (p.minimumMm < widthMm) problems.push(p.name + ' 预留缝份不足')
    if (border < edgeGap - 0.001) problems.push(p.name + ' 距图边不足 2 mm')
    for (let j = 0; j < i; j++) {
      if (far(b, boxes[j], gapMm)) continue
      const d = intersection(placed[i], placed[j]) ? 0 : gap(placed[i], placed[j])
      gapMm = Math.min(gapMm, d)
      if (d < edgeGap - 0.001)
        problems.push(p.name + ' 和 ' + pieces[j].name + ' 裁片间距不足 2 mm')
    }
  }
  return {
    widthMm,
    sheetMm,
    pieces,
    clearanceMm,
    gapMm,
    borderMm,
    problems,
    productionReady: false,
  }
}

export function cutLayout(block: Block, paper: Float64Array, mmPerPixel: number, width: number) {
  return planCut(outlines(block, paper), width, [1200 * mmPerPixel, 1600 * mmPerPixel])
}
