import { nearestEdge } from './nearestEdge.ts'
// The paper is the stitch line in mm. Offset complete cycles so a dart
// closing on the same panel is handled exactly like a cross-panel seam.
import ClipperLib from 'clipper-lib'
import type { Block } from './template.ts'

import {
  arrange,
  edgeGap,
  limits,
  far,
  outlines,
  translate,
  type XY,
  type Outline,
} from './placement.ts'
export { outlines, translate, type XY, type Outline } from './placement.ts'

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

export function planCut(outlines: Outline[], widthMm: number, sheetMm: XY): CuttingPlan {
  if (!sheetMm.every((s) => Number.isFinite(s) && s > 0) || !outlines.length)
    throw Error('纸张尺寸无效')
  const pieces = outlines.map((item) => offsetPiece(item, widthMm))
  arrange(pieces, 2 * (widthMm + guard) + edgeGap + 0.04, sheetMm)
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
