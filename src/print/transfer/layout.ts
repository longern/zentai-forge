import { width, height } from '../../engine/atlas.ts'
import type { CuttingPlan, Piece, XY } from '../../simulation/sewn/allowance.ts'
import type { Trial } from '../../simulation/sewn/trial.ts'
import type { Layout } from '../plan.ts'
import type { Blank } from './template.ts'

export type Lines = { cut: Layout; net: Layout }

// Translate whole panels in millimetres. A roll or an enlarged preview
// must never rescale an already-simulated resting length.
export function printLayout(trial: Trial, plan: CuttingPlan) {
  if (plan.problems.length) throw Error('缝份超出排版范围，请减小缝份。')
  if (!trial.report.digitalPass) throw Error('请先调整版型，再转印图案。')
  const { block: b, report, paper } = trial
  const { mode, fabric } = report
  if (mode !== 'balanced' && typeof mode !== 'number') throw Error('该试穿模式不能用于转印。')
  const scale = report.mmPerPixel
  if (
    plan.pieces.length !== b.panels.length ||
    !(scale > 0) ||
    Math.abs(plan.sheetMm[0] - width * scale) > 1e-6 ||
    Math.abs(plan.sheetMm[1] - height * scale) > 1e-6
  )
    throw Error('印花和试穿的纸张尺寸不符。')
  const parts = b.panels.map((name) => plan.pieces.find((p) => p.name === name)!)
  const path = (piece: Piece, points: XY[]) =>
    'M' +
    points
      .map(
        ([x, y]) =>
          ((x + piece.shift[0]) / scale).toFixed(7) +
          ' ' +
          ((y + piece.shift[1]) / scale).toFixed(7),
      )
      .join('L') +
    'Z'
  const lines: Lines = { cut: {}, net: {} }
  for (const p of parts) {
    if (
      !p ||
      !p.ids.every((id, i) => p.net[i][0] === paper[2 * id] && p.net[i][1] === paper[2 * id + 1])
    )
      throw Error('排版与试穿已不一致，请重试。')
    lines.cut[p.name] = path(p, p.cut)
    lines.net[p.name] = path(p, p.net)
  }
  const uv = new Float32Array(paper.length)
  for (let j = 0; j < b.triangles.length; j++) {
    const id = b.triangles[j],
      piece = parts[b.panel[Math.floor(j / 3)]]
    uv[2 * id] = (paper[2 * id] + piece.shift[0]) / plan.sheetMm[0]
    uv[2 * id + 1] = (paper[2 * id + 1] + piece.shift[1]) / plan.sheetMm[1]
    if (!(uv[2 * id] > 0 && uv[2 * id] < 1 && uv[2 * id + 1] > 0 && uv[2 * id + 1] < 1))
      throw Error('裁片超出版面，无法转印。')
    if (j % 3 === 2) {
      const a = b.triangles[j - 2] * 2,
        c = b.triangles[j - 1] * 2,
        d = id * 2
      if (!((uv[c] - uv[a]) * (uv[d + 1] - uv[a + 1]) < (uv[d] - uv[a]) * (uv[c + 1] - uv[a + 1])))
        throw Error('裁片出现翻面，无法转印。')
    }
  }
  const blank: Blank = {
    initial: trial.before,
    settled: trial.points,
    net: uv,
    mode,
    fabric,
    allowance: plan.widthMm,
  }
  return { blank, lines, cm: plan.sheetMm[0] / 10 }
}
