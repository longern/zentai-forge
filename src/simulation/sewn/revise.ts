import type { Pattern } from '../pattern.ts'
import type { Fabric } from '../stitch.ts'
import { paperCorrection, dartCorrection } from './adjoint.ts'
import { basis, relieve, type PointList } from './metric.ts'
import { prepare, type Fit } from './fit.ts'
import { inspectRims } from './inspect.ts'
import { xyz } from './surface.ts'
import { sew, type Adjustment, type Trial } from './trial.ts'
import type { Block } from './template.ts'
import { materialSupport, screens } from './criteria.ts'
import type { Progress } from './relax.ts'

export type Seed = { paper: Float64Array; closed: Float32Array }
export type Revision = Awaited<ReturnType<typeof revise>>

export function revisePaper(
  b: Block,
  fabric: Fabric,
  fit: Fit,
  current: Float64Array,
  settled: PointList,
  iteration: number,
) {
  const { reference, normals, standard } = fit
  const step = paperCorrection(b, current, reference.points, normals, settled, fabric, iteration)
  const dart = dartCorrection(b, standard, current, reference.points, settled)
  // Backtrack only the proposed 2-D revision, never the measured 3-D motion.
  for (let scale = 1; scale >= 1 / 32; scale *= 0.5) {
    const proposed = Float64Array.from(current, (q, i) => q + scale * step[i])
    try {
      basis(proposed, b.triangles)
      const net = relieve(
        b,
        proposed,
        reference.points,
        fit.gradeRings(proposed),
        60,
        [{ points: settled, indices: b.sewn }],
        standard,
        dart,
      )
      const audit = inspectRims(b, net)
      if (!audit.self && !audit.between) return net
    } catch (e) {
      if (!(e instanceof Error) || !e.message.includes('退化')) throw e
    }
  }
  throw Error('调整后的净样无法保持完整，已保留原试缝结果。')
}

// An explicit second design job. Both proofs always start over from
// independent open lips. No candidate is used until both full runs pass.
export async function revise(
  b: Block,
  p: Pattern,
  fabric: Fabric,
  start: Seed,
  signal: AbortSignal,
  progress: Progress,
) {
  signal.throwIfAborted()
  const fit = prepare(b, p, 'balanced', start.paper)
  if (
    !fit.adjusted ||
    start.closed.length !== 4 * b.sewnNodes ||
    !start.closed.every(Number.isFinite)
  )
    throw Error('缺少对应的放码试缝结果。')
  const history: Adjustment['rounds'] = []
  const reasons = (r: Awaited<ReturnType<typeof sew>>['report']) => [
    ...r.failures,
    ...(r.corePass ? [] : ['躯干伸长超范围']),
    ...(r.bandPass ? [] : ['颈部或四肢伸长超范围']),
  ]
  let paper = fit.paper,
    settled = xyz(start.closed, 1, 4)
  const repeat = { ...materialSupport, backing: 0 }
  // If the first pass is close to the extension limit, prefer a little
  // headroom for refinement. Keep any pair that already passed both
  // independent checks. Never relax the screens to accept an iteration.
  let best: { supported: Trial; contact: Trial } | undefined
  let peak = Infinity
  const max = 6
  for (let i = 0; i < max; i++) {
    signal.throwIfAborted()
    const status = (stage: string, count: number) => progress(`第 ${i + 1} 轮 · ${stage}`, count)
    status('按离体位移调整净样', 0)
    try {
      paper = revisePaper(b, fabric, fit, paper, settled, i)
    } catch (e) {
      if (best && e instanceof Error && e.message.includes('净样无法保持完整')) return best
      throw e
    }
    const trial = async (backing: number) =>
      sew(
        b,
        p,
        'balanced',
        fabric,
        signal,
        (stage, n) => status((backing ? '定位 · ' : '接触 · ') + stage, n),
        1024,
        { ...repeat, backing },
        paper,
      )
    const contact = await trial(0)
    const { report: r } = contact
    const row: (typeof history)[number] = {
      pass: i + 1,
      peak: Math.max(r.open.peak, r.closed.peak),
      travel: Math.max(r.open.travelMax, r.closed.travelMax),
      failures: reasons(r),
    }
    history.push(row)
    if (r.digitalPass && row.peak < peak) {
      const supported = await trial(materialSupport.backing)
      row.supported = supported.report.digitalPass
      if (!row.supported) row.supportFailures = reasons(supported.report)
      const current = Math.max(row.peak, supported.report.open.peak, supported.report.closed.peak)
      if (row.supported && current < peak) {
        const delta = Float64Array.from({ length: b.paperNodes }, (_, k) =>
          Math.hypot(paper[2 * k] - start.paper[2 * k], paper[2 * k + 1] - start.paper[2 * k + 1]),
        ).sort()
        const adjustment = {
          rounds: history.slice(),
          medianMm: delta[delta.length >> 1],
          maxMm: delta[delta.length - 1],
        }
        for (const t of [supported, contact]) t.report.adjustment = adjustment
        peak = current
        best = { supported, contact }
      }
    }
    if (best && (peak <= screens.planningMax || i + 1 === max)) return best
    if (best) status('已通过试穿，继续减小局部拉伸', 0)
    else status('本轮待解决 · ' + (row.supportFailures ?? row.failures).join('、'), 0)
    settled = xyz(contact.points, 1, 4)
  }
  const last = history[max - 1]
  throw Error(
    `调整 ${max} 轮后仍未通过（${(last.supportFailures ?? last.failures).join('、')}）。已保留首次结果。`,
  )
}
