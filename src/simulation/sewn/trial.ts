import { inspectRoutes } from './routes.ts'
import { wornSeam } from './labels.ts'
import { prepare, type FitMode } from './fit.ts'
import { merge, pack, supportRecords } from './assemble.ts'
import { phase, type Progress } from './relax.ts'
import { inspectPhase, seams, displacement, stageFailures, inspectRims } from './inspect.ts'
import { auditTopology, type Block } from './template.ts'
import { sections, extremitySections } from './rings.ts'
import { coverage, normalLoad } from './load.ts'
import { relieve } from './metric.ts'
import { proveClosure } from './path.ts'
import { proveOpening } from './opening.ts'
import { fabrics, type Fabric } from '../stitch.ts'
import { type Pattern } from '../pattern.ts'

import {
  bendingRigidityMicroNm,
  bandStatus,
  scaleConflict,
  screens,
  materialSupport,
  type Support,
} from './criteria.ts'
export { screens } from './criteria.ts'

export type Adjustment = {
  rounds: {
    pass: number
    peak: number
    travel: number
    failures: string[]
    supported?: boolean
    supportFailures?: string[]
  }[]
  medianMm: number
  maxMm: number
}

export async function sew(
  b: Block,
  p: Pattern,
  mode: FitMode,
  fabric: Fabric,
  signal: AbortSignal,
  progress: Progress = () => {},
  iterations = 1024,
  support: Support = materialSupport,
  retained?: Float64Array,
) {
  signal.throwIfAborted()
  if (
    !(support.line > 0) ||
    !(support.backing >= 0) ||
    !Number.isFinite(support.line + support.backing)
  )
    throw Error('试缝参数无效')
  progress('配准人体与净样', 0)
  const topology = auditTopology(b)
  const fit = prepare(b, p, mode, retained)
  const { reference, body, raw, standard } = fit
  const bodyCross = body.intersections().length
  const baseline = {
    self: reference.intersections().length,
    body: reference.intersections(body).length,
  }
  const history = [] as { attempt: number; peak: number; overCount: number; steps: number }[]
  let total = 0
  const allowGrade = mode === 'balanced' || mode === 'local'
  for (let attempt = 0; ; attempt++) {
    signal.throwIfAborted()
    const { paper } = fit
    const rims = inspectRims(b, paper)
    if (rims.self) throw Error('放码后纸样边界自交，无法试缝。')
    const open = await phase(
      b,
      paper,
      body,
      reference,
      fit.normals,
      fabric,
      signal,
      progress,
      undefined,
      iterations,
      support,
    )
    const relaxed = inspectPhase(b, fit, open, false)
    const closed = await phase(
      b,
      paper,
      body,
      reference,
      fit.normals,
      fabric,
      signal,
      progress,
      merge(b, open.surface.points),
      iterations,
      support,
      open.contacts,
    )
    const settled = inspectPhase(b, fit, closed, true)
    const steps = open.steps + closed.steps
    total += steps
    const peak = Math.max(relaxed.stats.peak, settled.stats.peak)
    const overCount = relaxed.stats.overCount + settled.stats.overCount
    history.push({ attempt, peak, overCount, steps })
    if (
      !retained &&
      fit.adjusted &&
      allowGrade &&
      (overCount || peak > screens.planningMax) &&
      attempt < (overCount ? 5 : 3)
    ) {
      progress('按试缝结果重新放码', 0)
      const rings = fit.gradeRings(paper)
      fit.paper = relieve(
        b,
        paper,
        reference.points,
        rings,
        60,
        [open.surface, closed.surface],
        standard,
      )
      continue
    }
    signal.throwIfAborted()
    progress('检查包覆、载荷与截线', 0)
    const section = (r: ReturnType<typeof sections>) =>
      r.map(({ shape, sample, gauges, rawVectors, ...value }) => ({ ...value, local: gauges() }))
    const contours = sections(b, p, closed.surface.points, standard, paper, raw)
    const rings = section(contours)
    const bands = extremitySections(b, body, closed.surface.points, paper)
    const bandPass =
      bands.length === 19 && bands.every((r) => bandStatus(r.key, r.extension) !== 'fail')
    const tightAnkles = bands
      .filter((r) => bandStatus(r.key, r.extension) === 'tightAnkle')
      .map((r) => r.side)
    const originalScaleConflict = scaleConflict(
      contours.map(({ key, worn, rawVectors }) => ({ key, worn, vectors: rawVectors() })),
    )
    const initialRings = section(sections(b, p, reference.points, standard, paper, raw))
    const initialBands = fit.gradeBands(paper)
    if (fit.adjusted && mode === 'balanced' && initialBands.length !== 19)
      throw Error('放码截线缺失')
    const contact = coverage(fit, closed)
    const load = normalLoad(b, fit, closed, p)
    const joined = seams(b, fit, open, closed)
    const failures = [
      ...stageFailures(relaxed.stats).map((x) => '拉合时' + x),
      ...stageFailures(settled.stats).map((x) => '合缝后' + x),
    ]
    if (rims.between) failures.push('裁片在纸上重叠，需重新排料')
    if (bodyCross) failures.push('人台自交')
    if (baseline.body || baseline.self) failures.push('初始配准存在穿插')
    if (joined.gapMax > screens.gapMaxMm) failures.push('最大缝隙超过 3 mm')
    if (joined.maxFeed > screens.feedMax) failures.push('局部缝长差超过 15%')
    if (joined.runs.some((r) => r.chord > (1 + screens.extensionMax) * Math.min(r.left, r.right)))
      failures.push('端点直距不可达')
    if (!contact.enclosed) failures.push('未能确认整件包覆')
    if (
      allowGrade &&
      [...initialRings, ...initialBands].some(
        (r) => !(Math.abs(r.relaxed - r.target) <= screens.ringErrorMm),
      )
    )
      failures.push('缝前截线偏离目标超过 1 mm')
    const core = rings.every(
      (r) => r.extension >= screens.coreMin && r.extension <= screens.coreMax,
    )
    let path = null,
      opening = null
    if (!failures.length && core) {
      signal.throwIfAborted()
      progress('连续检查合缝路径', 0)
      path = proveClosure(
        b,
        paper,
        fit.normals,
        reference.points,
        body,
        open.surface,
        closed.surface,
      )
      if (!path.report.passed) failures.push('未找到可验证的无穿插合缝路径')
      else {
        progress('检查分开到拉合的路径', 0)
        opening = proveOpening(b, paper, fit.normals, reference.points, body, open.surface)
        if (!opening) failures.push('无法验证整段缝边从分开到拉合的路径')
      }
    }
    const routes = inspectRoutes(b, body.points, closed.surface.points)
    const missed = routes.runs.filter((r) => !r.passed)
    const report = {
      adjustment: undefined as Adjustment | undefined,
      template: b.id,
      mode,
      fabric,
      ...(retained ? { fixedPaper: true } : {}),
      materialNPerM: fabrics[fabric],
      bendingRigidityMicroNm,
      lineNPerMPerMm: support.line,
      backingKPaPerMm: support.backing,
      separator: support.separator ?? 'normal',
      steps: total,
      iterations,
      history,
      thresholds: screens,
      mmPerPixel: fit.scale,
      sheetWidthCm: fit.scale * 120,
      customBody: fit.adjusted,
      topology: { ...topology, panels: b.panels.length, seams: b.seams.length, faces: b.faces },
      rims,
      baseline,
      bodyCross,
      change: displacement(b, fit),
      open: relaxed.stats,
      closed: settled.stats,
      seams: joined,
      byPanel: settled.byPanel,
      coverage: contact,
      load: load.summary,
      initialRings,
      initialBands,
      rings,
      bands,
      bandPass,
      tightAnkles,
      originalScaleConflict,
      path: path?.report ?? null,
      opening: opening?.report ?? null,
      routes,
      failures: [...failures, ...missed.map((r) => wornSeam(r.key) + '的缝线偏离预定位置')],
      mechanicalPass: !failures.length,
      corePass: core,
      digitalPass:
        routes.passed &&
        !failures.length &&
        core &&
        bandPass &&
        path?.report.passed === true &&
        opening?.report.passed === true,
      productionReady: false as const,
    }
    return {
      report,
      waypoint: path?.waypoint ?? null,
      parted: opening?.parted ?? null,
      block: b,
      paper,
      raw,
      initial: pack(open.initial),
      loose: pack(open.surface.points),
      points: pack(closed.surface.points),
      strain: Float32Array.from(settled.extension),
      load: load.pressure,
      before: pack(reference.points),
      baseNormals: pack(fit.normals),
      constraints: { open: supportRecords(open.stepper), closed: supportRecords(closed.stepper) },
      prevOpen: pack(open.prev),
      prevClosed: pack(closed.prev),
    }
  }
}

export type Trial = Awaited<ReturnType<typeof sew>>
