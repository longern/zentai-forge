import { useEffect, useMemo, useRef, useState } from 'preact/hooks'
import type { MeshData } from '../engine/mesh'
import { pattern } from '../simulation/pattern'
import type { Fabric } from '../simulation/stitch'
import { runRevision, runTrial } from '../simulation/sewn/client'
import { materialSupport } from '../simulation/sewn/criteria'
import { checkPrintScale } from '../print/sewn'
import { fields } from '../engine/measurements'
import { fitInterruption, fitIssue, placementIssue } from './fitIssue'
import type { Pair } from '../simulation/sewn/savedFit'

type Action = 'reuse' | 'solve'
type Result = { pair: Pair; recorded: boolean }
type Model = { p: ReturnType<typeof pattern>; cache: Map<Fabric, Result> }
type Job = { model: Model; fabric: Fabric; persist: boolean; force: boolean }
type Status = {
  job: Job
  caption?: string
  error?: ReturnType<typeof fitInterruption>
  failed?: Pair
}
const sessions = new WeakMap<MeshData, Model>()
function session(mesh: MeshData) {
  let model = sessions.get(mesh)
  if (!model) {
    model = { p: pattern(mesh), cache: new Map() }
    sessions.set(mesh, model)
  }
  return model
}
export function forgetSession(mesh: MeshData) {
  sessions.delete(mesh)
}
function validate(pair: Pair, fabric: Fabric) {
  const { supported: a, contact: b } = pair
  for (const t of [a, b]) {
    checkPrintScale(t, t.report.sheetWidthCm)
    if (t.report.fabric !== fabric || t.report.mode !== 'balanced')
      throw Error('版型和面料不匹配，请重新计算。')
  }
  if (
    b.report.backingKPaPerMm !== 0 ||
    a.report.backingKPaPerMm !== materialSupport.backing ||
    a.paper.length !== b.paper.length ||
    !a.paper.every((x, i) => x === b.paper[i])
  )
    throw Error('两次试穿的纸样不一致，请重新试穿。')
  return pair
}
function passes(pair: Pair) {
  return pair.contact.report.digitalPass && pair.supported.report.digitalPass
}

// Mounted above the navigation stack. Choosing a file or switching views
// does not tear down a running trial. Only accepted pairs are reusable.
export default function useFitting(
  mesh: MeshData,
  fabric: Fabric,
  enabled: boolean,
  persist: boolean,
) {
  const model = useMemo(() => (enabled ? session(mesh) : undefined), [mesh, enabled])
  const [request, run] = useState<{ model?: Model; fabric: Fabric; kind: Action }>()
  const job = useMemo<Job | undefined>(
    () =>
      model
        ? {
            model,
            fabric,
            persist,
            force:
              request?.model === model && request.fabric === fabric && request.kind === 'solve',
          }
        : undefined,
    [model, fabric, persist, request],
  )
  const [status, set] = useState<Status>()
  const stop = useRef<AbortController | undefined>(undefined)
  const current = job && status?.job === job ? status : undefined
  const data = model?.cache.get(fabric)
  const selected = data?.pair ?? current?.failed
  const failed = current?.failed
  const interruption = current?.error
  const warning =
    interruption?.action === 'check'
      ? { message: interruption.message, key: undefined }
      : failed &&
        fitIssue(
          failed.contact.report.digitalPass ? failed.supported.report : failed.contact.report,
        )
  function command(kind: Action) {
    if (kind === 'solve') model?.cache.delete(fabric)
    run({ model, fabric, kind })
  }
  useEffect(() => {
    if (!job) {
      set(undefined)
      run(undefined)
      return
    }
    const input = job
    const { p, cache } = job.model
    if (cache.has(fabric)) return
    const controller = new AbortController()
    stop.current = controller
    const { signal } = controller
    let previous = ''
    const report = (caption: string) => {
      if (!signal.aborted && caption !== previous) {
        previous = caption
        set({ job: input, caption })
      }
    }
    const check = (stage: string) => {
      if (stage.includes('合缝路径') || stage.includes('拉合的路径')) report('正在检查接缝')
    }
    async function fit() {
      report('正在准备版型')
      // The example has its own model and must never overwrite the local fit.
      const db = persist
        ? await import('../simulation/sewn/savedFit').catch(() => undefined)
        : undefined
      const slot = db && (await db.fitStorage(p, fabric, signal).catch(() => undefined))
      signal.throwIfAborted()
      let pair: Pair | undefined
      if (db && slot && !input.force) pair = await db.readFit(slot).catch(() => undefined)
      signal.throwIfAborted()
      const restored = !!pair
      if (!pair && !input.force && fabric === 'CL02') {
        pair = await import('../simulation/sewn/snapshot')
          .then((m) => m.recordedTrials(p, signal))
          .catch(() => undefined)
        signal.throwIfAborted()
      }
      const recorded = !!pair
      if (!pair) {
        report('正在试穿版型')
        const supported = await runTrial(p, fabric, 'balanced', signal, check)
        signal.throwIfAborted()
        const issue = placementIssue(supported.report)
        if (issue) {
          set({ job: input, error: { action: 'check', message: issue } })
          return
        }
        report('正在检查松紧')
        const contact = await runTrial(p, fabric, 'balanced', signal, check, supported.paper)
        signal.throwIfAborted()
        pair = { supported, contact }
      }
      validate(pair, fabric)
      // Refit a custom blank automatically. If adjustment cannot meet the
      // same criteria, keep the first report for this screen only.
      if (pair.contact.report.customBody && !passes(pair)) {
        report('正在调整版型')
        const { paper, points } = pair.contact
        try {
          const revised = await runRevision(
            p,
            fabric,
            { paper, closed: points },
            signal,
            (stage) => {
              const current = /^第 (\d+) 轮/.exec(stage)
              if (current) report('正在调整版型 · 第 ' + current[1] + ' 轮')
            },
          )
          if (passes(revised)) pair = validate(revised, fabric)
        } catch (e) {
          signal.throwIfAborted()
          if (fitInterruption(e).action === 'device') throw e
          set({ job: input, failed: pair })
          return
        }
      }
      signal.throwIfAborted()
      if (!passes(pair)) {
        set({ job: input, failed: pair })
        return
      }
      cache.set(fabric, { pair, recorded })
      set({ job: input })
      if (db && slot && !restored) void db.saveFit(slot, pair, signal).catch(() => {})
    }
    fit()
      .catch((e) => {
        if (!signal.aborted) set({ job: input, error: fitInterruption(e) })
      })
      .finally(() => {
        if (stop.current === controller) stop.current = undefined
      })
    return () => controller.abort()
  }, [job])
  return {
    selected,
    warning,
    checkLabel: warning?.key ? '核对' + fields[warning.key][0] : '检查身体尺寸',
    valid: !!data,
    recorded: data?.recorded,
    command,
    caption: current?.caption,
    error: interruption?.action !== 'check' ? interruption?.message : undefined,
    retryLabel: interruption?.action === 'device' ? '重新检测' : '重新生成版型',
    running: !!job && !selected && !current?.error,
    cancel() {
      if (!job) return
      stop.current?.abort()
      set({ job, error: { action: 'retry', message: '已停止生成版型。' } })
    },
  }
}
