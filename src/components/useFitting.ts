import { useEffect, useMemo, useRef, useState } from 'preact/hooks'
import type { MeshData } from '../engine/mesh'
import { pattern } from '../simulation/pattern'
import type { Trial } from '../simulation/sewn/trial'
import { runRevision, runTrial } from '../simulation/sewn/client'
import type { Fabric } from '../simulation/stitch'
import { checkPrintScale } from '../print/sewn'

export type Pair = { supported: Trial; contact: Trial }
type Result = { first: Pair; recorded: boolean; adjusted?: Pair }

// Reopening the print screen with a different design must reuse the
// same fitted blank. Replacing the body releases all of its local jobs.
const sessions = new WeakMap<
  MeshData,
  { p: ReturnType<typeof pattern>; cache: Map<string, Result> }
>()
function session(mesh: MeshData) {
  let model = sessions.get(mesh)
  if (!model) {
    model = { p: pattern(mesh), cache: new Map<string, Result>() }
    sessions.set(mesh, model)
  }
  return model
}
function validate(pair: Pair, cm: number) {
  const { supported: a, contact: b } = pair
  checkPrintScale(a, cm)
  checkPrintScale(b, cm)
  if (
    a.report.fabric !== b.report.fabric ||
    a.report.mode !== b.report.mode ||
    b.report.backingKPaPerMm !== 0 ||
    !(a.report.backingKPaPerMm > 0) ||
    a.paper.length !== b.paper.length ||
    !a.paper.every((x, i) => x === b.paper[i])
  )
    throw Error('两次试穿的纸样不一致，请重新试穿。')
  return pair
}
export function passes(pair: Pair) {
  return pair.contact.report.digitalPass && pair.supported.report.digitalPass
}

// The blank is a mechanical calculation. Its key deliberately includes
// the wearer, grade, material and constraint pair, and never the artwork.
export default function useFitting(mesh: MeshData, mode: 'balanced' | number, fabric: Fabric) {
  const model = useMemo(() => session(mesh), [mesh])
  const key = mode + '-' + fabric
  type Action = 'reuse' | 'solve' | 'adjust'
  const [request, run] = useState<{ key: string; model: typeof model; kind: Action }>()
  const action = request?.key === key && request.model === model ? request.kind : 'reuse'
  const [original, compare] = useState(false)
  const [status, set] = useState({ caption: '', detail: '', error: '', running: true })
  const stop = useRef<AbortController | undefined>(undefined)
  const data = model.cache.get(key)
  const selected = original ? data?.first : (data?.adjusted ?? data?.first)
  const command = (next: Action) => {
    if (next === 'solve') model.cache.delete(key)
    run({ key, model, kind: next })
  }
  useEffect(() => {
    const controller = new AbortController()
    stop.current = controller
    const { signal } = controller
    compare(false)
    const { p, cache } = model
    let caption = '正在试穿'
    const report = (stage: string, n?: number) => {
      if (!signal.aborted)
        set({ caption, detail: stage + (n ? ' · ' + n + ' 步' : ''), error: '', running: true })
    }
    async function fit() {
      report('')
      const cm = typeof mode === 'number' ? mode : 150
      let value = cache.get(key)
      if (!value && action === 'reuse' && fabric === 'CL02') {
        const pair = await import('../simulation/sewn/snapshot')
          .then((module) => module.recordedTrials(p, signal, mode))
          .catch(() => undefined)
        signal.throwIfAborted()
        if (pair) value = { first: validate(pair, cm), recorded: true }
      }
      if (!value) {
        const supported = await runTrial(p, fabric, mode, signal, report)
        signal.throwIfAborted()
        caption = '正在检查布料松紧'
        const contact = await runTrial(p, fabric, mode, signal, report, supported.paper)
        signal.throwIfAborted()
        value = { first: validate({ supported, contact }, cm), recorded: false }
      }
      if (action === 'adjust' && mode === 'balanced' && !passes(value.first) && !value.adjusted) {
        caption = '正在调整版型'
        report('')
        const { paper, points } = value.first.contact
        const pair = await runRevision(p, fabric, { paper, closed: points }, signal, report)
        signal.throwIfAborted()
        if (!passes(pair)) throw Error('调整后仍有位置不合适。已保留之前的纸样。')
        value = { ...value, adjusted: validate(pair, cm) }
      }
      cache.set(key, value)
      // Retain the current calculation and at most two recent comparisons.
      if (cache.size > 3) cache.delete(cache.keys().next().value!)
      set({ caption: '', detail: '', error: '', running: false })
    }
    fit()
      .catch((e) => {
        if (!signal.aborted)
          set({
            caption: '',
            detail: '',
            running: false,
            error:
              e instanceof Error && /[一-龥]/.test(e.message)
                ? e.message
                : '暂时无法试穿，请重试。',
          })
      })
      .finally(() => {
        if (stop.current === controller) stop.current = undefined
      })
    return () => controller.abort()
  }, [model, key, request])
  return {
    selected,
    valid: !!selected && passes(selected),
    recorded: data?.recorded,
    adjusted: !!data?.adjusted,
    compare,
    original,
    command,
    ...status,
    cancel() {
      stop.current?.abort()
      set({ running: false, caption: '', error: data ? '' : '已取消试穿。', detail: '' })
    },
  }
}
