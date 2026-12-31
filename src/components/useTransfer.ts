import { useEffect, useMemo, useRef, useState } from 'preact/hooks'
import type { Design } from '../engine/art'
import type { MeshData } from '../engine/mesh'
import type { Trial } from '../simulation/sewn/trial'
import { printLayout } from '../print/transfer/layout'
import { checkPrint } from '../print/client'
import { type Format, type PrintJob as Job, nativePrintSize, plan } from '../print/plan'
import { useAllowance } from './Allowance'

type Ready = Awaited<ReturnType<typeof checkPrint>>
type Result = { job: Job; output: Ready }

export function useTransfer(
  mesh: MeshData,
  art: Design,
  trial: Trial | undefined,
  margin: number,
  format: Format,
  scale: number,
) {
  const { plan: pieces, error: layoutError } = useAllowance(trial, margin)
  const fit = useMemo(() => {
    if (!trial || !pieces) return
    try {
      return printLayout(trial, pieces)
    } catch (e) {
      return { error: e instanceof Error ? e.message : '无法排版，请重试。' }
    }
  }, [trial, pieces])
  const layout = fit && 'blank' in fit ? fit : undefined
  const draft = useMemo<Job | undefined>(() => {
    if (!layout) return
    const { cm, blank, lines } = layout
    return {
      source: art.source,
      format: 'png',
      cm,
      blank,
      outlines: lines.cut,
      size: nativePrintSize(art.source, 3000),
    }
  }, [art, layout])
  const target = useMemo<Job | undefined>(() => {
    if (!draft) return
    const { size } = plan(art.source, scale, draft.cm)
    return format === draft.format &&
      size.width === draft.size.width &&
      size.height === draft.size.height
      ? draft
      : { ...draft, format, size }
  }, [draft, scale, format])
  const [preview, setPreview] = useState<Result>()
  const [final, setFinal] = useState<Result>()
  const [status, note] = useState<{ job: Job; progress: number; error?: string }>()
  const controller = useRef<{ job: Job; aborter: AbortController } | undefined>(undefined)
  const confirmed = final && final.job === target ? final : undefined
  const fallback = preview && preview.job === draft ? preview : undefined
  const result = confirmed ?? fallback
  const output = result?.output
  const done = result && result.job === target ? result.output : undefined
  const running = status && (status.job === draft || status.job === target) ? status : undefined
  const active = running && !running.error ? running : undefined
  const error = layoutError ?? (fit && 'error' in fit ? fit.error : undefined) ?? running?.error
  const sheet = useMemo<Design | undefined>(
    () => (output?.flat && layout ? { ...output.flat, fitted: layout.lines } : undefined),
    [output, layout],
  )

  async function process(job?: Job) {
    if (!job) return
    controller.current?.aborter.abort()
    const task = (controller.current = { job, aborter: new AbortController() })
    const { signal } = task.aborter
    const progress = (v: number) => {
      if (!signal.aborted) note({ job, progress: v })
    }
    progress(0)
    try {
      const value = await checkPrint(job, mesh, art.binding, { signal, progress })
      signal.throwIfAborted()
      if (job === draft) setPreview({ job, output: value })
      else setFinal({ job, output: value })
      note(undefined)
    } catch (e) {
      if (!signal.aborted)
        note({ job, progress: 0, error: e instanceof Error ? e.message : '转印失败，请重试。' })
    } finally {
      if (controller.current === task) controller.current = undefined
    }
  }
  useEffect(() => {
    setFinal(undefined)
    setPreview(undefined)
    note(undefined)
    void process(draft)
    return () => controller.current?.aborter.abort()
  }, [draft])
  useEffect(() => {
    // The previous render's status may still refer to another paper.
    // Only cancel the live task if the user actually replaced its target.
    const job = controller.current?.job
    if (job && job !== draft && job !== target) cancel()
  }, [target])
  function cancel() {
    controller.current?.aborter.abort()
    controller.current = undefined
    note(undefined)
  }
  return {
    layout,
    output,
    sheet,
    done,
    error,
    active,
    preparing: trial && !fit && !layoutError,
    previewing: !!active && active.job === draft,
    target,
    draft,
    cancel,
    prepare: () => process(target),
    retry: () => process(running?.job ?? draft),
  }
}
