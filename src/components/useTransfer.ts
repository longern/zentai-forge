import { useEffect, useMemo, useRef, useState } from 'preact/hooks'
import type { Design } from '../engine/art'
import type { MeshData } from '../engine/mesh'
import type { Trial } from '../simulation/sewn/trial'
import { printLayout } from '../print/transfer/layout'
import { checkPrint } from '../print/client'
import { type Format, type PrintJob as Job, nativePrintSize, plan } from '../print/plan'
import { useAllowance } from './Allowance'

type Ready = Awaited<ReturnType<typeof checkPrint>>
type Result = { draft: Job; job: Job; output: Ready }

export function useTransfer(
  mesh: MeshData,
  art: Design | undefined,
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
    if (!layout || !art) return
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
    if (!draft || !art) return
    const { size } = plan(art.source, scale, draft.cm)
    return format === draft.format &&
      size.width === draft.size.width &&
      size.height === draft.size.height
      ? draft
      : { ...draft, format, size }
  }, [draft, scale, format])
  // The first file is a small, quick proof. The definitive file starts
  // automatically, and can be inspected while looking at either page.
  const [result, setResult] = useState<Result>()
  const [status, note] = useState<{ target: Job; job: Job; progress: number; error?: string }>()
  const [retry, again] = useState(0)
  const controller = useRef<AbortController | undefined>(undefined)
  // The same design and cloth can reuse their last display when changing
  // size or format. Only the exact new file may be approved or saved.
  const output = result && result.draft === draft ? result.output : undefined
  const done = result && result.job === target ? result.output : undefined
  const running = status && status.target === target ? status : undefined
  const active = running && !running.error ? running : undefined
  const error = layoutError ?? (fit && 'error' in fit ? fit.error : undefined) ?? running?.error
  const sheet = useMemo<Design | undefined>(
    () => (output?.flat && layout ? { ...output.flat, fitted: layout.lines } : undefined),
    [output, layout],
  )
  useEffect(() => {
    if (!target || !draft || !art) {
      setResult(undefined)
      note(undefined)
      return
    }
    const next = target,
      design = art
    const job = new AbortController()
    controller.current = job
    const { signal } = job
    const first = output ? undefined : draft
    const currentDraft = draft
    async function renderFile(page: Job) {
      const progress = (v: number) => {
        if (!signal.aborted) note({ target: next, job: page, progress: v })
      }
      progress(0)
      try {
        const value = await checkPrint(page, mesh, design.binding, { signal, progress })
        signal.throwIfAborted()
        setResult({ draft: currentDraft, job: page, output: value })
        return true
      } catch (e) {
        if (!signal.aborted && page === next)
          note({
            target: next,
            job: page,
            progress: 0,
            error: e instanceof Error ? e.message : '展开失败，请重试。',
          })
        return false
      }
    }
    async function start() {
      // Skip a failed optional preview. Only the requested final output
      // can authorize a download, even if both checks used the same pixels.
      if (first && first !== next) await renderFile(first)
      if (!signal.aborted && (await renderFile(next)) && !signal.aborted) note(undefined)
    }
    if (!output) setResult(undefined)
    void start()
    return () => job.abort()
  }, [draft, target, retry])
  function cancel() {
    controller.current?.abort()
    if (target) note({ target, job: target, progress: 0, error: '已停止生成版图。' })
  }
  return {
    layout,
    output,
    sheet,
    done,
    error,
    active,
    // The layout can become available one frame before the worker starts.
    // Never show the Retry action during that normal hand-off.
    preparing: (!!trial && !fit && !layoutError) || (!!target && !done && !running),
    previewing: !!active && active.job === draft && draft !== target,
    target,
    cancel,
    retry: () => again((n) => n + 1),
  }
}
