import { trialDevice } from '../../engine/gpu.ts'
import type { Pattern } from '../pattern.ts'
import type { Fabric } from '../stitch.ts'
import type { FitMode } from './fit.ts'
import type { Progress } from './relax.ts'
import type { Trial } from './trial.ts'
import type { Seed, Revision } from './revise.ts'
import { loadBlock } from './template.ts'
import { materialSupport } from './criteria.ts'

export type Request = {
  mesh: Pattern['mesh']
  mode: FitMode
  fabric: Fabric
  retest?: Float64Array
  revise?: Seed
}
type Response =
  | { type: 'progress'; stage: string; steps: number }
  | { type: 'error'; message: string }
  | { type: 'done'; value: Trial | Revision }
  | { type: 'unavailable' }

// A second trial often follows the first immediately (e.g. releasing
// backing on the same pattern). Keep one *idle* worker, not a queue:
// parallel requests and cancelled jobs must never share a message port.
let idle: { worker: Worker; timer: ReturnType<typeof setTimeout> } | undefined
function acquire() {
  if (!idle) return new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' })
  const { worker, timer } = idle
  idle = undefined
  clearTimeout(timer)
  return worker
}

function recycle(worker: Worker) {
  worker.onmessage = null
  worker.onerror = null
  worker.onmessageerror = null
  const timer = setTimeout(() => {
    if (idle?.worker === worker) idle = undefined
    worker.terminate()
  }, 45000)
  idle = { worker, timer }
}

async function workerRun(input: Request, signal: AbortSignal, onStep: Progress) {
  const worker = acquire()
  let complete = false
  let abort: () => void
  try {
    return await new Promise<Trial | Revision | undefined>((resolve, reject) => {
      abort = () => reject(signal.reason)
      signal.addEventListener('abort', abort, { once: true })
      worker.onerror = (event) => reject(Error(event.message))
      worker.onmessageerror = () => reject(Error('无法读取试缝计算结果。'))
      worker.onmessage = ({ data }: MessageEvent<Response>) => {
        if (data.type === 'progress') onStep(data.stage, data.steps)
        else if (data.type === 'done') {
          complete = true
          resolve(data.value)
        } else if (data.type === 'unavailable') resolve(undefined)
        else reject(Error(data.message))
      }
      worker.postMessage(input)
    })
  } finally {
    signal.removeEventListener('abort', abort!)
    if (complete && !signal.aborted && !idle) recycle(worker)
    else worker.terminate()
  }
}

export async function runTrial(
  p: Pattern,
  fabric: Fabric,
  mode: FitMode,
  signal: AbortSignal,
  onStep: Progress,
  retest?: Float64Array,
) {
  signal.throwIfAborted()
  onStep('载入试缝模板', 0)
  if (typeof Worker !== 'undefined') {
    const v = await workerRun({ mesh: p.mesh, mode, fabric, retest }, signal, onStep)
    if (v && 'report' in v) return v
  }
  // Safari versions exposing WebGPU only on the window can still run.
  signal.throwIfAborted()
  if (!(await trialDevice())) throw Error('整件试缝需要支持 WebGPU 的设备。')
  const [{ sew }, block] = await Promise.all([import('./trial.ts'), loadBlock(signal)])
  return sew(
    block,
    p,
    mode,
    fabric,
    signal,
    onStep,
    1024,
    retest ? { ...materialSupport, backing: 0 } : materialSupport,
    retest,
  )
}

export async function runRevision(
  p: Pattern,
  fabric: Fabric,
  seed: Seed,
  signal: AbortSignal,
  onStep: Progress,
) {
  signal.throwIfAborted()
  onStep('准备联合调整', 0)
  if (typeof Worker !== 'undefined') {
    const response = await workerRun(
      { mesh: p.mesh, mode: 'balanced', fabric, revise: seed },
      signal,
      onStep,
    )
    if (response && 'supported' in response) return response
  }
  signal.throwIfAborted()
  if (!(await trialDevice())) throw Error('整件试缝需要支持 WebGPU 的设备。')
  const [{ revise }, b] = await Promise.all([import('./revise.ts'), loadBlock(signal)])
  return revise(b, p, fabric, seed, signal, onStep)
}
