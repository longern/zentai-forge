import { trialDevice } from '../../engine/gpu.ts'
import { pattern } from '../pattern.ts'
import { loadBlock } from './template.ts'
import { sew } from './trial.ts'
import type { Request } from './client.ts'
import { materialSupport } from './criteria.ts'
import { revise } from './revise.ts'

self.onmessage = async ({ data }: MessageEvent<Request>) => {
  try {
    if (!(await trialDevice())) {
      self.postMessage({ type: 'unavailable' })
      return
    }
    const { mesh, mode, fabric, retest } = data
    const signal = new AbortController().signal
    const b = await loadBlock(signal)
    const notify = (stage: string, steps: number) =>
      self.postMessage({ type: 'progress', stage, steps })
    const value = data.revise
      ? await revise(b, pattern(mesh), fabric, data.revise, signal, notify)
      : await sew(
          b,
          pattern(mesh),
          mode,
          fabric,
          signal,
          notify,
          1024,
          retest ? { ...materialSupport, backing: 0 } : materialSupport,
          retest,
        )
    // Transfer only the per-solve numerical arrays. The template stays
    // intact in the worker. Paper and raw may alias at a fixed print width.
    const transfer = new Set<ArrayBuffer>()
    const trials = 'report' in value ? [value] : [value.supported, value.contact]
    for (const trial of trials)
      for (const array of Object.values(trial))
        if (ArrayBuffer.isView(array) && array.buffer instanceof ArrayBuffer)
          transfer.add(array.buffer)
    self.postMessage({ type: 'done', value }, { transfer: [...transfer] })
  } catch (err) {
    self.postMessage({ type: 'error', message: err instanceof Error ? err.message : '试缝失败' })
  }
}
