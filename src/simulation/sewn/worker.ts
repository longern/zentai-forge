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
    self.postMessage({ type: 'done', value })
  } catch (err) {
    self.postMessage({ type: 'error', message: err instanceof Error ? err.message : '试缝失败' })
  }
}
