import type { Lines } from './transfer/layout.ts'
import type { SurfaceBinding } from '../engine/surface.ts'
import type { MeshData } from '../engine/mesh.ts'
import { mannequinColor } from '../engine/atlas.ts'
import {
  checkOutput,
  type Reply,
  type Request,
  type Size,
  type PrintJob,
  type ModelInput,
} from './plan.ts'

type Result = Exclude<Reply, { progress: number } | { error: string }>
export type Controls = { signal: AbortSignal; progress: (n: number) => void }
function run(request: Request, controls?: Controls) {
  return new Promise<Result>((resolve, reject) => {
    controls?.signal.throwIfAborted()
    const worker = new Worker(new URL('./worker.ts', import.meta.url), {
      type: 'module',
    })
    const close = () => {
      worker.terminate()
      controls?.signal.removeEventListener('abort', cancel)
    }
    const cancel = () => {
      close()
      reject(new DOMException('Cancelled', 'AbortError'))
    }
    controls?.signal.addEventListener('abort', cancel, { once: true })
    worker.onmessage = ({ data }: MessageEvent<Reply>) => {
      if ('progress' in data) {
        controls?.progress(data.progress)
        return
      }
      close()
      if ('error' in data) reject(Error(data.error))
      else resolve(data)
    }
    worker.onerror = () => {
      close()
      reject(Error('浏览器无法启动图像处理，请更新浏览器后重试。'))
    }
    const transfer = 'input' in request && request.model ? [request.model.data] : []
    worker.postMessage(request, transfer)
  })
}

export async function exportGuides(
  guides: Size,
  cm: number,
  inferred: boolean,
  controls: Controls,
  lines?: Lines,
) {
  const result = await run({ guides, cm, inferred, lines }, controls)
  if (!('guides' in result)) throw Error('未能生成细线图层。')
  return result.guides
}

export async function prepare(input: Blob, pack = false, controls?: Controls, model?: ModelInput) {
  const result = await run({ input, pack, model }, controls)
  if (!('preview' in result)) throw Error('贴图无法读取。')
  const { source, tiles, preview } = result
  const canvas = document.createElement('canvas')
  canvas.width = preview.width
  canvas.height = preview.height
  const g = canvas.getContext('2d')!
  g.drawImage(preview, 0, 0)
  preview.close()
  let surface: HTMLCanvasElement | undefined
  if (source.model && !result.binding) {
    surface = document.createElement('canvas')
    surface.width = canvas.width
    surface.height = canvas.height
    const ctx = surface.getContext('2d')!
    ctx.fillStyle = mannequinColor
    ctx.fillRect(0, 0, surface.width, surface.height)
    ctx.drawImage(canvas, 0, 0)
  }
  const check = document.createElement('canvas').getContext('2d')!
  check.drawImage(canvas, 0, 0, 60, 80)
  const pixels = check.getImageData(0, 0, 60, 80).data
  const blank = pixels.every((v, i) => v === pixels[i % 4])
  return {
    source,
    tiles,
    canvas,
    surface,
    previewSize: result.previewSize,
    blank,
    coverage: result.coverage,
    binding: result.binding,
  }
}

type Picker = (options: {
  suggestedName: string
  types: { description: string; accept: Record<string, string[]> }[]
}) => Promise<FileSystemFileHandle>
const picker = (globalThis as { showSaveFilePicker?: Picker }).showSaveFilePicker
export const canSaveDirectly = !!picker && window.self === window.top
// Dropped with the simulation, never shared across wearers. Changing
// the cut allowance repacks the paper but preserves the sewn surface.
const placements = new WeakMap<
  Float32Array,
  { mesh: MeshData; initial: Float32Array; value: import('./transfer/template.ts').Registration }
>()
export async function checkPrint(
  job: PrintJob,
  mesh: MeshData,
  binding: SurfaceBinding | undefined,
  controls: Controls,
) {
  checkOutput(job.source, job.size)
  const png = job.format === 'png'
  const name = 'Zentai-fitted-' + job.size.width + (png ? '.png' : '.zip')
  const { initial, settled } = job.blank
  const prior = placements.get(settled)
  const placement = prior?.mesh === mesh && prior.initial === initial ? prior.value : undefined
  const result = await run({ job, mesh, binding, placement }, controls)
  if (!('proof' in result)) throw Error('未能生成图稿。')
  const { sheet, placement: computed, ...verified } = result
  if (computed) placements.set(settled, { mesh, initial, value: computed })
  let flat
  if (sheet) {
    const canvas = document.createElement('canvas')
    canvas.width = sheet.preview.width
    canvas.height = sheet.preview.height
    canvas.getContext('2d')!.drawImage(sheet.preview, 0, 0)
    sheet.preview.close()
    flat = {
      canvas,
      name,
      previewSize: job.size,
      tiles: sheet.tiles,
      source: { ...job.size, layers: [] },
    }
  }
  const print = {
    ...job.size,
    cm: job.cm,
    allowanceMm: job.blank.allowance,
    checked: verified.proof.ok && !!verified.file,
  }
  return { ...verified, name, flat, readback: { ...verified.readback, net: job.blank.net, print } }
}
export async function saveChecked(file: Blob, name: string, signal: AbortSignal) {
  if (!picker) throw Error('当前浏览器不支持直接写入磁盘。')
  const png = file.type === 'image/png'
  const handle = await picker.call(window, {
    suggestedName: name,
    types: [
      {
        description: png ? 'PNG 版图' : '分区 ZIP',
        accept: png ? { 'image/png': ['.png'] } : { 'application/zip': ['.zip'] },
      },
    ],
  })
  signal.throwIfAborted()
  await file.stream().pipeTo(await handle.createWritable(), { signal })
}
