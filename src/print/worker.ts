import { readGarment } from '../engine/glb.ts'
import { materialSource, previewInk } from './ink.ts'
import { inspect } from './source.ts'
import { pyramid } from './pyramid.ts'
import { produce } from './export.ts'
import type { Request, Reply } from './plan.ts'
import type { Bytes } from './png.ts'

let last = -1
function send(reply: Reply, transfer: Transferable[] = []) {
  self.postMessage(reply, { transfer })
}
function progress(value: number) {
  const pct = Math.min(99, Math.floor(value * 100))
  if (last !== pct) send({ progress: (last = pct) })
}
self.onmessage = async ({ data }: MessageEvent<Request>) => {
  let stream: FileSystemWritableFileStream | undefined
  try {
    if ('input' in data) {
      const imported = data.model && readGarment(data.model.data, data.model.mesh)
      const source = imported?.paint
        ? await materialSource(imported.paint)
        : await inspect(imported?.image ?? data.input, data.pack)
      const reduced = source.model ? await previewInk(source) : source
      const { preview, tiles } = await pyramid(reduced, progress, Boolean(source.model))
      const binding = imported?.binding
      const transfer = new Set<Transferable>([preview])
      for (const field of [
        binding?.vertices,
        binding?.local,
        binding?.parentOf,
        source.model?.vertices,
        source.model?.panels,
      ]) {
        if (field?.buffer instanceof ArrayBuffer) transfer.add(field.buffer)
      }
      send(
        {
          source,
          binding,
          preview,
          tiles,
          previewSize: { width: reduced.width, height: reduced.height },
          coverage: imported?.coverage,
        },
        [...transfer],
      )
      return
    }
    stream = await data.handle?.createWritable()
    // Batch small IDAT chunks for disk writes. On browsers without a
    // writable file handle only compressed Blob parts are retained.
    const parts: Blob[] = [],
      queue: Bytes[] = []
    let size = 0
    async function flush() {
      if (!size) return
      const blob = new Blob(queue)
      queue.length = 0
      size = 0
      if (stream) await stream.write(blob)
      else parts.push(blob)
    }
    const backend = await produce(
      data.job,
      async (bytes) => {
        queue.push(bytes)
        size += bytes.byteLength
        if (size >= 1024 * 1024) await flush()
      },
      progress,
    )
    await flush()
    await stream?.close()
    const type = data.job.format === 'png' ? 'image/png' : 'application/zip'
    send({ backend, file: stream ? undefined : new Blob(parts, { type }) })
  } catch (e) {
    await stream?.abort().catch(() => {})
    const msg = e instanceof Error ? e.message : ''
    send({
      error: /[\u4e00-\u9fff]/.test(msg)
        ? msg
        : 'input' in data
          ? '无法读取文件，请检查贴图或分区包。'
          : '导出未完成，请检查可用空间或降低分辨率。',
    })
  }
}
