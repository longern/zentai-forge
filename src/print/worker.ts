import { guideFile } from './guides.ts'
import { rimPixels, verifyFile } from './proof.ts'
import { readGarment } from '../engine/glb.ts'
import { materialSource, previewInk } from './ink.ts'
import { mannequinColor } from '../engine/atlas.ts'
import { inspect, mask } from './source.ts'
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
  try {
    if ('guides' in data) {
      send({
        guides: await guideFile(data.guides, data.cm, data.inferred, progress),
      })
      return
    }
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
    // Only send back the exact compressed bytes that passed the read-back.
    // Keep Blob chunks instead of a full-resolution RGBA buffer.
    const parts: Blob[] = [],
      queue: Bytes[] = []
    let size = 0
    function flush() {
      if (!size) return
      const blob = new Blob(queue)
      queue.length = 0
      size = 0
      parts.push(blob)
    }
    const backend = await produce(
      data.job,
      async (bytes) => {
        queue.push(bytes)
        size += bytes.byteLength
        if (size >= 1024 * 1024) flush()
      },
      (v) => progress(0.64 * v),
    )
    flush()
    const type = data.job.format === 'png' ? 'image/png' : 'application/zip'
    const file = new Blob(parts, { type })
    const { job, mesh, binding } = data
    // Build the orbit preview from decoded output bands. Bound GPU texture
    // dimensions without using this reduced image for a single comparison.
    const factor = 2 ** Math.max(0, Math.ceil(Math.log2(job.size.height / 4096)))
    const preview = new OffscreenCanvas(
      Math.ceil(job.size.width / factor),
      Math.ceil(job.size.height / factor),
    )
    const ctx = preview.getContext('2d')!
    ctx.imageSmoothingQuality = 'high'
    const strip = new OffscreenCanvas(Math.min(2048, job.size.width), 128)
    const g = strip.getContext('2d')!
    const background = job.source.model ? mannequinColor : '#ffffff'
    const skin = [1, 3, 5].map((i) => parseInt(background.slice(i, i + 2), 16))
    const rim = Uint32Array.from(rimPixels(mesh, job.size)).sort()
    let cursor = 0
    const proof = await verifyFile(
      file,
      job.format === 'zip',
      job.size,
      job.source,
      mesh,
      binding,
      (v) => progress(0.64 + 0.36 * v),
      (y, h, pixels) => {
        // A blank part of a cut is mannequin, but outside the cut has no
        // surface at all. Weight the preview by the independent path mask.
        // verifyFile has already gathered the unmodified sample bytes.
        const paper = mask(
          Object.values(job.outlines),
          { x: 0, y, width: job.size.width, height: h },
          job.size,
        )
        const start = y * job.size.width
        while (cursor < rim.length && rim[cursor] < start + job.size.width * h) {
          if (!paper[rim[cursor++] - start])
            throw Error('回贴边界超出了裁片覆盖范围。请使用更高的输出分辨率。')
        }
        for (let i = 0; i < paper.length; i++) {
          const a = pixels[i * 4 + 3],
            coverage = paper[i]
          if (a === coverage) continue
          if (coverage) {
            const fraction = Math.min(1, a / coverage)
            for (let j = 0; j < 3; j++)
              pixels[i * 4 + j] = Math.round(skin[j] + fraction * (pixels[i * 4 + j] - skin[j]))
          }
          pixels[i * 4 + 3] = coverage
        }
        const line = new ImageData(new Uint8ClampedArray(pixels.buffer), job.size.width, h)
        for (let x = 0; x < job.size.width; x += strip.width) {
          const w = Math.min(job.size.width - x, strip.width)
          g.putImageData(line, -x, 0, x, 0, w, h)
          ctx.drawImage(strip, 0, 0, w, h, x / factor, y / factor, w / factor, h / factor)
        }
      },
    )
    if (cursor !== rim.length) throw Error('未能完整检查回贴边界。')
    const { width, height } = preview
    const rgba = new Uint8Array(ctx.getImageData(0, 0, width, height).data.buffer)
    // Mipmaps must average coverage and the corresponding colour mass.
    for (let i = 0; i < rgba.length; i += 4) {
      const a = rgba[i + 3]
      if (a === 255) continue
      for (let c = 0; c < 3; c++) rgba[i + c] = Math.round((rgba[i + c] * a) / 255)
    }
    const readback = { width, height, rgba }
    send({ backend, readback, proof, file: proof.ok ? file : undefined }, [
      rgba.buffer,
      proof.distortion.buffer as ArrayBuffer,
      proof.errors.buffer as ArrayBuffer,
    ])
  } catch (e) {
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
