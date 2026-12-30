import { Zip, ZipPassThrough, strToU8 } from 'fflate'
import { checkOutput, manifest, type Job, type Rect } from './plan.ts'
import { encode, type Bytes } from './png.ts'
import { inkPainter } from './ink.ts'
import { bands, mask } from './source.ts'
import { blockRows, inputRows, sampler } from './resample.ts'

export async function produce(
  job: Job,
  write: (data: Bytes) => Promise<void>,
  progress: (n: number) => void,
) {
  checkOutput(job.source, job.size)
  const ink = job.source.model ? await inkPainter(job.source, job.size, job.outlines) : undefined
  const render = ink ?? (await sampler(job))
  const { source, size, outlines, format } = job
  const meta = manifest(job),
    panels = Object.entries(meta.regions)
  const total =
    format === 'png' ? size.width * size.height : panels.reduce((n, [, b]) => n + b.width * b.height, 0)
  let done = 0

  async function* renderCrop(box: Rect, key?: string) {
    if ('crop' in render) {
      for await (const { pixels } of render.crop(box, key)) {
        yield pixels
        done += pixels.length / 4
        progress(done / total)
      }
      return
    }
    const paths = key ? [outlines[key]] : Object.values(outlines)
    const scale = source.height / size.height,
      stride = 4 * source.width
    const step = Math.min(blockRows, Math.floor((inputRows - 4) / scale))
    const stream = bands(source, 128, key)
    // Include all input pixels touched by the area filter.
    const queue: { pixels: Bytes; y: number; height: number }[] = []
    try {
      for (let y = box.y; y < box.y + box.height; y += step) {
        const rect = { ...box, y, height: Math.min(step, box.y + box.height - y) }
        const first = Math.max(0, Math.floor(y * scale) - 1)
        const last = Math.min(source.height, Math.ceil((y + rect.height) * scale) + 1)
        while (queue.length && queue[0].y + queue[0].height <= first) queue.shift()
        while (!queue.length || queue.at(-1)!.y + queue.at(-1)!.height < last) {
          const block = await stream.next()
          if (block.done) throw Error('原始贴图无法完整读取。')
          if (block.value.y + block.value.height > first) queue.push(block.value)
        }
        const pixels = new Uint8Array((last - first) * stride)
        for (const b of queue) {
          const from = Math.max(first, b.y),
            to = Math.min(last, b.y + b.height)
          pixels.set(
            b.pixels.subarray((from - b.y) * stride, (to - b.y) * stride),
            (from - first) * stride,
          )
        }
        yield await render.run({ pixels, first, rect, mask: mask(paths, rect, size) })
        done += rect.width * rect.height
        progress(done / total)
      }
    } finally {
      await stream.return(undefined)
    }
  }
  const ppm = Math.round((size.width * 100) / job.cm)
  const png = (box: Rect, key?: string) => encode(box.width, box.height, ppm, renderCrop(box, key))
  try {
    if (format === 'png') {
      for await (const data of png({ ...size, x: 0, y: 0 })) await write(data)
    } else {
      // Store PNGs sequentially. No zipSync or whole-panel canvas.
      const pending: Bytes[] = []
      const zip = new Zip((err, data) => {
        if (err) throw err
        pending.push(data as Bytes)
      })
      async function drain() {
        for (const chunk of pending) if (chunk.length) await write(chunk)
        pending.length = 0
      }
      const info = new ZipPassThrough('layout.json')
      zip.add(info)
      info.push(strToU8(JSON.stringify(meta, null, 2)), true)
      for (const [key, box] of panels) {
        const entry = new ZipPassThrough(key + '.png')
        zip.add(entry)
        for await (const data of png(box, key)) {
          entry.push(data)
          await drain()
        }
        entry.push(new Uint8Array(), true)
        await drain()
      }
      zip.end()
      await drain()
    }
    return render.backend
  } finally {
    render.close()
  }
}
