import { Zip, ZipPassThrough, strToU8 } from 'fflate'
import { checkOutput, manifest, type PrintJob, type Rect, type InkMesh } from './plan.ts'
import { encode, type Bytes } from './png.ts'
import { inkPainter } from './ink.ts'

export async function produce(
  job: PrintJob,
  write: (data: Bytes) => Promise<void>,
  progress: (n: number) => void,
  mapped: InkMesh,
) {
  checkOutput(job.source, job.size)
  if (!job.blank || !mapped?.transfer) throw Error('请先试穿，再转印图案。')
  const render = await inkPainter({ ...job.source, model: mapped }, job.size, job.outlines)
  const { size, format } = job
  const meta = manifest(job),
    panels = Object.entries(meta.regions)
  const total =
    format === 'png'
      ? size.width * size.height
      : panels.reduce((n, [, b]) => n + b.width * b.height, 0)
  let done = 0

  async function* renderCrop(box: Rect, key?: string) {
    for await (const { pixels } of render.crop(box, key)) {
      yield pixels
      done += pixels.length / 4
      progress(done / total)
    }
  }
  const ppm = Math.round((size.width * 100) / job.cm)
  const png = (box: Rect, key?: string) =>
    encode(box.width, box.height, ppm, renderCrop(box, key), true)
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
