import { fabricFaces, reviewBand, reviewTexture } from './transfer/preview.ts'
import { loadBlock } from '../simulation/sewn/template.ts'
import { solvedCharts } from './transfer/template.ts'
import { project } from './transfer/project.ts'
import { guideFile } from './guides.ts'
import { rimPixels, verifyFile } from './proof.ts'
import { readDesign } from '../engine/glb.ts'
import { materialSource, previewInk } from './ink.ts'
import { fitMannequin } from '../engine/mannequin.ts'
import { textureOpenings, vertexOpenings } from '../engine/surface.ts'
import regions from '../engine/regions.json' with { type: 'json' }
import { inspect, mask, materialLayer } from './source.ts'
import { pyramid, pyramidSink } from './pyramid.ts'
import { produce } from './export.ts'
import type { Request, Reply, Source } from './plan.ts'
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
    if ('exposed' in data) {
      const mannequin = await fitMannequin(data.mesh, data.exposed)
      if (!mannequin) throw Error('这份剪裁没有露肤区域。')
      send({ mannequin }, [
        mannequin.positions.buffer,
        mannequin.normals.buffer,
        mannequin.index.buffer,
      ])
      return
    }
    if ('guides' in data) {
      send({
        guides: await guideFile(data.guides, data.cm, data.inferred, progress, data.lines),
      })
      return
    }
    if ('input' in data) {
      const imported = data.model && (await readDesign(data.input, data.model.mesh))
      // A single original, aligned texture can use the same path as
      // an uploaded UV guide image. Non-atlas GLBs always keep materials.
      let source: Source
      if (imported) {
        const bitmap = imported.image && (await materialLayer(imported.image))
        if (
          bitmap &&
          bitmap.width >= 96 &&
          bitmap.width <= 18000 &&
          bitmap.width * 4 === bitmap.height * 3 &&
          (bitmap.channels || bitmap.width * bitmap.height <= 17000000)
        ) {
          source = { width: bitmap.width, height: bitmap.height, layers: [bitmap] }
        } else
          source = await materialSource(
            imported.paint,
            (v) => progress(v * 0.72),
            !!imported.image,
            data.model?.mesh,
          )
      } else source = await inspect(data.input, data.pack)
      const { preview, tiles, onlyCoverage } = source.model
        ? await previewInk(
            source,
            source.model.textures.length ? (v) => progress(0.72 + 0.28 * v) : progress,
          )
        : await pyramid(source, progress, !!imported)
      if (onlyCoverage) source.alpha = 'uv-coverage'
      const binding = imported?.binding
      let body
      if (data.model && imported) {
        const { mesh } = data.model
        const { width, height } = preview
        let open
        if (binding) open = vertexOpenings(mesh, binding)
        else if (!onlyCoverage) {
          const size = { width, height }
          const ctx = new OffscreenCanvas(width, height).getContext('2d')!
          ctx.drawImage(preview, 0, 0)
          const rgba = ctx.getImageData(0, 0, width, height).data
          const paper = mask(Object.values(regions), { x: 0, y: 0, ...size }, size)
          open = textureOpenings(mesh, width, height, rgba, paper)
        } else open = new Uint8Array(mesh.index.length / 3)
        imported.coverage?.forEach((present, f) => {
          if (!present) open[f] = 2
        })
        body = await fitMannequin(mesh, open)
        if (body) source.openings = true
      }
      const transfer = new Set<Transferable>([preview])
      for (const field of [
        body?.positions,
        body?.normals,
        body?.index,
        binding?.vertices,
        binding?.local,
        binding?.parentOf,
        source.model?.surface?.vertices,
        source.model?.surface?.local,
        source.model?.surface?.parentOf,
        source.model?.vertices,
        source.model?.panels,
      ]) {
        if (field?.buffer instanceof ArrayBuffer) transfer.add(field.buffer)
      }
      send(
        {
          source,
          body,
          binding,
          preview,
          tiles,
          previewSize: { width: source.width, height: source.height },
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
    const { job, mesh, binding } = data
    const block = await loadBlock(new AbortController().signal)
    progress(0.01)
    const charts = data.placement ?? (await solvedCharts(mesh, block, job.blank, progress))
    progress(0.07)
    const projection = project(
      mesh,
      block,
      job.blank,
      job.source,
      binding,
      charts.body,
      charts.cloth,
      job.cm,
    )
    const base = 0.09
    progress(base)
    const backend = await produce(
      job,
      async (bytes) => {
        queue.push(bytes)
        size += bytes.byteLength
        if (size >= 1024 * 1024) flush()
      },
      (v) => progress(base + (0.64 - base) * v),
      projection.model,
    )
    flush()
    const type = data.job.format === 'png' ? 'image/png' : 'application/zip'
    const file = new Blob(parts, { type })
    // Build the orbit preview from decoded output bands. Bound GPU texture
    // dimensions without using this reduced image for a single comparison.
    const preview = reviewTexture(job.size)
    const net = { uv: job.blank.net, index: block.triangles }
    const rim = Uint32Array.from(rimPixels(net, job.size)).sort()
    let cursor = 0
    const sheet = pyramidSink(job.size, true)
    const proof = await verifyFile(
      file,
      job.format === 'zip',
      job.size,
      job.source,
      mesh,
      binding,
      (v) => progress(0.64 + 0.36 * v),
      async (y, h, pixels) => {
        await sheet.add(y, h, pixels)
        // verifyFile and the flat sheet above always use the original bytes.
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
        reviewBand(pixels, paper, job.source.openings)
        preview.add(y, h, pixels)
      },
      { projection, outlines: job.outlines },
    )
    if (cursor !== rim.length) throw Error('未能完整检查回贴边界。')
    const readback = preview.finish()
    if (job.source.openings) readback.fabric = fabricFaces(readback, net.uv, net.index)
    const { rgba } = readback
    const flat = sheet.finish()
    const placement = data.placement ? undefined : charts
    send({ backend, readback, proof, placement, file: proof.ok ? file : undefined, sheet: flat }, [
      flat.preview,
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
