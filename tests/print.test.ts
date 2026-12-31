import { test } from 'node:test'
import assert from 'node:assert/strict'
import { deflateSync, inflateSync, crc32 } from 'node:zlib'
import { zipSync, strToU8 } from 'fflate'
import paths from '../src/engine/regions.json' with { type: 'json' }
import { encode, decode, signature, type Bytes } from '../src/print/png.ts'
import { inspect, mask, matchesUVMask, bands as decodeBands } from '../src/print/source.ts'
import {
  plan,
  nativePrintSize,
  checkOutput,
  validateSize,
  manifest,
  checkPack,
  levels,
  type Job,
} from '../src/print/plan.ts'
import { cpu } from '../src/print/resample.ts'
import { reviewTexture } from '../src/print/transfer/preview.ts'

async function collect(iter: AsyncIterable<Bytes>) {
  const data: Bytes[] = []
  for await (const part of iter) data.push(part)
  return Buffer.concat(data)
}
async function* bands(bytes: Bytes, step: number) {
  for (let i = 0; i < bytes.length; i += step) yield bytes.subarray(i, i + step)
}
function pngChunk(tag: string, data: Bytes) {
  const bytes = Buffer.alloc(data.length + 12)
  bytes.writeUInt32BE(data.length)
  bytes.write(tag, 4)
  bytes.set(data, 8)
  bytes.writeUInt32BE(crc32(bytes.subarray(4, -4)), bytes.length - 4)
  return bytes
}
const job: Job = {
  size: { width: 1200, height: 1600 },
  source: { width: 300, height: 400, layers: [] },
  outlines: paths,
  cm: 150,
  format: 'zip',
}

test('print scale is separate from source PPI and from the viewing pyramid', () => {
  const source = { width: 2400, height: 3200 }
  assert.deepEqual(plan(source, 0, 150).size, source)
  for (const [scale, width, density] of [
    [4, 4800, 81.28],
    [10, 12000, 203.2],
    [15, 18000, 304.8],
  ]) {
    const out = plan(source, scale, 150)
    assert.equal(out.size.width, width)
    assert.equal(out.sourcePpi, 40.64)
    assert.equal(out.cmHeight, 200)
    assert.equal(out.outputPpi, density)
    assert.ok(out.size.height / 2 ** levels(out.size) <= 2048)
    validateSize(width, out.size.height)
  }
  assert.equal(plan(source, 10, 0).valid, false)
  assert.throws(() => validateSize(18003, 24004))
  assert.throws(() => validateSize(12000, 13000))
})

test('a rounded source is sampled whole on a square physical pixel grid without enlarging it', () => {
  for (const [width, height] of [
    [11999, 16000],
    [12000, 15999],
    [3001, 3998],
    [18000, 24000],
  ]) {
    const source = { width, height, layers: [] }
    validateSize(width, height)
    const p = plan(source, 0, 150)
    assert.equal(p.cmHeight, 200)
    assert.equal(p.size.width * 4, p.size.height * 3)
    assert.ok(p.size.width <= width && p.size.height <= height)
    assert.ok(p.size.width + 3 > width || p.size.height + 4 > height)
    checkOutput(source, p.size)
    checkOutput(source, nativePrintSize(source, 3000))
    if (width * 4 !== height * 3) assert.throws(() => checkOutput(source, source), /比例/)
  }
})

test('review pixels integrate the whole print in premultiplied colour across arbitrary strips', () => {
  for (const [s, k] of [
    [5, 5],
    [6, 3],
    [13, 5],
    [17, 16],
  ]) {
    const size = { width: s * 3, height: s * 4 }
    const data = Uint8Array.from(
      { length: 4 * size.width * size.height },
      (_, i) => (i * 17 + Math.floor(i / 13)) % 256,
    )
    const review = reviewTexture(size, k * 3)
    assert.throws(() => review.finish(), /缺少/)
    assert.throws(() => review.add(1, size.height, data), /不完整/)
    for (let j = 0; j < size.height; j += 7) {
      const n = Math.min(7, size.height - j)
      review.add(j, n, data.subarray(j * size.width * 4, (j + n) * size.width * 4))
    }
    const { width, height, rgba } = review.finish()
    assert.deepEqual([width, height], [3 * k, 4 * k])
    // Independent summation over the common lattice. An input pixel has
    // k x k cells, and a texture pixel contains s x s cells.
    for (let y = 0; y < height; y++)
      for (let x = 0; x < width; x++) {
        const sums = [0, 0, 0, 0]
        for (let j = y * s; j < (y + 1) * s; j++)
          for (let i = x * s; i < (x + 1) * s; i++) {
            const a = 4 * (Math.floor(j / k) * size.width + Math.floor(i / k))
            for (let c = 0; c < 4; c++) sums[c] += data[a + 3] * (c === 3 ? 255 : data[a + c])
          }
        for (let c = 0; c < 4; c++)
          assert.equal(rgba[4 * (y * width + x) + c], Math.round(sums[c] / (s * s * 255)))
      }
  }
})

test('streamed RGBA PNG contains exact pixels, physical scale and valid chunk checksums', async () => {
  const w = 113,
    h = 513
  const data = Uint8Array.from({ length: w * h * 4 }, (_, i) => (i * 59) % 253)
  const file = await collect(encode(w, h, 8000, bands(data, w * 4 * 128)))
  const blocks: Buffer[] = []
  for (let i = 8; i < file.length;) {
    const len = file.readUInt32BE(i),
      tag = file.toString('ascii', i + 4, i + 8)
    const payload = file.subarray(i + 8, i + 8 + len)
    assert.equal(crc32(file.subarray(i + 4, i + 8 + len)), file.readUInt32BE(i + 8 + len))
    if (tag === 'pHYs')
      assert.deepEqual(
        [payload.readUInt32BE(0), payload.readUInt32BE(4), payload[8]],
        [8000, 8000, 1],
      )
    if (tag === 'IDAT') blocks.push(payload)
    i += 12 + len
  }
  assert.equal(file.toString('ascii', 37, 41), 'pHYs')
  const raw = inflateSync(Buffer.concat(blocks))
  assert.equal(raw.length, (w * 4 + 1) * h)
  assert.deepEqual(await collect(decode(new Blob([file]), w, h, 4)), Buffer.from(data))
  file[file.length - 1] ^= 1
  await assert.rejects(collect(decode(new Blob([file]), w, h, 4)))
  await assert.rejects(collect(encode(w, h + 1, 8000, bands(data, w * 4))))
})

test('all five PNG filters decode correctly across split IDAT chunks', async () => {
  const head = Buffer.alloc(13)
  head.writeUInt32BE(2)
  head.writeUInt32BE(5, 4)
  head.set([8, 2], 8)
  const compressed = deflateSync(
    Buffer.from([
      0, 10, 20, 30, 40, 50, 60, 1, 10, 20, 30, 30, 30, 30, 2, 0, 0, 0, 0, 0, 0, 3, 5, 10, 15, 15,
      15, 15, 4, 0, 0, 0, 0, 0, 0,
    ]),
  )
  const file = new Blob([
    signature,
    pngChunk('IHDR', head),
    pngChunk('IDAT', compressed.subarray(0, 5)),
    pngChunk('IDAT', compressed.subarray(5)),
    pngChunk('IEND', new Uint8Array()),
  ])
  const rgb = await collect(decode(file, 2, 5, 3))
  assert.deepEqual([...rgb], Array(5).fill([10, 20, 30, 255, 40, 50, 60, 255]).flat())
})

test('bitmap upscaling is rejected by planning, the export renderer and the import preview', async () => {
  assert.equal(plan(job.source, 10, 150).available, false)
  assert.throws(() => checkOutput(job.source, job.size), /放大/)
  const { produce } = await import('../src/print/export.ts')
  await assert.rejects(
    produce(
      { ...job, blank: null! },
      async () => {},
      () => {},
      null!,
    ),
    /放大/,
  )
  await assert.rejects(
    produce(
      { ...job, blank: null!, size: job.source },
      async () => {},
      () => {},
      null!,
    ),
    /先试穿/,
  )
  assert.throws(
    () =>
      cpu(job, {
        pixels: new Uint8Array(),
        first: 0,
        rect: { ...job.size, x: 0, y: 0 },
        mask: new Uint8Array(),
      }),
    /放大/,
  )
  const model = {
    ...job.source,
    model: { panels: new Uint8Array(), vertices: new Float32Array(), groups: [], textures: [] },
  }
  assert.equal(plan(model, 15, 150).available, true)
  assert.throws(
    () =>
      checkOutput(
        {
          ...model,
          model: {
            ...model.model,
            textures: [{ width: 300, height: 400, x: 0, y: 0, blob: new Blob() }],
          },
        },
        job.size,
      ),
    /放大/,
  )
})
test('area reduction preserves alpha and global pixel alignment across crops', () => {
  const model = {
    ...job,
    source: { width: 3, height: 2, layers: [] },
    size: { width: 2, height: 1 },
  }
  const row = [255, 0, 0, 255, 0, 255, 0, 0, 0, 0, 255, 255]
  const pixels = new Uint8Array([...row, ...row])
  const run = (x: number, width: number) =>
    cpu(model, {
      pixels,
      first: 0,
      rect: { x, y: 0, width, height: 1 },
      mask: new Uint8Array(width).fill(255),
    })
  assert.deepEqual([...run(0, 2)], [255, 0, 0, 170, 0, 0, 255, 170])
  assert.deepEqual([...run(0, 2)], [...run(0, 1), ...run(1, 1)])
})

test('only a complete standard pack with the original pixel placements can be reopened', async () => {
  const info = manifest(job),
    panels = checkPack(info)
  assert.equal(Object.keys(panels).length, 11)
  assert.throws(() => checkPack({ ...info, profile: 'other-template' }))
  const files: Record<string, Uint8Array> = { 'layout.json': strToU8(JSON.stringify(info)) }
  for (const [key, r] of Object.entries(panels)) {
    const pixels = new Uint8Array(r.width * r.height * 4)
    files[key + '.png'] = await collect(
      encode(r.width, r.height, 800, bands(pixels, r.width * 4 * 64)),
    )
  }
  const pack = () => new Blob([zipSync(files, { level: 0 }) as Bytes])
  const s = await inspect(pack(), true)
  assert.equal(s.layers.length, 11)
  assert.equal(s.layers[0].x, panels.M.x)
  info.regions.M.x++
  files['layout.json'] = strToU8(JSON.stringify(info))
  await assert.rejects(inspect(pack(), true), /坐标/)
  delete files['A-L.png']
  await assert.rejects(inspect(pack(), true), /缺少/)
})

test('oversized native images are rejected before allocating a decoded bitmap', async () => {
  const jpeg = new Uint8Array(33)
  jpeg.set([255, 216, 255, 192, 0, 17, 8, 0x40, 0, 0x30, 0])
  await assert.rejects(inspect(new Blob([jpeg]), false), /1700/)
  const webp = new Uint8Array(33)
  webp.set(strToU8('RIFF'))
  webp.set(strToU8('WEBPVP8X'), 8)
  webp.set([0, 48, 0, 0, 64, 0], 24)
  await assert.rejects(inspect(new Blob([webp]), false), /1700/)
})

test('only a byte-identical template mask is coverage, intentional ink alpha survives', async () => {
  const width = 180,
    height = 240,
    size = { width, height }
  const coverage = mask(Object.values(paths), { x: 0, y: 0, ...size }, size)
  const pixels = new Uint8Array(width * height * 4)
  for (let i = 0; i < width * height; i++) pixels.set([12, 67, 143, coverage[i]], 4 * i)
  const inside = coverage.lastIndexOf(255)
  const edge = coverage.findIndex((a) => a > 0 && a < 255)
  assert.ok(inside > 0 && edge > 0)
  for (const modified of [-1, inside, edge, 0]) {
    const raw = pixels.slice()
    if (modified >= 0) raw[modified * 4 + 3] ^= 1
    const src = await inspect(
      new Blob([
        new Uint8Array(await collect(encode(width, height, 1500, bands(raw, 4 * width * 37)))),
      ]),
      false,
    )
    let coverageOnly = true
    for await (const band of decodeBands(src, 31))
      coverageOnly &&= matchesUVMask(src, band.y, band.height, band.pixels)
    assert.equal(coverageOnly, modified === -1)
    if (coverageOnly) src.alpha = 'uv-coverage'
    for await (const band of decodeBands(src, 23)) {
      const start = 4 * width * band.y
      const expected = raw.slice(start, start + band.pixels.length)
      if (coverageOnly)
        for (let i = 3; i < expected.length; i += 4) if (expected[i]) expected[i] = 255
      assert.deepEqual(band.pixels, expected)
    }
  }
})
