import { test } from 'node:test'
import assert from 'node:assert/strict'
import { deflateSync, inflateSync, crc32 } from 'node:zlib'
import { zipSync, strToU8 } from 'fflate'
import paths from '../src/engine/regions.json' with { type: 'json' }
import { encode, decode, signature, type Bytes } from '../src/print/png.ts'
import { inspect } from '../src/print/source.ts'
import { plan, validateSize, manifest, checkPack, levels, type Job } from '../src/print/plan.ts'
import { cpu } from '../src/print/resample.ts'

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
  sample: false,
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
      assert.deepEqual([payload.readUInt32BE(0), payload.readUInt32BE(4), payload[8]], [8000, 8000, 1])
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
      0, 10, 20, 30, 40, 50, 60, 1, 10, 20, 30, 30, 30, 30, 2, 0, 0, 0, 0, 0, 0, 3, 5, 10, 15, 15, 15,
      15, 4, 0, 0, 0, 0, 0, 0,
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

test('interpolation is identical across crop edges and uses premultiplied alpha', () => {
  const model = { ...job, source: { width: 2, height: 2, layers: [] }, size: { width: 8, height: 8 } }
  const pixels = new Uint8Array([255, 0, 0, 255, 0, 255, 0, 0, 0, 0, 255, 255, 0, 255, 0, 0])
  const run = (x: number, y: number, width: number, height: number) =>
    cpu(model, {
      pixels,
      first: 0,
      rect: { x, y, width, height },
      mask: new Uint8Array(width * height).fill(255),
    })
  const all = run(0, 0, 8, 8)
  assert.equal(all[4 * 4 + 1], 0)
  assert.equal(all[4 * 4], 255)
  assert.deepEqual(
    all.subarray(32 * 3, 32 * 4),
    new Uint8Array([...run(0, 3, 3, 1), ...run(3, 3, 5, 1)]),
  )
  assert.deepEqual(all.subarray(32 * 4), run(0, 4, 8, 4))
})

test('only a complete standard pack with the original pixel placements can be reopened', async () => {
  const info = manifest(job),
    panels = checkPack(info)
  assert.equal(Object.keys(panels).length, 11)
  assert.throws(() => checkPack(manifest({ ...job, sample: true })))
  const files: Record<string, Uint8Array> = { 'layout.json': strToU8(JSON.stringify(info)) }
  for (const [key, r] of Object.entries(panels)) {
    const pixels = new Uint8Array(r.width * r.height * 4)
    files[key + '.png'] = await collect(encode(r.width, r.height, 800, bands(pixels, r.width * 4 * 64)))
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
