import { test } from 'node:test'
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import assert from 'node:assert/strict'
import { createTemplate } from '../src/engine/mesh.ts'
import { encodeGLB, readDesign, readGarment } from '../src/engine/glb.ts'
import { materialSource, materialSize } from '../src/print/ink.ts'
import { encode } from '../src/print/png.ts'
import { checkOutput, type Source } from '../src/print/plan.ts'
import { materialLayer, inspect } from '../src/print/source.ts'
import { materialUV, pigment, record } from '../src/print/transfer/pigment.ts'
import { pageSpans, packedMaterial } from '../src/print/transfer/pages.ts'
import {
  buildPages,
  pageBuilder,
  pageReader,
  samplePages,
  pageSize,
  side,
} from '../src/print/transfer/cache.ts'
import { wrap, samplerMode, textureTransform } from '../src/engine/texture.ts'
const { validateBytes } = createRequire(import.meta.url)('gltf-validator')
const make = await createTemplate(
  new Uint8Array(readFileSync(new URL('../public/garment.bin', import.meta.url))).buffer,
)
const body = await make({})
async function image(w: number, h: number, pixels?: Uint8Array<ArrayBuffer>) {
  const chunks = []
  async function* scan() {
    yield pixels ?? new Uint8Array(w * h * 4).fill(127)
  }
  for await (const chunk of encode(w, h, 1000, scan())) chunks.push(chunk)
  return new Uint8Array(await new Blob(chunks).arrayBuffer())
}

// A normal indexed mesh split into two materials. Both primitive order and
// corner order change. UV0 is deliberately wrong for the second material.
async function design() {
  const buffers = [{ byteLength: 0 }]
  const bufferViews: { buffer: number; byteOffset: number; byteLength: number; target?: number }[] =
    []
  const chunks: ArrayBufferView[] = []
  function push(data: ArrayBufferView, target?: number) {
    const b = buffers[0],
      id = chunks.length
    chunks.push(data)
    bufferViews.push({ buffer: 0, byteOffset: b.byteLength, byteLength: data.byteLength, target })
    b.byteLength += 4 * Math.ceil(data.byteLength / 4)
    return id
  }
  const min = [Infinity, Infinity, Infinity],
    max = min.map(() => -Infinity)
  body.positions.forEach((x, i) => {
    min[i % 3] = Math.min(min[i % 3], x)
    max[i % 3] = Math.max(max[i % 3], x)
  })
  const faces: number[][] = [[], []]
  for (let j = body.index.length - 3; j >= 0; j -= 3) {
    const [x, y, z] = body.index.subarray(j, j + 3)
    faces[(j / 3) % 2].push(y, z, x)
  }
  const uv0 = Float32Array.from(body.uv, (_, i) => (i % 2 ? body.uv[i - 1] : 1 - body.uv[i + 1]))
  const uv1 = Uint16Array.from(body.uv, (x) => Math.round(x * 65535))
  const count = body.positions.length / 3
  const accessors = [
    { bufferView: push(body.positions, 34962), type: 'VEC3', componentType: 5126, count, min, max },
    { bufferView: push(uv0, 34962), type: 'VEC2', componentType: 5126, count },
    { bufferView: push(uv1, 34962), type: 'VEC2', normalized: true, componentType: 5123, count },
    ...faces.map((a) => ({
      bufferView: push(Uint16Array.from(a), 34963),
      type: 'SCALAR',
      componentType: 5123,
      count: a.length,
    })),
  ]
  const images = [
    { bufferView: push(await image(1024, 1024)), mimeType: 'image/png' },
    { bufferView: push(await image(257, 131)), mimeType: 'image/png' },
  ]
  const doc = {
    asset: { version: '2.0' },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0 }],
    meshes: [
      {
        primitives: [
          { attributes: { POSITION: 0, TEXCOORD_0: 1 }, indices: 3, material: 0 },
          { attributes: { POSITION: 0, TEXCOORD_0: 1, TEXCOORD_1: 2 }, indices: 4, material: 1 },
        ],
      },
    ],
    images,
    textures: [{ source: 0 }, { source: 1, sampler: 0 }],
    samplers: [{ wrapS: 33648, wrapT: 33071 }],
    extensionsUsed: ['KHR_texture_transform'],
    extensionsRequired: ['KHR_texture_transform'],
    materials: [
      { pbrMetallicRoughness: { baseColorTexture: { index: 0 } } },
      {
        pbrMetallicRoughness: {
          baseColorTexture: {
            index: 1,
            texCoord: 0,
            extensions: {
              KHR_texture_transform: { texCoord: 1, scale: [2, 0.5], offset: [-1, 0.25] },
            },
          },
        },
      },
    ],
    buffers,
    bufferViews,
    accessors,
  }
  return { doc, encode: () => encodeGLB(doc, chunks), uv0, uv1 }
}
test('custom islands, per-primitive UV channels, integer UVs, transforms and mixed image sizes survive file import', async () => {
  const fixture = await design()
  const bytes = fixture.encode()
  const report = await validateBytes(new Uint8Array(bytes))
  assert.equal(report.issues.numErrors, 0, JSON.stringify(report.issues.messages.slice(0, 3)))
  const buffer = readGarment(bytes, body)
  const imported = await readDesign(new Blob([bytes]), body)
  assert.equal(imported.coverage, undefined)
  assert.equal(imported.image, undefined)
  assert.deepEqual(imported.paint.surface?.vertices, buffer.paint.surface?.vertices)
  const src = await materialSource(imported.paint)
  assert.deepEqual(
    src.model!.textures.map((l) => [l.width, l.height]),
    [
      [1024, 1024],
      [257, 131],
    ],
  )
  assert.equal(src.model!.surface!.groups[1].wrap, samplerMode({ wrapS: 33648, wrapT: 33071 }))
  const count = body.index.length / 3
  const p = pigment(src, undefined, count)
  assert.equal(p.plain, true)
  const parents = Uint32Array.from({ length: count }, (_, i) => i)
  const v = new Float32Array(count * 18)
  for (let j = 0; j < count; j++) {
    v[18 * j + 8] = 1
    v[18 * j + 15] = 1
  }
  const transfer = { ...p, parents, borders: new Float32Array() }
  materialUV(v, transfer)
  assert.equal(packedMaterial(transfer, 1), 16 + samplerMode({ wrapS: 33648, wrapT: 33071 }))
  assert.equal(packedMaterial(transfer, 0), samplerMode())
  for (let i = 0; i < body.index.length; i++) {
    const f = Math.floor(i / 3),
      index = body.index[i] * 2
    if (i % 3 === 0) assert.equal(p.pigments[f * record + 18], 1 + (f % 2))
    const x = f % 2 ? (fixture.uv1[index] / 65535) * 2 - 1 : fixture.uv0[index]
    const y = f % 2 ? (fixture.uv1[index + 1] / 65535) * 0.5 + 0.25 : fixture.uv0[index + 1]
    assert.ok(Math.abs(v[6 * i + 4] - x) < 2e-7 && Math.abs(v[6 * i + 5] - y) < 2e-7)
  }
  // A tiny material must not impose its dimensions on all other regions.
  const [a, b] = src.model!.textures
  const size = materialSize({ ...src.model!, textures: [{ ...a, width: 8192, height: 8192 }, b] })
  assert.ok(size.width > 7000 && size.width < 7200)
  checkOutput({ ...src, ...size }, { width: 4800, height: 6400 })
  // Broken references cannot silently fall back to UV0.
  const second = fixture.doc.materials[1].pbrMetallicRoughness.baseColorTexture
  second.extensions!.KHR_texture_transform.texCoord = 7
  await assert.rejects(readDesign(new Blob([fixture.encode()]), body), /TEXCOORD_7/)
})

test('material texture dimensions are independent from the raw atlas validator', async () => {
  const raw = new Blob([await image(513, 129)])
  assert.equal((await materialLayer(raw)).height, 129)
  await assert.rejects(inspect(raw, false), /3:4/)
  assert.deepEqual(
    textureTransform({ extensions: { KHR_texture_transform: { offset: [-2, 1], scale: [3, 4] } } }),
    [3, -0, -2, 0, 4, 1],
  )
  const rot = textureTransform({
    extensions: { KHR_texture_transform: { rotation: Math.PI / 2, scale: [2, 3] } },
  })
  assert.ok(Math.abs(rot[0]) < 1e-10 && rot[1] === -3 && rot[3] === 2 && Math.abs(rot[4]) < 1e-10)
  assert.throws(() => samplerMode({ wrapS: 42 }), /平铺/)
})

test('page bounds cover negative, mirrored, repeated and clamped UVs across the full interval', () => {
  for (const size of [1, 128, 129, 511, 4096, 16007]) {
    for (const mode of [0, 1, 2]) {
      for (const [a, b] of [
        [-2.6, 0.03],
        [-0.23, 0.2],
        [0.93, 1.1],
        [0, 1],
        [1, 1],
        [-1, -1],
        [1.4, 1.81],
        [-1.5, -0.6],
        [2.98, 3.11],
      ]) {
        const span = pageSpans(size, mode, a, b)
        for (let i = 0; i <= 300; i++) {
          const f = wrap(a + ((b - a) * i) / 300, mode)
          const page = Math.floor(Math.min(Math.floor(f * size), size - 1) / side)
          assert.ok(span.some((low, j) => !(j % 2) && page >= low && page <= span[j + 1]))
        }
      }
    }
  }
})

test('packed pages preserve every RGBA byte, including transparent RGB, partial edges and incompressible noise', async () => {
  const width = side * 3 + 1,
    height = side * 2 + 37
  const data = new Uint8Array(width * height * 4)
  let z = 101
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4
      if (x < side) data.set([200, 19, 240, 0], i)
      else if (x < 2 * side) data.set([y, x, x + y, 255], i)
      else
        for (let k = 0; k < 4; k++)
          data[i + k] = (z = (Math.imul(z, 1664525) + 1013904223) >>> 0) >>> 24
    }
  const layer = await materialLayer(new Blob([await image(width, height, data)]))
  const src: Source = { width, height, layers: [layer] }
  layer.cache = await buildPages(src)
  assert.equal(await buildPages(src), layer.cache)
  assert.equal(layer.cache.offsets[1], 4)
  assert.equal(layer.cache.offsets[3] - layer.cache.offsets[2], pageSize)
  const cols = Math.ceil(width / side)
  for (const keep of [true, false]) {
    const read = pageReader(structuredClone(layer.cache), false, keep)
    const copy = new Uint8Array(data.length)
    const ids = Array.from({ length: layer.cache.offsets.length - 1 }, (_, i) => i).reverse()
    await read(ids, (id, p) => {
      const x = (id % cols) * side,
        top = Math.floor(id / cols) * side
      for (let y = 0; y < side && top + y < height; y++) {
        const row = y * side * 4
        copy.set(p.subarray(row, row + 4 * Math.min(side, width - x)), 4 * ((y + top) * width + x))
      }
    })
    assert.deepEqual(copy, data)
  }
  const uv = Float64Array.from({ length: 2 * width * height }, (_, i) =>
    i % 2 ? (Math.floor(i / 2 / width) + 0.5) / height : (((i >> 1) % width) + 0.5) / width,
  )
  assert.deepEqual(await samplePages(src, layer.cache, uv, () => {}), data)
})

test('material nodes are matched together, identical compressed images are decoded once and reused', async () => {
  const { doc, encode } = await design()
  const split = doc.meshes[0].primitives
  doc.meshes = split.map((p) => ({ primitives: [p] }))
  doc.nodes.push({ mesh: 1 })
  doc.scenes[0].nodes.push(1)
  doc.textures[1].source = 0
  const bytes = encode()
  const report = await validateBytes(new Uint8Array(bytes))
  assert.equal(report.issues.numErrors, 0)
  const { paint, coverage } = await readDesign(new Blob([bytes]), body)
  assert.equal(coverage, undefined)
  assert.equal(paint.images.length, 1)
  assert.deepEqual(
    paint.surface!.groups.map((g) => g.texture),
    [0, 0],
  )
  assert.notEqual(paint.surface!.groups[0].wrap, paint.surface!.groups[1].wrap)
  Object.assign(doc.nodes[1], { translation: [0, 1, 0] })
  await assert.rejects(readDesign(new Blob([encode()]), body), /变换/)
  doc.nodes[1] = { mesh: 0 }
  await assert.rejects(readDesign(new Blob([encode()]), body))
  doc.scenes[0].nodes.pop()
  const partial = await readDesign(new Blob([encode()]), body)
  assert.ok(partial.coverage?.some((v) => !v))
})

test('inspect JPEG and VP8, VP8L and VP8X dimensions without opening a bitmap', async () => {
  // Minimal header fragments. All decoding runs later, in the page builder.
  const jpeg = new Uint8Array([255, 216, 255, 192, 0, 17, 8, 1, 2, 3, 4, 3, 0, 0])
  const j = await materialLayer(new Blob([jpeg]))
  assert.deepEqual([j.width, j.height], [772, 258])
  for (const kind of ['VP8X', 'VP8L', 'VP8 ']) {
    const b = new Uint8Array(30),
      v = new DataView(b.buffer)
    b.set(new TextEncoder().encode('RIFF    WEBP' + kind))
    if (kind === 'VP8X') {
      v.setUint32(24, 512, true)
      b[27] = 128
    } else if (kind === 'VP8L') v.setUint32(21, 512 + (128 << 14), true)
    else {
      v.setUint16(26, 513, true)
      v.setUint16(28, 129, true)
    }
    const layer = await materialLayer(new Blob([b]))
    assert.deepEqual([layer.width, layer.height], [513, 129])
  }
})

test('large GLB reads geometry by range while embedded images remain opaque slices', async () => {
  const { doc, encode } = await design()
  // Padding in an unused binary region must not get copied into JS.
  doc.buffers[0].byteLength += 49 * 1024 ** 2
  const blob = new Blob([encode()])
  let total = 0
  const read = blob.slice.bind(blob)
  blob.slice = (lo = 0, hi = blob.size, mime) => {
    const part = read(lo, hi, mime)
    if (mime) {
      assert.ok(mime.startsWith('image/'))
      return part
    }
    total += part.size
    return part
  }
  blob.arrayBuffer = () => {
    throw Error('whole-file read')
  }
  const designFile = await readDesign(blob, body)
  assert.equal(designFile.paint.images.length, 2)
  assert.ok(total < 2 * 1024 ** 2)
})

test('sparse pages preserve long runs, full dictionaries and the changeover to dense compression', async () => {
  // Construct a known count of non-zero 2D differences. Include repeated
  // values once the first 255 dictionary slots are full, and an isolated
  // final pixel separated by more than a byte of unchanged offsets.
  for (const changes of [300, 1024, 1025]) {
    const words = new Uint32Array(side * side)
    for (let i = 0; i < changes - 1; i++) words[i] = (i % 283) + 1
    words[words.length - 1] = 0xfffefffd
    for (let y = 0; y < words.length; y += side) {
      let left = 0
      for (let j = y; j < y + side; j++) {
        left += words[j]
        words[j] = left + (y ? words[j - side] : 0)
      }
    }
    const bytes = new Uint8Array(words.buffer)
    const builder = pageBuilder({ width: side, height: side })
    builder.add(0, side, bytes)
    const cache = builder.finish()
    assert.equal(
      new Uint8Array(await cache.file.slice(0, 1).arrayBuffer())[0],
      Number(changes <= 1024),
    )
    const read = pageReader(cache)
    await read([0], (_, pixels) => assert.deepEqual(pixels, bytes))
  }
})

test('bound the decoded dimensions before allocating pixels for an embedded material', async () => {
  const header = await image(1, 1)
  const v = new DataView(header.buffer)
  function dimensions(w: number, h: number) {
    v.setUint32(16, w)
    v.setUint32(20, h)
    return materialLayer(new Blob([header]))
  }
  const large = await dimensions(24000, 18000)
  assert.equal(large.width, 24000)
  await assert.rejects(dimensions(32769, 1), /32768/)
  await assert.rejects(dimensions(24001, 18000), /4.32/)
  header[28] = 1
  await assert.rejects(dimensions(8193, 8192), /8192/)
})
