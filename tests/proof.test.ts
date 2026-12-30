import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createTemplate } from '../src/engine/mesh.ts'
import tips from '../src/engine/fingertips.json' with { type: 'json' }
import {
  compare,
  fingerTopology,
  originalColors,
  probes,
  rimPixels,
  overlay,
  verifyFile,
} from '../src/print/proof.ts'
import { encode } from '../src/print/png.ts'

const template = new Uint8Array(readFileSync(new URL('../public/garment.bin', import.meta.url)))
const make = await createTemplate(template.buffer)
const mesh = await make({})
const count = mesh.index.length / 3
const white = new Uint8Array(4 * 4 * count).fill(255)

test('GNM fingertips are on the right pieces and in anatomical order across sizes', async () => {
  for (const model of [mesh, await make({ height: 184, chest: 106, hand: 19 })]) {
    const checks = fingerTopology(model)
    assert.equal(checks.length, 10)
    assert.ok(checks.every((v) => v.ok))
    assert.deepEqual(probes(model), probes(mesh))
  }
  const uv = mesh.uv.slice()
  for (const [i, vertex] of mesh.weld.entries()) {
    if (vertex === tips[2].vertex) uv[2 * i] = 0.99
  }
  const report = compare({ ...mesh, uv }, white, white)
  assert.equal(report.overall.rate, 1)
  assert.equal(report.hands[2].paired, false)
  assert.equal(report.ok, false)
})

test('one missing opaque sample vetoes an otherwise passing file, including on a face away from the centre', () => {
  const actual = white.slice()
  const f = tips[3].faces[0]
  actual[16 * f + 7] = 0
  const report = compare(mesh, white, actual)
  assert.equal(report.centerLoss, 0)
  assert.equal(report.overall.lost, 1)
  assert.equal(report.hands[3].lost, 1)
  assert.equal(report.ok, false)
  assert.ok(report.distortion.every((x) => x >= 0.9999 && Number.isFinite(x)))
  assert.ok(overlay(report, 'errors').vertices[18 * f + 2] > 0.9)
})

test('a local finger error cannot be hidden by the whole suit or transparent RGB', () => {
  const actual = white.slice()
  for (const f of tips[3].faces.slice(0, Math.ceil(tips[3].faces.length * 0.1))) actual[16 * f] = 246
  const report = compare(mesh, white, actual)
  assert.ok(report.overall.ok)
  assert.equal(report.ok, false)
  assert.equal(report.hands[3].ok, false)
  const transparent = white.slice()
  for (let i = 3; i < transparent.length; i += 4) transparent[i] = 0
  assert.ok(compare(mesh, transparent, new Uint8Array(transparent.length)).ok)
})

test('subdivided face colours come from local barycentrics even when drawing UVs are wrong', () => {
  const vertices = new Float32Array(36)
  for (let i = 0; i < 6; i++) {
    vertices.set([0.99, 0.53, i < 3 ? 1 : 0, 0, 0, 1], 6 * i)
  }
  const rgba = originalColors(
    {
      vertices,
      local: new Float32Array([0, 0, 1, 0, 0.5, 0.5, 0, 0, 0.5, 0.5, 0, 1]),
      parentOf: new Uint32Array([0, 0]),
    },
    4,
  )
  assert.equal(rgba[8], 255)
  assert.equal(rgba[12], 0)
  assert.throws(
    () =>
      originalColors(
        { vertices: vertices.subarray(0, 18), local: new Float32Array([0, 0, 1, 0, 0.5, 0.5]) },
        4,
      ),
    /未覆盖/,
  )
})

test('checks the bytes in the encoded PNG instead of the input or display canvas', async () => {
  const size = { width: 96, height: 128 }
  const source = { ...size, layers: [] }
  const binding = { vertices: new Float32Array(18 * count).fill(1) }
  async function check(value: number) {
    async function* bands() {
      yield new Uint8Array(size.width * size.height * 4).fill(value)
    }
    const chunks: BlobPart[] = []
    for await (const part of encode(size.width, size.height, 100, bands())) chunks.push(part)
    return verifyFile(new Blob(chunks), false, size, source, mesh, binding, () => {})
  }
  assert.ok((await check(255)).ok)
  const empty = await check(0)
  assert.equal(empty.overall.lost, count * 4)
  assert.equal(empty.ok, false)
})

test('measure flattening distortion independently of colour even for a solid suit', () => {
  const base = compare(mesh, white, white)
  const palm = base.pieces.filter((p) => p.name.startsWith('C-'))
  assert.equal(palm.length, 2)
  assert.ok(palm.every((p) => p.stretched < 0.22))
  assert.ok(base.overall.stretched < 0.09)
  const uv = mesh.uv.map((v, i) => (i % 2 ? v : v * 0.1))
  const compressed = compare({ ...mesh, uv }, white, white)
  assert.equal(compressed.overall.rate, 1)
  assert.ok(compressed.overall.stretched > 0.9)
  assert.equal(overlay(compressed, 'distortion').vertices.length, 18 * count)
})

test('trace all pixel cells crossed by the cut, excluding paired interior edges', () => {
  const model = {
    uv: new Float32Array([0.05, 0.05, 0.95, 0.05, 0.95, 0.95, 0.05, 0.95]),
    index: new Uint16Array([0, 1, 2, 0, 2, 3]),
  }
  const pixels = new Set(rimPixels(model, { width: 12, height: 12 }))
  assert.equal(pixels.size, 44)
  assert.ok(!pixels.has(13))
  const support = new Set(rimPixels({ ...mesh, uv: mesh.rasterUV }, { width: 18000, height: 24000 }))
  const samples = new Set(rimPixels(mesh, { width: 18000, height: 24000 }))
  assert.ok(samples.size > 200000)
  assert.ok([...samples].filter((i) => !support.has(i)).length > samples.size * 0.9)
})
