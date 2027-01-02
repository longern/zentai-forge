import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { createMannequin, exposedSkin } from '../src/engine/mannequin.ts'
import { createTemplate } from '../src/engine/mesh.ts'
import { readGarment } from '../src/engine/glb.ts'
import { fabricAt, textureOpenings, vertexOpenings } from '../src/engine/surface.ts'
import { Surface, xyz } from '../src/simulation/sewn/surface.ts'
import { fabricFaces, reviewBand } from '../src/print/transfer/preview.ts'
import { visibleStitches } from '../src/print/sewn.ts'

const bytes = (file: string) =>
  new Uint8Array(readFileSync(new URL('../public/' + file, import.meta.url))).buffer
const fit = await createTemplate(bytes('garment.bin'))
const skin = await createMannequin(bytes('mannequin.bin'))
const standard = await fit({})

test('the independent GNM skin shares the solved pose and changes with the wearer', async () => {
  const raw = await skin(standard.identity)
  assert.equal(raw.index.length / 3, 65032)
  assert.equal(raw.positions.length / 3, 32522)
  assert.notEqual(raw.index.length, standard.index.length)
  const custom = await fit({ height: 188, head: 59, chest: 107, waist: 91 })
  const other = await skin(custom.identity)
  for (const [mesh, body] of [
    [standard, raw],
    [custom, other],
  ] as const) {
    const y = body.positions.filter((_, i) => i % 3 === 1)
    assert.ok(Math.abs(Math.max(...y) - mesh.values.height / 100) < 0.004)
    assert.ok(Math.abs(Math.min(...y)) < 0.004)
    for (let i = 0; i < body.normals.length; i += 3)
      assert.ok(Math.abs(Math.hypot(...body.normals.subarray(i, i + 3)) - 1) < 1e-5)
  }
  assert.notDeepEqual(raw.positions, other.positions)
  assert.deepEqual((await skin(standard.identity)).positions, raw.positions)
  await assert.rejects(createMannequin(bytes('garment.bin')), /人体模型/)
  await assert.rejects(skin({ ...custom.identity, weights: new Int32Array(1) }), /参数/)
})

test('skin is unmodified away from the opening and overlaps behind the edge, never on top of fabric', async () => {
  const { binding } = readGarment(bytes('examples/husky/Surface.glb'), standard)
  assert.ok(binding)
  const hood = vertexOpenings(standard, binding)
  const wearer = await fit({ height: 171, head: 56, chest: 96, waist: 80, hip: 98 })
  const limbs = Uint8Array.from(hood, (_, i) => {
    const j = 3 * wearer.index[i * 3]
    return Math.abs(wearer.positions[j]) > 0.51 || wearer.positions[j + 1] < 0.14 ? 2 : 0
  })
  for (const [mesh, mask] of [
    [standard, hood],
    [wearer, limbs],
  ] as const) {
    const raw = await skin(mesh.identity)
    const original = raw.positions.slice()
    const body = exposedSkin(mesh, raw, mask)
    assert.deepEqual(raw.positions, original)
    assert.ok(body.positions.length > 0 && body.positions.length < raw.positions.length)
    const subset = new Surface(xyz(body.positions, 1000), body.index)
    const covered = mesh.index.filter((_, i) => mask[Math.floor(i / 3)] !== 2)
    assert.deepEqual(subset.intersections(new Surface(xyz(mesh.positions, 1000), covered)), [])
    if (mask === hood) {
      const upper = (a: Float32Array) => a.filter((_, i) => a[3 * Math.floor(i / 3) + 1] > 1.57)
      assert.ok(upper(original).length > 1000)
      assert.deepEqual(upper(body.positions), upper(original))
    } else {
      // Fully covered areas are not shipped as part of the skin node.
      assert.ok(subset.points.every((p) => p.y < 220 || Math.abs(p.x) > 440))
    }
  }
})

test('subdivided material edges and atlas gutters do not turn into false openings', () => {
  const index = new Uint16Array([0, 1, 2, 1, 2, 3])
  const vertices = new Float32Array(3 * 18)
  for (let i = 0; i < 6; i++) vertices[i * 6 + 5] = 1
  assert.deepEqual(
    vertexOpenings({ index }, { vertices, parentOf: new Uint32Array([1, 0, 1]) }),
    new Uint8Array([0, 1]),
  )
  const uv = new Float32Array([0, 0, 1, 0, 0, 1, 1, 1])
  const rgba = new Uint8ClampedArray(4 * 8 * 8).fill(255)
  const mask = new Uint8Array(8 * 8).fill(255)
  rgba[3] = 0
  mask[0] = 0
  assert.deepEqual(textureOpenings({ index, uv }, 8, 8, rgba, mask), new Uint8Array([0, 0]))
  rgba[4 * 9 + 3] = 0
  assert.deepEqual(textureOpenings({ index, uv }, 8, 8, rgba, mask), new Uint8Array([1, 0]))
})

test('open GLB ink keeps its original alpha, standalone unprinted fabric stays white', () => {
  const band = new Uint8Array([17, 38, 209, 0, 41, 12, 100, 255])
  const copy = band.slice()
  const paper = new Uint8Array([255, 255])
  reviewBand(band, paper, true)
  assert.deepEqual(band, copy)
  reviewBand(band, paper)
  assert.deepEqual([...band], [255, 255, 255, 255, 41, 12, 100, 255])
  const print = { width: 8, height: 8, rgba: new Uint8Array(256) }
  const index = new Uint16Array([0, 1, 2])
  const uv = new Float32Array([0, 0, 1, 0, 0, 1])
  assert.equal(fabricFaces(print, uv, index)[0], 0)
  // No corner is opaque but a printed detail is inside the triangle.
  print.rgba[4 * 18 + 3] = 255
  assert.equal(fabricFaces(print, uv, index)[0], 1)
})

test('picking and seam overlays follow the preview mask even at a subpixel boundary', () => {
  const rgba = new Uint8Array(16).fill(255)
  rgba[3] = rgba[7] = rgba[15] = 0
  const print = { width: 2, height: 2, rgba }
  assert.equal(fabricAt(print, 0, 1), true)
  assert.equal(fabricAt(print, 1, 1), false)
  assert.equal(fabricAt(print, 0.25, 0.49), false)
  assert.equal(fabricAt(print, 0.25, 0.51), true)
  assert.equal(fabricAt(print, 0.45, 0.55), false)
  assert.equal(fabricAt(print, 0.5, 0.75), true)
})

test('seam overlay ends at the first bare side, even in the middle of a segment', () => {
  const seams = [{ key: 'test', points: new Uint16Array([0, 1, 2, 3]) }]
  const uv = new Float32Array([0, 0.25, 0, 0.75, 1, 0.25, 1, 0.75])
  const rgba = new Uint8Array(32).fill(255)
  rgba.fill(0, 16, 24)
  const ink = { width: 4, height: 2, rgba }
  assert.equal(visibleStitches(seams, uv, ink), undefined)
  const masked = { ...ink, fabric: new Uint8Array([1]) }
  assert.deepEqual(visibleStitches(seams, uv, masked), [[{ offset: 0, start: 0.5, end: 1 }]])
  rgba.fill(0)
  assert.deepEqual(visibleStitches(seams, uv, masked), [[]])
})
