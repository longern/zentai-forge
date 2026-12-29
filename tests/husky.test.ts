import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { test } from 'node:test'
import { isHusky } from '../src/engine/husky.ts'
import replacements from '../src/engine/husky-outlines.json' with { type: 'json' }
import regions from '../src/engine/regions.json' with { type: 'json' }

const { validateBytes } = createRequire(import.meta.url)('gltf-validator')
const asset = (name: string) =>
  readFileSync(new URL('../public/examples/husky/' + name, import.meta.url))
const glb = new Uint8Array(asset('Husky.glb'))

test('only the unmodified example can reopen its bundled flat artwork', async () => {
  assert.ok(await isHusky(glb.buffer))
  const changed = glb.slice()
  changed[changed.length - 1] ^= 1
  assert.equal(await isHusky(changed.buffer), false)
  assert.equal(await isHusky(new ArrayBuffer(0)), false)
})

test('the example contains an open-neck suit, zipper and separate tail', async () => {
  const report = await validateBytes(glb)
  assert.equal(report.issues.numErrors, 0)
  assert.equal(report.issues.numWarnings, 0)
  const size = new DataView(glb.buffer).getUint32(12, true)
  const doc = JSON.parse(new TextDecoder().decode(glb.subarray(20, 20 + size)))
  assert.equal(doc.scenes[doc.scene].nodes.length, 3)
  assert.match(doc.nodes[1].name, /zipper/i)
  assert.match(doc.nodes[2].name, /tail/i)
  const body = doc.meshes[doc.nodes[0].mesh].primitives[0]
  assert.ok(Math.abs(doc.accessors[body.attributes.POSITION].max[1] - 1.516) < 1e-5)
  assert.equal(doc.images.length, 2)
})

test('the example shortens the three neckline panels without changing the other eight', () => {
  assert.deepEqual(Object.keys(replacements).sort(), ['E-L', 'E-R', 'M'])
  assert.equal(Object.keys({ ...regions, ...replacements }).length, 11)
  for (const [key, path] of Object.entries(replacements)) {
    const [, , top] = path.split(' ')
    assert.ok(Number(top) > (key === 'M' ? 350 : 1030))
  }
  const sheet = asset('pattern.png')
  assert.equal(sheet.readUInt32BE(16), 3000)
  assert.equal(sheet.readUInt32BE(20), 4000)
})

test('the optional preview head meets the original open collar at every boundary vertex', () => {
  const head = new Uint8Array(asset('mannequin.bin'))
  const count = new DataView(head.buffer).getUint32(0, true)
  const vertices = new Float32Array(head.buffer, 4, count * 3)
  const indices = new Uint16Array(head.buffer, 4 + count * 12)
  assert.ok(indices.length && indices.length % 3 === 0 && indices.every((i) => i < count))
  const start = new DataView(glb.buffer).getUint32(12, true) + 28
  const doc = JSON.parse(new TextDecoder().decode(glb.subarray(20, start - 8)))
  const a = doc.accessors[doc.meshes[doc.nodes[0].mesh].primitives[0].attributes.POSITION]
  const p = new Float32Array(glb.buffer, start + doc.bufferViews[a.bufferView].byteOffset, a.count * 3)
  const collar = (points: Float32Array) => {
    const ring = new Set<string>()
    for (let j = 0; j < points.length; j += 3)
      if (Math.abs(points[j + 1] - 1.516) < 1e-6)
        ring.add(points[j].toFixed(6) + ',' + points[j + 2].toFixed(6))
    return ring
  }
  const seam = collar(p)
  assert.ok(seam.size > 20)
  assert.deepEqual(collar(vertices), seam)
})

test('S18 colour transfer preserves the original geometry and UVs of all three parts', () => {
  const start = new DataView(glb.buffer).getUint32(12, true) + 28
  const doc = JSON.parse(new TextDecoder().decode(glb.subarray(20, start - 8)))
  const geometry = createHash('sha256')
  for (const mesh of doc.meshes) {
    const p = mesh.primitives[0]
    for (const id of [p.indices, p.attributes.POSITION, p.attributes.NORMAL, p.attributes.TEXCOORD_0]) {
      if (id === undefined) continue
      const view = doc.bufferViews[doc.accessors[id].bufferView]
      const offset = start + (view.byteOffset ?? 0)
      geometry.update(glb.subarray(offset, offset + view.byteLength))
    }
  }
  assert.equal(
    geometry.digest('hex'),
    'f5df6115904b3b1aa4559029121d3ad156b08e6de81cd0f9a3f5cf5449cedcfd',
  )
})

test('each example edition has its own correctly sized print sheet and sewing diagrams', () => {
  for (const [name, w, h] of [
    ['pattern.png', 3000, 4000],
    ['seams.png', 1800, 2400],
    ['tail.png', 1800, 2400],
  ] as const) {
    const current = asset(name),
      original = asset('original/' + name)
    assert.ok(!current.equals(original))
    for (const png of [current, original]) {
      assert.equal(png.readUInt32BE(16), w)
      assert.equal(png.readUInt32BE(20), h)
    }
  }
})
