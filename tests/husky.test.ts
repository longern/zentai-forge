import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { test } from 'node:test'
import { createTemplate } from '../src/engine/mesh.ts'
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
  assert.ok(Math.abs(doc.accessors[body.attributes.POSITION].max[1] - 1.516) < 0.0005)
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

// Collapse the duplicated positions on the printed UV edges. The only
// remaining boundary should be the shared ring of the open neckline.
function topology(p: Float32Array, index: Uint16Array) {
  const nodes = Array.from({ length: p.length / 3 }, (_, i) => p.subarray(3 * i, 3 * i + 3).join(','))
  const edges = new Map<string, number>()
  for (let j = 0; j < index.length; j++) {
    const a = nodes[index[j]],
      b = nodes[index[j % 3 === 2 ? j - 2 : j + 1]]
    const edge = a < b ? a + '|' + b : b + '|' + a
    edges.set(edge, (edges.get(edge) ?? 0) + 1)
  }
  const boundary = new Set<string>()
  for (const [edge, count] of edges) {
    assert.ok(count === 1 || count === 2)
    if (count === 1) boundary.add(edge)
  }
  return { nodes, boundary }
}

test('the suit and optional head reconstruct the current 175 cm template and share the collar', async () => {
  const head = new Uint8Array(asset('mannequin.bin'))
  const count = new DataView(head.buffer).getUint32(0, true)
  const vertices = new Float32Array(head.buffer, 4, count * 3)
  const indices = new Uint16Array(head.buffer, 4 + count * 12)
  assert.ok(indices.length && indices.length % 3 === 0 && indices.every((i) => i < count))
  const start = new DataView(glb.buffer).getUint32(12, true) + 28
  const doc = JSON.parse(new TextDecoder().decode(glb.subarray(20, start - 8)))
  const m = doc.meshes[doc.nodes[0].mesh].primitives[0]
  const a = doc.accessors[m.attributes.POSITION],
    b = doc.accessors[m.indices]
  const p = new Float32Array(glb.buffer, start + doc.bufferViews[a.bufferView].byteOffset, a.count * 3)
  const faces = new Uint16Array(glb.buffer, start + doc.bufferViews[b.bufferView].byteOffset, b.count)
  const suit = topology(p, faces),
    upper = topology(vertices, indices)
  assert.equal(suit.boundary.size, 83)
  assert.deepEqual(suit.boundary, upper.boundary)
  const fit = await createTemplate(new Uint8Array(asset('../../garment.bin')).buffer)
  const mesh = await fit({})
  const points = new Set([...suit.nodes, ...upper.nodes])
  assert.equal(points.size, new Set(mesh.weld).size + suit.boundary.size)
  for (let i = 0; i < mesh.positions.length; i += 3)
    assert.ok(points.has(mesh.positions.subarray(i, i + 3).join(',')))
  assert.ok(!Buffer.from(head).equals(asset('original/mannequin.bin')))
})

test('standing pose preserves S18 triangle order, print coordinates and embedded textures', () => {
  const start = new DataView(glb.buffer).getUint32(12, true) + 28
  const doc = JSON.parse(new TextDecoder().decode(glb.subarray(20, start - 8)))
  const geometry = createHash('sha256')
  for (const mesh of doc.meshes) {
    const p = mesh.primitives[0]
    for (const id of [p.indices, p.attributes.TEXCOORD_0]) {
      if (id === undefined) continue
      const view = doc.bufferViews[doc.accessors[id].bufferView]
      const offset = start + (view.byteOffset ?? 0)
      geometry.update(glb.subarray(offset, offset + view.byteLength))
    }
  }
  for (const image of doc.images) {
    const view = doc.bufferViews[image.bufferView]
    const offset = start + (view.byteOffset ?? 0)
    geometry.update(glb.subarray(offset, offset + view.byteLength))
  }
  assert.equal(
    geometry.digest('hex'),
    '62f80aaab825d866b9dab259a45f6665bbcd6c71004750f3716886717fd4d42b',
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
