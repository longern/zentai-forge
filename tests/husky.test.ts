import assert from 'node:assert/strict'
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
