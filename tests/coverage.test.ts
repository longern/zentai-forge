import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createTemplate } from '../src/engine/mesh.ts'
import regions from '../src/engine/regions.json' with { type: 'json' }
import { mask } from '../src/print/coverage.ts'
import { rimPixels } from '../src/print/proof.ts'

const sheet = { width: 1200, height: 1600 }
test('coverage is geometric, including subpixel slivers, holes, and truly empty gaps', () => {
  const path = 'M 1 1 L 4 1 L 4 4 L 1 4 Z M 2 2 L 2 3 L 3 3 L 3 2 Z'
  const triangle = 'M 5 1 L 6 1 L 5 2 Z'
  const sliver = 'M 5 3 L 5.0001 3 L 5 4 Z'
  const tile = { x: 1, y: 1, width: 5, height: 3 }
  const ids = new Uint8Array(16)
  const a = mask([path, triangle, sliver], tile, sheet, ids, [4, 2, 9])
  assert.deepEqual([...a], [255, 255, 255, 0, 128, 255, 0, 255, 0, 0, 255, 255, 255, 0, 1, 0])
  assert.deepEqual([...ids], [4, 4, 4, 0, 2, 4, 0, 4, 0, 0, 4, 4, 4, 0, 9, 0])
})
test('a curved crop has identical 8-bit area and ownership in the full sheet and split strips', () => {
  const path = 'M 2 1 C 2 5 6 5 6 1 Z'
  const a = mask([path], { x: 0, y: 0, width: 8, height: 6 }, sheet)
  // The cubic has area 9.6 square pixels.
  assert.ok(Math.abs(a.reduce((s, x) => s + x / 255, 0) - 9.6) < 0.02)
  for (let y = 1; y <= 4; y++) {
    const b = mask([path], { x: 3, y, width: 4, height: 1 }, sheet)
    assert.deepEqual(b, a.slice(8 * y + 3, 8 * y + 7))
  }
})
test('every crossed cell of the garment UV is covered at every selectable print width', async () => {
  const make = await createTemplate(
    new Uint8Array(readFileSync(new URL('../public/garment.bin', import.meta.url))).buffer,
  )
  const model = await make({})
  for (const scale of [1, 2.5, 4, 10, 15]) {
    const width = 1200 * scale,
      height = 1600 * scale,
      size = { width, height }
    const rim = Uint32Array.from(rimPixels(model, size)).sort()
    let cursor = 0
    for (let y = 0; y < height; y += 128) {
      const h = Math.min(128, height - y)
      const a = mask(Object.values(regions), { x: 0, y, width, height: h }, size)
      while (cursor < rim.length && rim[cursor] < width * (y + h)) {
        const i = rim[cursor++]
        if (!a[i - width * y])
          assert.fail(
            'Uncovered ' + width + ' px contour at ' + (i % width) + ', ' + Math.floor(i / width),
          )
      }
    }
    assert.equal(cursor, rim.length)
  }
})
