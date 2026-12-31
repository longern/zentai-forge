import { test } from 'node:test'
import assert from 'node:assert/strict'
import { Vector3 } from 'three'
import { Surface } from '../src/simulation/sewn/surface.ts'
import { contactInspector, examine } from '../src/simulation/sewn/contact.ts'

test('contact history reuses fixed faces and keeps the original hit order on both sides of a moving one', () => {
  const mandrel = () =>
    new Surface(
      [new Vector3(-10, -10, 0), new Vector3(10, -10, 0), new Vector3(0, 10, 0)],
      new Uint16Array([0, 1, 2]),
    )
  const plain = mandrel(),
    body = mandrel()
  const query = body.nearest.bind(body)
  let count = 0
  body.nearest = (v) => {
    count++
    return query(v)
  }
  const inspect = contactInspector(body)
  const cloth = (d: number) =>
    new Surface(
      [-2, 0, 2].flatMap((x) => [
        new Vector3(x - 0.6, -0.4, x ? -0.8 : d),
        new Vector3(x + 0.6, -0.4, 1),
        new Vector3(x, 0.6, 1),
      ]),
      new Uint32Array([0, 1, 2, 3, 4, 5, 6, 7, 8]),
    )
  function compare(mesh: Surface, expected: number) {
    count = 0
    const fast = inspect(mesh)
    assert.deepEqual(fast, examine(mesh, plain))
    assert.equal(count, expected)
    return fast.collisions.map(([i]) => i)
  }
  assert.deepEqual(compare(cloth(0.2), 12), [0, 2])
  assert.deepEqual(compare(cloth(0.2), 0), [0, 2])
  assert.deepEqual(compare(cloth(-0.2), 2), [0, 1, 2])
  assert.deepEqual(compare(cloth(-0.2), 0), [0, 1, 2])
  assert.deepEqual(compare(cloth(-0.2 + 1e-12), 2), [0, 1, 2])
  assert.deepEqual(compare(cloth(0.2), 2), [0, 2])
  const rewired = cloth(0.2)
  const reverse = rewired.indices
  reverse.set([2, 1, 0], 0)
  compare(new Surface(rewired.points, reverse), 1)
  reverse.set([0, 1, 2], 0)
  compare(new Surface(rewired.points, reverse), 1)
})

test('equal centroids do not hide changed corners, a new contact or flipped orientation', () => {
  const body = new Surface(
    [new Vector3(-1, -1, 0), new Vector3(1, -1, 0), new Vector3(0, 1, 0)],
    new Uint16Array([0, 1, 2]),
  )
  const inspect = contactInspector(body)
  const tri = (dz: number) =>
    new Surface(
      [new Vector3(-0.3, 0, 1 - dz), new Vector3(0.3, 0, 1 + dz), new Vector3(0, 0.25, 1)],
      new Uint16Array([0, 1, 2]),
    )
  assert.equal(inspect(tri(0)).collisions.length, 0)
  const hit = inspect(tri(2))
  assert.deepEqual(hit, examine(tri(2), body))
  assert.equal(hit.collisions.length, 1)
  hit.collisions.length = 0
  assert.equal(inspect(tri(2)).collisions.length, 1)
  const reversed = new Surface(tri(2).points, new Uint16Array([1, 0, 2]))
  const first = inspect(reversed)
  assert.equal(first.inverted, 1)
  first.close[0].normal.set(0, 0, 0)
  assert.deepEqual(inspect(reversed), examine(reversed, body))
  assert.deepEqual(inspect(tri(0)), examine(tri(0), body))
})
