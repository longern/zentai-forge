import { test } from 'node:test'
import assert from 'node:assert/strict'
import { projectTape } from '../src/engine/tape.ts'

test('turning around a girth swaps solid and dashed arcs without losing any segment', () => {
  const loop = [
    [10, 30, 0],
    [40, 26, 1],
    [70, 30, 0],
    [40, 34, -1],
  ]
  const a = projectTape('waist', loop, 100, 100)
  const b = projectTape(
    'waist',
    loop.map(([x, y, z]) => [x, y, -z]),
    100,
    100,
  )
  assert.match(a.front, /40.00,34.00/)
  assert.equal(a.front, b.back)
  assert.equal(a.back, b.front)
  assert.equal(a.ends.length, 0)
  assert.equal(a.left, loop[0])
  assert.equal(a.right, loop[2])
})

test('near-vertical rings split along the length of the projected section', () => {
  const loop = [
    [20, 0, 0],
    [24, 30, -1],
    [20, 60, 0],
    [16, 30, 1],
  ]
  const { front, back } = projectTape('wrist', loop, 100, 100)
  assert.equal(front, 'M20.00,0.00L24.00,30.00L20.00,60.00')
  assert.equal(back, 'M20.00,60.00L16.00,30.00L20.00,0.00')
})

test('offset height and shoulder rulers keep both witnesses inside the view', () => {
  const height = projectTape(
    'height',
    [
      [100, 290, 0],
      [100, 10, 0],
    ],
    200,
    300,
  )
  assert.deepEqual(height.ends, [
    [188, 290],
    [188, 10],
  ])
  assert.equal(height.extensions, 'M100.00,290.00L188.00,290.00M100.00,10.00L188.00,10.00')
  const points = [
    [175, 22, 0],
    [25, 22, 0],
  ]
  const shoulder = projectTape('shoulder', points, 200, 300, true)
  const wholeBody = projectTape('shoulder', points, 200, 300)
  assert.deepEqual(wholeBody.right, [175, 22])
  assert.deepEqual(wholeBody.left, [25, 22])
  assert.deepEqual(shoulder.right, [175, 8])
  assert.deepEqual(shoulder.left, [25, 8])
  const arm = projectTape(
    'arm',
    [
      [15, 22, 0],
      [65, 70, 0],
    ],
    200,
    300,
  )
  assert.equal(arm.extensions, '')
  assert.deepEqual(arm.ends, [
    [15, 22],
    [65, 70],
  ])
})
