import { test } from 'node:test'
import assert from 'node:assert/strict'
import { Vector3 } from 'three'
import { nearestFeasible, conflicting } from '../src/simulation/sewn/projection.ts'
import { feasibleSeparator, separateLips } from '../src/simulation/sewn/lips.ts'
import { Surface } from '../src/simulation/sewn/surface.ts'
import type { Block } from '../src/simulation/sewn/template.ts'
import type { Contacts } from '../src/simulation/sewn/contact.ts'

const plane = (a: number, b: number, c: number, d: number) => ({ n: new Vector3(a, b, c), d })
test('single, edge and corner contact give the minimum displacement, independent of order', () => {
  const set = [
    plane(1, 0, 0, -2),
    plane(0, 1, 0, -2),
    plane(0, 0, 1, 0),
    plane(-1, -1, 0, -1),
    plane(1, 0, 0, 0),
  ]
  for (let j = 0; j < set.length; j++) {
    set.push(set.shift()!)
    for (const [x, q] of [
      [
        [0.2, 0, 1],
        [0.2, 0, 1],
      ],
      [
        [0.4, 0, -2],
        [0.4, 0, 0],
      ],
      [
        [1, 1, -2],
        [0.5, 0.5, 0],
      ],
      [
        [1, 3, -0.5],
        [0, 1, 0],
      ],
      [
        [-3, -5, -1],
        [0, -2, 0],
      ],
    ]) {
      const y = nearestFeasible(new Vector3().fromArray(x), set)!
      assert.ok(y.distanceTo(new Vector3().fromArray(q)) < 1e-8)
    }
  }
})

test('non-orthogonal contact recovers a known normal-cone optimum', () => {
  let seed = 8241
  const value = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 31 - 1
  const random = () => new Vector3(value(), value(), value())
  for (let k = 0; k < 400; k++) {
    const q = random().multiplyScalar(10)
    const x = q.clone()
    const rows = Array.from({ length: 12 }, (_, i) => {
      const n = random().normalize()
      const active = i < 1 + (k % 4)
      if (active) x.addScaledVector(n, -Math.abs(value() * 3))
      return { n, d: n.dot(q) - (active ? 0 : Math.abs(value() * 2)) }
    })
    if (k % 2) rows.reverse()
    const y = nearestFeasible(x, rows)
    assert.ok(y && y.distanceTo(q) < 1e-6)
  }
})

test('infeasible opposing planes and a closed tetrahedron are detected', () => {
  const a = plane(1, 0, 0, 0),
    b = plane(0, 1, 0, 0),
    c = plane(0, 0, 1, 0)
  assert.equal(nearestFeasible(new Vector3(), [a, plane(-1, 0, 0, 1)]), undefined)
  assert.equal(nearestFeasible(new Vector3(), [a, b, c, plane(-1, -1, -1, 1)]), undefined)
  assert.deepEqual(
    conflicting(
      [[plane(-1, 0, 0, 1)], [], [plane(1, 0, 0, 1)]],
      [a.n, b.n],
      new Uint16Array([0, 1, 0]),
    ),
    [0],
  )
})

test('an off-centre separator keeps the same two-sided clearance', () => {
  const n = new Vector3(1, 0, 0)
  const base = new Vector3()
  const sideA = { base, sign: 1, current: new Vector3(0.1, 0, 0), planes: [plane(-1, 0, 0, -0.1)] }
  const sideB = { base, sign: -1, current: base, planes: [plane(1, 0, 0, -0.01)] }
  assert.equal(feasibleSeparator([sideA, sideB], n, 0.05), 0.05)
  const moved = feasibleSeparator([sideA, sideB], n, 0.3)
  assert.ok(moved !== undefined && moved <= 0.080001 && moved >= 0.019999)
  assert.equal(
    feasibleSeparator(
      [sideA, { base, current: base, sign: -1, planes: [plane(1, 0, 0, 0.1)] }],
      n,
      0.3,
    ),
    undefined,
  )
})

test('separators use corner indices for the weld and vertex indices for the open geometry', () => {
  const x = [
    new Vector3(420, 0, 0),
    new Vector3(420, 16, 0),
    new Vector3(524, 8, 0),
    new Vector3(242, 8, 0),
  ]
  const sewn = new Uint16Array([0, 1, 2, 1, 0, 3])
  const base = new Surface(x, sewn)
  const normals = x.map(() => new Vector3(0, 0, 1))
  for (const order of [
    [0, 1, 2, 3, 4, 5],
    [2, 5, 0, 1, 4, 3],
    [1, 2, 3, 4, 5, 0],
  ]) {
    const triangles = new Uint16Array(order)
    const weld = new Uint16Array(6)
    triangles.forEach((v, i) => (weld[v] = sewn[i]))
    const block = { triangles, sewn, weld, sewnNodes: x.length } as Block
    const lips = new Surface(
      Array.from(weld, (i) => x[i].clone()),
      triangles,
    )
    const contacts: Contacts = Array.from(weld, () => [])
    assert.equal(separateLips(block, base, lips, [[0, 1]], contacts, normals), 4)
    for (const k of [0, 1, 3, 4]) {
      const [p] = contacts[triangles[k]]
      assert.ok(p.lip && Math.abs(p.d - 0.02) < 1e-6)
      assert.equal(p.n.x, k < 2 ? 1 : -1)
    }
  }
})

test('a sewn dart has a single moving apex even while its lips are disjoint', () => {
  const corners = [
    new Vector3(105, 0, 0),
    new Vector3(105, 5, 0),
    new Vector3(107, 2, 0),
    new Vector3(103, 2, 0),
  ]
  const sewn = new Uint16Array([0, 1, 2, 1, 0, 3])
  const triangles = new Uint16Array([0, 1, 2, 1, 3, 4])
  const weld = new Uint16Array([0, 1, 2, 0, 3])
  const block = { triangles, sewn, weld, sewnNodes: corners.length } as Block
  const rest = new Surface(corners, sewn)
  const normals = corners.map(() => new Vector3(0, 0, 1))
  // The distant end is one material point. Its two neighbours have
  // crossed and must be separated while keeping the tip continuous.
  for (const reverse of [false, true]) {
    const points = Array.from(weld, (i) => corners[i].clone())
    points[0].x -= 0.12
    points[3].x += 0.12
    const open = new Surface(points, triangles)
    const hits = open.intersections()
    assert.equal(hits.length, 1)
    if (reverse) hits[0] = [hits[0][1], hits[0][0]]
    const contacts: Contacts = points.map(() => [])
    assert.ok(separateLips(block, rest, open, hits, contacts, normals) > 0)
    assert.deepEqual(conflicting(contacts, normals, weld), [])
    assert.equal(contacts[1].length, 2)
    assert.ok(contacts[1][0].n.dot(contacts[1][1].n) < -0.999)
    for (const i of [0, 3]) {
      const u = nearestFeasible(points[i].clone().sub(corners[weld[i]]), contacts[i])!
      points[i].copy(corners[weld[i]]).add(u)
    }
    assert.ok(points[0].x - points[3].x > 0.03999)
    for (const n of contacts[1]) {
      points[1].copy(corners[1]).addScaledVector(n.n, n.d)
      assert.equal(new Surface(points, triangles).intersections().length, 0)
    }
  }
})

test('a separator may move to stay feasible within the local tangent range', () => {
  const origin = new Vector3()
  const n = new Vector3(1, 0, 0)
  const a = { sign: 1, base: origin, current: new Vector3(21, 0, 0), planes: [] }
  const b = { sign: -1, base: origin, current: new Vector3(19, 0, 0), planes: [] }
  const offset = feasibleSeparator([a, b], n, 20)
  assert.ok(offset !== undefined && offset < 14.98 && offset > 14.97)
})
