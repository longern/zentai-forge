import { test } from 'node:test'
import assert from 'node:assert/strict'
import { Vector3 } from 'three'
import { sweep } from '../src/simulation/sewn/sweep.ts'
import { limitWaypoint, minimumQuadratic, proveClosure } from '../src/simulation/sewn/path.ts'
import { basis, metric } from '../src/simulation/sewn/metric.ts'
import { principalRatio } from '../src/simulation/pattern.ts'
import { Surface } from '../src/simulation/sewn/surface.ts'
import type { Block } from '../src/simulation/sewn/template.ts'

const p = (...rows: number[][]) => rows.map((a) => new Vector3().fromArray(a))
const t = (...k: number[]) => Uint16Array.from(k)
const triangle = (z: number, dx = 0) => p([dx, 0, z], [dx + 1, 0, z], [dx, 1, z])
const mesh = (z: number) => new Surface(triangle(z), t(0, 1, 2))
const far = mesh(100)
test('an overstretched blend is limited on its material triangles, keeping the endpoints intact', () => {
  const triangles = t(0, 1, 2, 1, 3, 2)
  const sheet = Float64Array.of(0, 0, 1, 0, 0, -1, 1, -1)
  const g = basis(sheet, triangles)
  const trial = p([0, 0, 0], [1.71, 0.1, 0], [0, 1, 0.23], [1.57, 1.115, 0.34])
  const fixed = trial.map((v) => v.clone())
  const mid = limitWaypoint(g, triangles, trial)
  assert.deepEqual(trial, fixed)
  assert.notDeepEqual(mid, fixed)
  const gram = metric(g, triangles, mid)
  for (let i = 0; i < gram.length; i += 3)
    assert.ok(principalRatio(gram[i], gram[i + 1], gram[i + 2]) <= 1.5)
  const sum = (a: Vector3[]) => a.reduce((s, v) => s.add(v), new Vector3())
  assert.ok(sum(mid).distanceTo(sum(fixed)) < 1e-12)
  assert.equal(limitWaypoint(g, triangles, mid), mid)
})
test('ending clear on the opposite side cannot conceal a mid-segment collision', () => {
  const a = mesh(-0.312342),
    b = mesh(0.8321),
    body = mesh(0)
  assert.equal(a.intersections(body).length + b.intersections(body).length, 0)
  const q = sweep(a, b.points, body)
  assert.deepEqual(q.failed, new Set([0]))
  assert.equal(q.body.unresolved, 1)
  assert.equal(sweep(a, triangle(-0.001), body).failed.size, 0)
  const start = new Surface([...a.points, ...b.points], t(0, 1, 2, 3, 4, 5))
  const r = sweep(start, [...b.points, ...a.points], far)
  assert.deepEqual(r.failed, new Set([0, 1]))
  assert.equal(r.self.unresolved, 1)
})
test('a declared join permits a shared edge exactly at the end; proximity is not a join', () => {
  const open = new Surface(
    p([0, 0.1, 0], [1, 0.1, 0], [0, 1, 0], [1, -0.1, 0], [0, -0.1, 0], [0, -1, 0]),
    t(0, 1, 2, 3, 4, 5),
  )
  const end = p([0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0])
  const w = t(0, 1, 2, 1, 0, 3)
  const q = sweep(open, end, far, w)
  assert.equal(q.self.sweptPairs, 1)
  assert.equal(q.failed.size, 0)
  assert.equal(
    sweep(
      open,
      Array.from(w, (i) => end[i].clone()),
      far,
    ).self.unresolved,
    1,
  )
  assert.throws(() => sweep(open, end, far, t(0, 0, 2, 1, 0, 3)))
  assert.throws(() => sweep(open, [end[0], end[0], end[2], end[3]], far, w))
  assert.throws(() => sweep(open, end.slice(1), far, w))
  const through = end.map((v) => v.clone())
  through[3].y = 0.45
  assert.equal(sweep(open, through, far, w).self.unresolved, 1)
})
test('separated lips may require a tilted plane before the final interval', () => {
  // x + y separates the open pair. The gaps projected perpendicular
  // to the initially horizontal mean edge point in opposite directions.
  const open = new Surface(
    p([4, 1, 0], [5, -1, 0], [6, 1, 0], [0, 0, 0], [1, 2, 0], [0, -1, 0]),
    t(0, 1, 2, 4, 3, 5),
  )
  const end = p([2, 1, 0], [3, 0, 0], [3, 4, 0], [-1, -2, 0])
  const w = t(0, 1, 2, 0, 1, 3)
  const r = sweep(open, end, far, w)
  assert.equal(r.self.sweptPairs, 1)
  assert.ok(r.self.deepest > 0)
  assert.equal(r.self.unresolved, 0)
  end[3].set(3, 3, 0)
  assert.equal(sweep(open, end, far, w).self.unresolved, 1)
})
test('two neighbours can rotate their common edge but may not pass through each other', () => {
  const start = new Surface(p([0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0]), t(0, 1, 2, 1, 0, 3))
  const direction = new Vector3(1, 2, 0.1).normalize()
  for (const angle of [-0.8, 0.01, 1.7]) {
    const end = start.points.map((v) => v.clone().applyAxisAngle(direction, angle))
    assert.equal(sweep(start, end, far).failed.size, 0)
  }
  const folded = start.points.map((v) => v.clone())
  folded[3].set(0.12, 0.4, 0)
  assert.equal(sweep(start, folded, far).self.unresolved, 1)
})
test('a dart return allows one persistent vertex and a merging edge', () => {
  const m = new Surface(
    p([0, 0, 0], [1, 0.1, 0], [0, 1, 0], [1, -0.1, 0], [0, -1, 0]),
    t(0, 1, 2, 3, 0, 4),
  )
  const end = p([0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0])
  assert.equal(sweep(m, end, far, t(0, 1, 2, 1, 3)).failed.size, 0)
  assert.equal(sweep(m, m.points, far).failed.size, 0)
})
test('a face collapsing between two correctly oriented snapshots fails the path test', () => {
  assert.equal(minimumQuadratic(1, -1, 1), 0)
  assert.equal(minimumQuadratic(1, 2, 3), 1)
  assert.equal(minimumQuadratic(2, 4, 1), 1)
  const open = mesh(0)
  const closed = new Surface(p([0, 0, 0], [-1, 0, 0], [0, -1, 0]), open.indices)
  const b = {
    faces: 1,
    triangles: open.indices,
    sewn: open.indices,
    weld: t(0, 1, 2),
    sewnNodes: 3,
  } as Block
  const paper = Float64Array.of(0, 0, 1, 0, 0, -1)
  const check = (end: Surface) => proveClosure(b, paper, open.normals, open.points, far, open, end)
  const valid = check(open)
  assert.ok(valid.report.passed)
  assert.equal(valid.report.direct.minReferenceAreaRatio, 1)
  const q = check(closed)
  assert.equal(q.report.direct.invalidFaces, 1)
  assert.equal(q.report.kind, 'unresolved')
  assert.equal(q.report.passed, false)
  assert.equal(check(mesh(15)).report.passed, false)
  assert.equal(
    check(new Surface(p([0, 0, 0], [1.501, 0, 0], [0, 1, 0]), open.indices)).report.passed,
    false,
  )
})

// Two separated panels of a rectangular sleeve. Paper uses y-down.
import { proveOpening } from '../src/simulation/sewn/opening.ts'
import { atClosure } from '../src/simulation/sewn/frames.ts'
import { probe } from '../src/simulation/sewn/probe.ts'
import { pack } from '../src/simulation/sewn/assemble.ts'
import type { Trial } from '../src/simulation/sewn/trial.ts'
test('a separated start contracts every point along a paired interval, including substeps', () => {
  const open = new Surface(
    p([0, 0.1, 0], [20, 0.1, 0], [0, 20, 0], [20, -0.1, 0], [0, -0.1, 0], [20, -20, 0]),
    t(0, 1, 2, 3, 4, 5),
  )
  const end = p([0, 0, 0], [20, 0, 0], [0, 20, 0], [20, -20, 0])
  const w = t(0, 1, 2, 1, 0, 3)
  const b = {
    triangles: open.indices,
    sewn: t(0, 1, 2, 1, 0, 3),
    seams: [{ key: 'test', points: t(0, 4, 1, 3) }],
    weld: w,
    paperNodes: 6,
    sewnNodes: 4,
    faces: 2,
  } as Block
  const flat = Float64Array.of(0, 0, 20, 0, 0, -20, 20, 0, 0, 0, 20, 20)
  const n = end.map(() => new Vector3(0, 0, 1))
  const entered = proveOpening(b, flat, n, end, far, open)
  assert.ok(entered)
  assert.equal(entered.report.gaps.reversingIntervals, 0)
  assert.equal(entered.report.gaps.stations, 2)
  const route = proveClosure(b, flat, n, end, far, open, new Surface(end, b.sewn))
  assert.equal(route.report.kind, 'direct')
  const trial = {
    block: b,
    parted: entered.parted,
    loose: pack(open.points),
    paper: flat,
    points: pack(end),
    waypoint: null,
    report: { digitalPass: true, opening: entered.report, path: route.report },
  } as Trial
  let previous = Infinity
  for (const step of [0, 0.35, 0.5, 1, 1.75, 2]) {
    const frame = atClosure(trial, step)!
    assert.equal(frame.separate, step < 2)
    assert.ok(frame.gap < previous)
    previous = frame.gap
    for (const fraction of [0.1, 0.5, 0.7]) {
      const mark = probe(trial, 0, fraction, frame)!
      assert.ok(Math.abs(mark.shownGap - frame.gap) < 1e-6)
      assert.ok(Math.abs(mark.shownCm![0] - fraction * 2) < 1e-6)
    }
  }
  assert.equal(previous, 0)
  assert.equal(atClosure({ ...trial, parted: null }, 0.5), undefined)
  const shifted = Float64Array.from(end.flatMap((v) => [v.x, v.y, v.z + 0.1]))
  const mid = atClosure({ ...trial, waypoint: shifted }, 2.5)!
  assert.ok(Math.abs(mid.src[2] - 0.05) < 1e-7)
  assert.equal(mid.separate, false)
  assert.equal(mid.gap, 0)
})

test('a narrow seam corner clears both incident faces regardless of their order', () => {
  // A slanted lip runs into the corner of a bent two-triangle panel.
  // The edge must become coplanar with one separator and remain strictly
  // to the side of the neighbouring one until the shared tip is formed.
  const gap = 0.000095
  const start = p(
    [1, -4, -4],
    [4, -0.02, -0.01],
    [-0.04, 2.2 * gap, gap],
    [4.05, 0, 0],
    [-1, 3, 0],
    [0, 0, 0],
    [-4, 0.8, -0.02],
  )
  const end = p([1, -4, -4], [4, -0.007, -0.008], [0, 0, 0], [-1, 3, 0.08], [-4, 1, -0.05])
  const weld = t(0, 1, 2, 1, 3, 2, 4)
  const paper = Float64Array.of(1, 6, 4, 0, 0, 0, 4, 0, -1, -3, 0, 0, -4, -1)
  for (const triangles of [t(0, 1, 2, 6, 5, 4, 3, 4, 5), t(0, 1, 2, 3, 4, 5, 6, 5, 4)]) {
    const sewn = triangles.map((i) => weld[i])
    const b = { triangles, weld, sewn, paperNodes: 7, sewnNodes: 5, faces: 3 } as Block
    const a = new Surface(
      start.map((v) => v.clone()),
      triangles,
    )
    const c = new Surface(
      end.map((v) => v.clone()),
      sewn,
    )
    const witness = proveClosure(b, paper, c.normals, c.points, far, a, c)
    assert.deepEqual(a.points, start)
    assert.deepEqual(c.points, end)
    assert.equal(witness.report.direct.self.unresolved, 2)
    assert.equal(witness.report.kind, 'staged')
    assert.ok(witness.waypoint && witness.report.passed)
    assert.ok((witness.report.localShiftMm ?? Infinity) < 0.05)
    assert.equal(witness.report.segments.length, 2)
    for (const leg of witness.report.segments) {
      assert.equal(leg.self.unresolved + leg.body.unresolved + leg.invalidFaces, 0)
    }
  }
})
