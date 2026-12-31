import { Vector3 } from 'three'
import { misplacedEnds } from './junctions.ts'
import tips from '../../engine/fingertips.json' with { type: 'json' }
import { bandPlanes, localFrame, type Plane } from './planes.ts'
import type { Block } from './template.ts'

// Geometric design criteria for this panel construction, not measured
// pressure limits. The toe and the fork at the Achilles are allowed to turn.
export const routeLimits = {
  firstStation: 20,
  lastStation: 84,
  sideInsetFraction: 0.2,
  riseFraction: 0.05,
  toeMinFraction: 0.92,
  heelMaxFraction: 0.28,
  digitAlignment: 0.5,
} as const

type Side = 'L' | 'R'
type Rail = Vector3[]
type Test = { key: string; passed: boolean; rule: string }
type Cut = { x: number; y: number; z: number }
type Frame = {
  lateral: number
  forward: number
  heel: number
  length: number
  bottom: number
}
type Trace = {
  station: number
  widthMm: number
  insetMm: number
  riseMm: number
  passed: boolean
}
type Profile = {
  key: string
  lengthMm: number
  heelMm: number
  toeMm: number
  sections: Trace[]
  passed: boolean
}
const sideSign = (side: Side) => (side === 'R' ? 1 : -1)

// Estimate azimuth from the bottom of each *body* foot, independently of
// pattern rotation, the result of the solve, or any texture.
function footAxis(body: Rail, sign: number, height: number): Frame {
  const half = body.filter((p) => p.x * sign > 0)
  let bottom = Infinity
  for (const v of half) bottom = Math.min(bottom, v.y)
  const low = half.filter((v) => v.y < bottom + height * 0.017)
  const centre = new Vector3()
  for (const v of low) centre.add(v)
  centre.divideScalar(low.length)
  let xx = 0,
    xz = 0,
    zz = 0
  for (const v of low) {
    const x = v.x - centre.x,
      z = v.z - centre.z
    xx += x * x
    xz += x * z
    zz += z * z
  }
  const theta = 0.5 * Math.atan2(2 * xz, zz - xx)
  const lateral = Math.sin(theta),
    forward = Math.cos(theta)
  let heel = Infinity,
    toe = -Infinity
  for (const p of half)
    if (p.y < bottom + height * 0.05) {
      const z = p.x * lateral + p.z * forward
      heel = Math.min(heel, z)
      toe = Math.max(toe, z)
    }
  if (!(toe > heel && low.length > 2 && zz > xx)) throw Error('无法确定足部方向')
  return { lateral, forward, heel, length: toe - heel, bottom }
}

function onLine(a: Cut, b: Cut, z: number) {
  const t = (z - a.z) / (b.z - a.z)
  return { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t, z }
}

function hits(p: Cut[], z: number, ceiling: number) {
  const q: Cut[] = []
  for (let i = 1; i < p.length; i++) {
    const a = p[i - 1],
      b = p[i]
    if (a.z <= z !== b.z <= z) {
      const v = onLine(a, b, z)
      if (v.y < ceiling) q.push(v)
    }
  }
  return q
}

// Both the seam and the silhouette come from the final welded triangles.
// Intersect edges analytically: the lowest sample need not be a mesh vertex.
export function footProfile(
  body: Rail,
  positions: Rail,
  index: ArrayLike<number>,
  inner: Rail,
  outer: Rail,
  side: Side,
  height: number,
) {
  const sign = sideSign(side)
  const frame = footAxis(body, sign, height)
  const { lateral, forward, heel, length, bottom } = frame
  const foot = (p: Vector3) => ({
    x: sign * (p.x * forward - p.z * lateral),
    y: p.y - bottom,
    z: p.x * lateral + p.z * forward - heel,
  })
  const cap = length / 3
  const stations = Array.from(
    { length: routeLimits.lastStation - routeLimits.firstStation + 1 },
    (_, i) => ({
      station: i + routeLimits.firstStation,
      lo: Infinity,
      hi: -Infinity,
      base: Infinity,
    }),
  )
  const points = positions.map((p) => (p.x * sign > 0 ? foot(p) : null))
  // Intersect the part of each triangle below the ankle. A section can
  // end on the clipping plane as well as on one of the original edges.
  const add = (a: Cut, b: Cut) => {
    if (a.z >= b.z) return
    const first = Math.max(routeLimits.firstStation, Math.ceil((a.z / length) * 100))
    const last = Math.min(routeLimits.lastStation, Math.floor((b.z / length) * 100))
    for (let j = first; j <= last; j++) {
      const row = stations[j - routeLimits.firstStation]
      const v = onLine(a, b, (j * length) / 100)
      if (v.y > cap) continue
      row.lo = Math.min(row.lo, v.x)
      row.hi = Math.max(row.hi, v.x)
      row.base = Math.min(row.base, v.y)
    }
  }
  for (let i = 0; i < index.length; i += 3) {
    const a = points[index[i]],
      b = points[index[i + 1]],
      c = points[index[i + 2]]
    if (!a || !b || !c || Math.min(a.y, b.y, c.y) >= cap) continue
    // A welded oriented mesh includes each edge in both directions.
    add(a, b)
    add(b, c)
    add(c, a)
    if (Math.max(a.y, b.y, c.y) <= cap) continue
    const edge: Cut[] = []
    const face = [a, b, c, a]
    for (let k = 0; k < 3; k++) {
      const u = face[k],
        v = face[k + 1]
      if (u.y <= cap === v.y <= cap) continue
      const t = (cap - u.y) / (v.y - u.y)
      edge.push({ x: u.x + (v.x - u.x) * t, y: cap, z: u.z + (v.z - u.z) * t })
    }
    edge.sort((u, v) => u.z - v.z)
    add(edge[0], edge[1])
  }
  function trace(rail: Rail, out: boolean): Profile {
    const q = rail.map(foot)
    const key = (out ? 'footOuter-' : 'footInner-') + side
    const sections = stations.map(({ station, lo, hi, base }) => {
      const points = hits(q, (station * length) / 100, cap)
      const widthMm = hi - lo
      if (points.length !== 1 || !(widthMm > 0) || !Number.isFinite(base))
        return {
          station,
          widthMm: Math.max(0, widthMm),
          insetMm: 0,
          riseMm: 0,
          passed: false,
        }
      const [v] = points,
        insetMm = out ? hi - v.x : v.x - lo,
        riseMm = v.y - base
      const passed =
        insetMm >= -1e-5 &&
        insetMm <= routeLimits.sideInsetFraction * widthMm &&
        riseMm >= routeLimits.riseFraction * widthMm
      return { station, widthMm, insetMm, riseMm, passed }
    })
    const heelMm = (out ? q[0] : q.at(-1)!).z
    const toeMm = (out ? q.at(-1)! : q[0]).z
    const passed =
      heelMm < routeLimits.heelMaxFraction * length &&
      toeMm > routeLimits.toeMinFraction * length &&
      sections.every((s) => s.passed)
    return { key, lengthMm: length, heelMm, toeMm, sections, passed }
  }
  return { profiles: [trace(outer, true), trace(inner, false)], foot, length }
}

function lengthOf(line: Rail) {
  let d = 0
  for (let i = 1; i < line.length; i++) d += line[i].distanceTo(line[i - 1])
  return d
}

function along(line: Rail, d: number) {
  for (let i = 1; i < line.length; i++) {
    const step = line[i].distanceTo(line[i - 1])
    if (d <= step && step > 0) return line[i - 1].clone().lerp(line[i], d / step)
    d -= step
  }
  return line[line.length - 1]
}

function between(line: Rail, fraction = 0.5) {
  return along(line, lengthOf(line) * fraction)
}

function uprightSpan(body: Rail) {
  let low = Infinity,
    high = -Infinity
  for (const v of body) {
    low = Math.min(low, v.y)
    high = Math.max(high, v.y)
  }
  return high - low
}

// Test placement only after the unconstrained run. None of the checks
// projects, smooths or otherwise edits the positions being measured.
export function inspectRoutes(
  b: Pick<Block, 'sewn' | 'weld' | 'seams'>,
  body: Rail,
  settled: Rail,
) {
  const height = uprightSpan(body)
  const rails = new Map<string, Rail>()
  for (const { key, points } of b.seams) {
    const line: Rail = []
    for (let i = 0; i < points.length; i += 2) line.push(settled[b.weld[points[i]]])
    rails.set(key, line)
  }
  const planes = new Map<string, Plane>()
  for (const { key, side, plane } of bandPlanes(body)) planes.set(key + side, plane)
  const origin = (name: string) => new Vector3().fromArray(planes.get(name)!.origin)
  const tests = new Map<string, Test>()
  const profiles: Profile[] = []
  const check = (key: string, rule: string, passed: boolean) => {
    tests.set(key, { key, rule, passed })
  }
  const disconnected = misplacedEnds(b)
  const neck = origin('neck')
  const spine = rails.get('spine')!,
    seat = rails.get('seat')!
  check(
    'spine',
    'backCentre',
    spine.every((p) => Math.abs(p.x - neck.x) < height * 0.03) && between(spine).z < neck.z,
  )
  check(
    'seat',
    'seatCentre',
    seat.every((p) => Math.abs(p.x - neck.x) < height * 0.03) &&
      seat[0].z < seat.at(-1)!.z &&
      Math.min(...seat.map((p) => p.y)) < origin('thighL').y + height * 0.06,
  )
  for (const side of ['L', 'R'] as const) {
    const sign = sideSign(side)
    const key = (k: string) => k + '-' + side
    const rail = (k: string) => rails.get(key(k))!
    const test = (k: string, rule: string, passed: boolean) => check(key(k), rule, passed)
    const out = (v: Vector3) => sign * (v.x - neck.x)
    const at = (k: string, f = 0.5) => between(rail(k), f)
    const {
      profiles: pair,
      foot,
      length,
    } = footProfile(body, settled, b.sewn, rail('footInner'), rail('footOuter'), side, height)
    for (const p of pair) {
      profiles.push(p)
      check(p.key, 'footSide', p.passed)
    }
    if (rails.has(key('heel'))) {
      const heel = rail('heel').map(foot)
      test(
        'heel',
        'heelBack',
        heel.every((p) => p.z < length * routeLimits.heelMaxFraction && p.y > length * 0.05),
      )
    }
    const elbow = origin('elbow' + side)
    const shoulder = at('frontArm', 0)
    for (const part of ['crown', 'hoodDart'])
      test(part, 'headSide', rail(part).every((v) => v.y > neck.y) && out(at(part)) > 0)
    test('neck', 'neckSide', at('neck', 0).y > neck.y && shoulder.y < neck.y && out(at('neck')) > 0)
    for (const k of ['frontArm', 'backArm']) {
      const mid = at(k),
        other = at(k === 'frontArm' ? 'backArm' : 'frontArm')
      test(
        k,
        'armhole',
        out(mid) > 0 && mid.y > elbow.y && (k === 'frontArm' ? mid.z > other.z : mid.z < other.z),
      )
    }
    for (const k of ['side', 'waistDart'])
      test(k, 'torsoSide', out(at(k)) > height * 0.04 && at(k, 0).y > at(k, 1).y)
    test(
      'yoke',
      'backWaist',
      out(at('yoke')) > 0 && at('yoke').z < neck.z && out(at('yoke', 0)) > out(at('yoke', 1)),
    )
    // A sleeve may turn towards the back of the arm, but must not cross
    // the outside of the elbow. Track the same lip through the successive tapes.
    for (const k of ['sleeve', 'inseam']) {
      const levels =
        k === 'sleeve'
          ? ['bicep', 'elbow', 'forearm', 'wrist']
          : ['thigh', 'midThigh', 'knee', 'calf']
      let previous = -1
      const passed = levels.every((name) => {
        const local = rail(k).map(localFrame(planes.get(name + side)!))
        const hits: number[] = []
        for (let i = 1; i < local.length; i++) {
          const a = local[i - 1],
            b = local[i]
          if (a.y <= 0 === b.y <= 0) continue
          const t = a.y / (a.y - b.y),
            x = a.x + (b.x - a.x) * t
          if (x * sign >= 0) return false
          hits.push(i - 1 + t)
        }
        if (hits.length !== 1 || hits[0] <= previous) return false
        previous = hits[0]
        return true
      })
      test(k, 'limbInside', passed)
    }
    const tip = (finger: number) =>
      body[tips.find((v) => v.finger === finger && v.side === side)!.vertex]
    const wrist = origin('wrist' + side)
    const alongHand = tip(2).clone().sub(wrist),
      handLength = alongHand.length()
    alongHand.normalize()
    const span = tip(1).clone().sub(tip(4))
    span.addScaledVector(alongHand, -alongHand.dot(span))
    const handWidth = span.length()
    span.normalize()
    const grip = (v: Vector3) => {
      const u = v.clone().sub(wrist),
        d = u.dot(alongHand) / handLength
      return d > 0.2 && d < 0.47 && Math.abs(u.dot(span)) < handWidth * 0.25
    }
    test(
      'cuff',
      'palmBase',
      rail('cuff').every((v) => v.distanceTo(wrist) < handLength * 0.32 && !grip(v)),
    )
    for (const k of ['thumbDorsal', 'thumbVolar'])
      test(k, 'thumbWeb', rail(k).every((v) => !grip(v)) && at(k).clone().sub(wrist).dot(span) > 0)
    test(
      'thumb',
      'thumbTip',
      Math.min(...rail('thumb').map((v) => v.distanceTo(tip(0)))) < handWidth * 0.25,
    )
    for (let i = 0; i < 4; i++) {
      const a = 'finger' + 2 * i,
        b = 'finger' + (2 * i + 1)
      const first = rail(a).slice().reverse(),
        second = rail(b)
      const reach = Math.min(lengthOf(first), lengthOf(second))
      const correctTip =
        first[0].distanceTo(tip(4 - i)) < handWidth * 0.2 && second[0].equals(first[0])
      const lateral = [0.22, 0.35, 0.5, 0.6].every((r) => {
        const u = along(first, r * reach),
          v = along(second, r * reach)
        return v.sub(u).normalize().dot(span) >= routeLimits.digitAlignment
      })
      test(a, 'fingerSide', correctTip && lateral && !first.some(grip))
      test(b, 'fingerSide', correctTip && lateral && !second.some(grip))
    }
  }
  const runs = b.seams.map(({ key }) =>
    disconnected.has(key)
      ? { key, passed: false, rule: 'junction' }
      : (tests.get(key) ?? { key, passed: false, rule: 'unclassified' }),
  )
  return { runs, profiles, passed: runs.every((r) => r.passed) }
}
