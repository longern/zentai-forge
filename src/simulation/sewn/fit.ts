import { Vector3 } from 'three'
import type { Pattern } from '../pattern.ts'
import { sections, bandTargets, type GradeConstraint } from './rings.ts'
import { gradeToBody, relieve } from './metric.ts'
import { attach, type Block } from './template.ts'
import { Surface, xyz, middle, vertices } from './surface.ts'

export type FitMode = 'balanced' | 'local' | 'reference' | number
export const modes = { balanced: '平衡放码', local: '小幅放码', reference: '原净线' }
export function label(mode: FitMode) {
  return typeof mode === 'number' ? '原净线 · ' + mode + ' cm' : modes[mode]
}

// Correct the registration, never the simulated result. Transporting an
// offset on a changing surface does not preserve clearance across a crease.
function clearReference(
  b: Block,
  reference: Surface,
  body: Surface,
  source: Vector3[],
  before: Float32Array,
) {
  let garment = reference,
    old: Surface | undefined
  for (let i = 0; i < 4; i++) {
    const pairs = garment.intersections(body)
    const shifts = new Map<number, number>()
    for (const [f, j] of pairs) {
      const face = garment.faces[f],
        n = face.getNormal(new Vector3())
      const depth = Math.max(...vertices(body.faces[j]).map((x) => n.dot(x) - n.dot(face.a)))
      shifts.set(f, Math.max(shifts.get(f) ?? 0, Math.min(0.9, depth + 0.11)))
    }
    const move = new Map<number, Vector3>()
    for (const [f, d] of shifts)
      move.set(f, garment.faces[f].getNormal(new Vector3()).multiplyScalar(d))
    for (let f = 0; f < garment.faces.length; f++) {
      const t = garment.faces[f],
        centre = middle(t),
        nearest = body.nearest(centre)
      if (t.getNormal(new Vector3()).dot(nearest.normal) > 0.07) continue
      old ??= new Surface(xyz(before, 1000), body.indices)
      const a = b.sewn[f * 3],
        c = b.sewn[f * 3 + 1],
        d = b.sewn[f * 3 + 2]
      const x = source[a]
        .clone()
        .add(source[c])
        .add(source[d])
        .multiplyScalar(1 / 3)
      const { face, w } = old.nearest(x),
        target = body.faces[face]
      const q = new Vector3()
        .addScaledVector(target.a, w.x)
        .addScaledVector(target.b, w.y)
        .addScaledVector(target.c, w.z)
      const n = q.clone().sub(nearest.point).normalize()
      const slack = centre.sub(q.lerp(nearest.point, 0.5)).dot(n)
      if (slack < 0.12) move.set(f, n.multiplyScalar(Math.min(0.36, 0.12 - slack)))
    }
    if (!move.size) break
    for (const [f, d] of move) for (const point of vertices(garment.faces[f])) point.add(d)
    garment = new Surface(garment.points, b.sewn)
  }
  return garment
}

export function prepare(b: Block, p: Pattern, mode: FitMode, retained?: Float64Array) {
  const body = new Surface(xyz(p.body, 1000), p.triangles)
  let reference = new Surface(attach(b, p), b.sewn)
  const scale = typeof mode === 'number' ? mode / 120 : b.mmPerPixel
  if (!Number.isFinite(scale) || scale <= 0) throw Error('图宽无效')
  const raw = Float64Array.from(b.raw, (v) => v * scale)
  const standard =
    mode === 'balanced'
      ? Float64Array.from(b.balanced)
      : mode === 'local'
        ? Float64Array.from(b.graded)
        : raw
  const { mesh } = p
  if (retained && (retained.length !== raw.length || !retained.every(Number.isFinite)))
    throw Error('复核纸样无效')
  // A contact-only repeat owns its own immutable input snapshot, including
  // when running on the window without a Worker postMessage copy.
  let paper = retained?.slice() ?? standard
  let adjusted = false
  let gradeBands: ReturnType<typeof bandTargets>['inspect'] = () => []
  let gradeRings = (work: Float64Array): GradeConstraint[] =>
    sections(b, p, reference.points, standard, work, raw)
  if (mesh.block) {
    const before = p.body.slice(),
      pos = mesh.block.positions
    mesh.weld.forEach((j, i) => {
      before[3 * j] = pos[3 * i]
      before[3 * j + 1] = pos[3 * i + 1]
      before[3 * j + 2] = pos[3 * i + 2]
    })
    adjusted = before.some((x, i) => x !== p.body[i])
    if (adjusted) {
      const source = attach(b, { ...p, body: before })
      reference = clearReference(b, reference, body, source, before)
      if (mode === 'balanced') {
        const targets = bandTargets(
          b,
          xyz(before, 1000),
          source,
          body.points,
          reference.points,
          standard,
        )
        gradeBands = targets.inspect
        gradeRings = (work: Float64Array) => {
          return [
            ...targets.constraints(work),
            ...sections(b, p, reference.points, standard, work, raw),
          ]
        }
      }
      if (!retained && paper !== raw) {
        const rings = gradeRings(standard)
        const proposed = gradeToBody(b, standard, source, reference.points, rings)
        paper = relieve(b, proposed, reference.points, gradeRings(proposed), 80, [], standard)
      }
    }
  }
  const normals = reference.points.map((x) => body.nearest(x).normal)
  return {
    body,
    reference,
    normals,
    raw,
    standard,
    paper,
    scale,
    adjusted,
    mode,
    gradeRings,
    gradeBands,
  }
}

export type Fit = ReturnType<typeof prepare>
