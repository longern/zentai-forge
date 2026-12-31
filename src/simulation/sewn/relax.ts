import { materialSupport, screens, type Support } from './criteria.ts'
import type { Vector3 } from 'three'
import { Surface, xyz } from './surface.ts'
import { clothSolver } from '../stitchGPU.ts'
import { addSupports, contactInspector, weldContacts, type Contacts } from './contact.ts'
import { separateLips } from './lips.ts'
import { conflicting } from './projection.ts'
import { assemble, packPlanes } from './assemble.ts'
import type { Block } from './template.ts'
import type { Fabric } from '../stitch.ts'

export type Progress = (stage: string, steps: number) => void

// Solve seam springs first with separate degrees of freedom. Retain the
// solution for acceptance *before* full closure. Then equilibrate again
// with continuous displacements along the shared seam line.
export async function phase(
  b: Block,
  paper: Float64Array,
  body: Surface,
  reference: Surface,
  normals: Vector3[],
  fabric: Fabric,
  signal: AbortSignal,
  progress: Progress,
  closed?: Vector3[],
  iterations = 1024,
  support: Support = materialSupport,
  previous?: Contacts,
) {
  const { stepper, initial, t, stitches } = assemble(
    b,
    paper,
    reference.points,
    normals,
    fabric,
    closed,
    support.backing,
    support.line,
  )
  const contacts: Contacts =
    closed && previous ? weldContacts(previous, b.weld, b.sewnNodes) : initial.map(() => [])
  let steps = 0
  const extra = new Map<number, Vector3>()
  const baseStep = initial.map((_, i) => stepper.nodes[12 * i + 3])
  let preContactCrossings: number | undefined
  const inspect = contactInspector(body)
  const solver = clothSolver(stepper)
  try {
    for (let pass = 0; ; pass++) {
      const label = closed ? '复核合缝后的受力' : '拉合独立缝边'
      const count = pass === 0 ? iterations : iterations / 2
      if (extra.size) {
        // The extra area stiffness also requires a smaller local step.
        for (const f of extra.keys())
          for (let j = 0; j < 3; j++) {
            const i = t[3 * f + j]
            stepper.nodes[12 * i + 3] = baseStep[i] * 0.5
          }
      }
      if (conflicting(contacts, normals, closed ? undefined : b.weld).length)
        throw Error('接触面在局部范围内没有可行交点。')
      packPlanes(stepper, contacts, extra)
      const result = await solver.advance(count, (i) => progress(label, steps + i), signal)
      steps += count
      signal.throwIfAborted()
      if (!result.points.every(Number.isFinite) || !result.prev.every(Number.isFinite))
        throw Error('试缝计算发散')
      const surface = new Surface(xyz(result.points, 1, 4), t)
      const audit = inspect(surface)
      // Splitting an edge can turn one lip contact into a whole sequence
      // of neighbouring contacts. Terminate on actual convergence below,
      // allowing additional passes for propagation on the subdivided mesh.
      // The cap is only a stop condition. It never clears a failed check.
      const last = pass >= 48
      const changes = last
        ? 0
        : addSupports(contacts, reference, surface, body, audit, extra, support.separator, closed)
      if (changes) {
        // Changed body geometry takes priority over stale lip frames. The
        // next pass rebuilds any still-needed separators at the new pose.
        const bad = conflicting(contacts, normals, closed ? undefined : b.weld)
        for (const i of bad) contacts[i] = contacts[i].filter((p) => !p.lip)
        if (bad.length && conflicting(contacts, normals, closed ? undefined : b.weld).length)
          throw Error('局部接触约束不相容，无法完成试缝。')
      }
      if (!changes || (!closed && pass >= 2)) {
        const hits = surface.intersections()
        preContactCrossings ??= hits.length
        const separators =
          closed || last || !hits.length
            ? 0
            : separateLips(b, reference, surface, hits, contacts, normals, changes > 0)
        const prev = xyz(result.prev, 1, 4)
        // Even a handful of moving nodes can displace a fingertip or an
        // ankle seam. Inspect the entire field after contact has stabilized.
        const moving = surface.points.some((v, i) => v.distanceTo(prev[i]) > screens.movementMaxMm)
        if (!changes && !separators && (last || !moving))
          return {
            initial,
            surface,
            audit,
            stepper,
            stitches,
            contacts,
            steps,
            secondaryAreaChecks: extra.size,
            prev,
            preContactCrossings,
            self: hits.length,
          }
      }
      stepper.start = result.points
    }
  } finally {
    solver.release()
  }
}
export type Phase = Awaited<ReturnType<typeof phase>>
