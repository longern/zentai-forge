// Local conformance test of the production kernels. Two elastic strips
// straddle a shared seam. Both dispatches finish on a partial workgroup.
import { Vector3 } from 'three'
import { trialDevice } from '../../src/engine/gpu.ts'
import { clothSolver, relaxCloth } from '../../src/simulation/stitchGPU.ts'
import { assemble, packPlanes } from '../../src/simulation/sewn/assemble.ts'
import type { Contacts } from '../../src/simulation/sewn/contact.ts'
import type { Block } from '../../src/simulation/sewn/template.ts'

function strips() {
  const width = 11,
    height = 9
  const n = width * height
  const paper: number[] = [],
    tri: number[] = [],
    weld: number[] = [],
    seam: number[] = []
  const rest: Vector3[] = []
  for (let y = 0; y < height; y++) {
    seam.push(y * width + width - 1, n + y * width)
    for (let x = 0; x < 2 * width - 1; x++) rest.push(new Vector3(x * 3.24, y * 3.14, 0))
  }
  for (let side = 0; side < 2; side++) {
    for (let y = 0; y < height; y++)
      for (let x = 0; x < width; x++) {
        const i = weld.length
        paper.push(side * 40 + x * 3, 30 - y * 3)
        weld.push(y * (2 * width - 1) + side * (width - 1) + x)
        if (x + 1 < width && y + 1 < height)
          tri.push(i, i + 1, i + width, i + 1, i + width + 1, i + width)
      }
  }
  const block = {
    paperNodes: 2 * n,
    sewnNodes: rest.length,
    faces: tri.length / 3,
    triangles: Uint16Array.from(tri),
    sewn: Uint16Array.from(tri, (i) => weld[i]),
    weld: Uint16Array.from(weld),
    seams: [{ key: 'centre', points: Uint16Array.from(seam) }],
  } as Block
  return assemble(
    block,
    Float64Array.from(paper),
    rest,
    rest.map(() => new Vector3(0, 0, 1)),
    'CL02',
  )
}

function compare(actual: Float32Array, expected: Float32Array) {
  if (
    actual.length !== expected.length ||
    !actual.every((v, i) => Number.isFinite(v) && v === expected[i])
  )
    throw Error('resident solution differs from an independent restart')
}

async function testSolver() {
  if (!(await trialDevice())) throw Error('WebGPU unavailable')
  const { stepper, initial } = strips()
  const solver = clothSolver(stepper)
  const signal = new AbortController().signal
  const last = 4 * (initial.length - 1)
  const start = stepper.start.slice()
  const time = (k: number) => {
    if (!Number.isInteger(k) || k % 64) throw Error('invalid progress')
  }
  let count = 0
  try {
    const lengths = [192, 320, 256, 192]
    for (const [i, n] of lengths.entries()) {
      const planes: Contacts = initial.map(() => [])
      const extra = new Map<number, Vector3>()
      if (i === 1) {
        // Grow both the constraint range and the extra-normal prefix.
        extra.set(0, new Vector3(1, 0, 0.2).normalize())
        planes.at(-1)!.push({ n: new Vector3(0, 0, 1), d: 1.5 })
      }
      if (i === 3) stepper.start = start.slice()
      packPlanes(stepper, planes, extra)
      const events: number[] = []
      const result = await solver.advance(
        n,
        (x) => {
          time(x)
          events.push(x)
        },
        signal,
      )
      if (events.at(-1) !== n || events.some((x, j) => x <= (events[j - 1] ?? 0)))
        throw Error('progress went backwards')
      const reset = () => ({ ...stepper, start: stepper.start.slice() })
      const expected = await relaxCloth(reset(), n, time, signal)
      const previous = await relaxCloth(reset(), n - 64, time, signal)
      compare(result.points, expected.points)
      compare(result.prev, previous.points)
      if (i === 0) {
        const a = 4 * 10,
          b = 4 * 99
        if (!(Math.abs(result.points[a] - result.points[b]) < Math.abs(start[a] - start[b])))
          throw Error('seam did not close')
      }
      if (i === 1 && result.points[last + 2] < 1.499) throw Error('last contact missing')
      if (i === 2 && result.points[last + 2] >= 1.49) throw Error('stale contact after shrink')
      stepper.start = result.points
      count += 2
    }
    const controller = new AbortController()
    controller.abort()
    try {
      await solver.advance(128, time, controller.signal)
      throw Error('ignored cancellation')
    } catch (e) {
      if (e !== controller.signal.reason) throw e
    }
    return {
      nodes: initial.length,
      faces: stepper.cells.length / 8,
      comparisons: count,
      passed: true,
    }
  } finally {
    solver.release()
  }
}
Object.assign(globalThis, { testSolver })
