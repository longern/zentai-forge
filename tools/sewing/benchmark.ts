// Headless browser entry. Exercise the application modules, including their
// WGSL kernels, without opening the studio or needing a server.
import { createTemplate } from '../../src/engine/mesh.ts'
import { defaults, type Inputs } from '../../src/engine/measurements.ts'
import { pattern } from '../../src/simulation/pattern.ts'
import { decodeBlock } from '../../src/simulation/sewn/template.ts'
import { sew, type Trial } from '../../src/simulation/sewn/trial.ts'
import { revise } from '../../src/simulation/sewn/revise.ts'
import { pack } from '../../src/simulation/sewn/assemble.ts'
import type { Support } from '../../src/simulation/sewn/criteria.ts'
import type { FitMode } from '../../src/simulation/sewn/fit.ts'
import { trialGLB } from '../../src/simulation/sewn/glb.ts'
import { trialFile } from '../../src/simulation/sewn/export.ts'
import { assemble } from '../../src/simulation/sewn/assemble.ts'
import { xyz } from '../../src/simulation/sewn/surface.ts'
import { relaxCloth } from '../../src/simulation/stitchGPU.ts'
import type { Fabric } from '../../src/simulation/stitch.ts'
import { quantile } from '../../src/simulation/sewn/inspect.ts'

const make = await createTemplate(await (await fetch('/garment.bin')).arrayBuffer())
const block = decodeBlock(new Uint8Array(await (await fetch('/block')).arrayBuffer()))
const signal = new AbortController().signal

async function refinement(edges: number[]) {
  const coarse = decodeBlock(new Uint8Array(await (await fetch('/coarse')).arrayBuffer()))
  if (
    coarse.topology !== block.topology ||
    edges.length !== 2 * (block.paperNodes - coarse.paperNodes) ||
    !coarse.weld.every((v, i) => v === block.weld[i]) ||
    !coarse.raw.every((v, i) => v === block.raw[i]) ||
    !coarse.balanced.every((v, i) => v === block.balanced[i])
  )
    throw Error('加密母网格不匹配')
  for (let j = 0; j < edges.length; j += 2) {
    const i = coarse.paperNodes + j / 2
    const a = edges[j],
      b = edges[j + 1]
    if (![a, b].every((v) => Number.isInteger(v) && v >= 0 && v < i)) throw Error('加密父边不匹配')
    for (const k of [0, 1]) {
      const mid = (field: ArrayLike<number>) => (field[a * 2 + k] + field[b * 2 + k]) * 0.5
      const j = i * 2 + k
      if (Math.fround(mid(block.raw)) !== block.raw[j] || mid(block.balanced) !== block.balanced[j])
        throw Error('加密中点不匹配')
    }
  }
  block.refinement = { coarse, paperEdges: Uint16Array.from(edges) }
}

// Secondary test ONLY. No mandrel, no body tether and no photograph
// involved. Limits depth, but does not model contact between folded layers.
async function flatten(result: Trial) {
  const vertices = xyz(result.points, 1, 4)
  const { stepper } = assemble(
    block,
    result.paper,
    vertices,
    vertices,
    result.report.fabric,
    vertices,
    0,
  )
  for (let i = 2; i < stepper.start.length; i += 4)
    stepper.start[i] = Math.min(3, Math.max(-3, stepper.start[i] * 0.025))
  const history = []
  for (let stage = 0; stage < 2; stage++) {
    const { points, prev } = await relaxCloth(stepper, 16384, () => {}, signal, true)
    const before = xyz(prev, 1, 4)
    const displacement = xyz(points, 1, 4).map((p, i) => p.distanceTo(before[i]))
    history.push({
      steps: (stage + 1) * 16384,
      movement99: quantile(displacement, 0.99),
      movementMax: Math.max(...displacement),
    })
    stepper.start = points
  }
  return { history, xyz: Array.from(stepper.start).filter((_, i) => i % 4 !== 3) }
}

type Options = {
  inputs?: Inputs
  mode?: FitMode
  fabric?: Fabric
  iterations?: number
  support?: Support
  plate?: boolean
  full?: boolean
  fixed?: number[]
  rework?: number[]
}
async function run({
  inputs = {},
  mode = 'balanced',
  fabric = 'CL02',
  iterations = 1024,
  support,
  plate,
  full,
  fixed,
  rework,
}: Options) {
  const p = pattern(await make({ ...defaults, ...inputs }))
  const encode = async (r: Trial) => {
    const summary = { requestedCm: inputs, measurementsCm: p.mesh.values, report: r.report }
    const review = full ? trialFile(p, r) : undefined
    const glb = full
      ? await new Promise<string>((resolve, reject) => {
          const reader = new FileReader()
          reader.onload = () => resolve((reader.result as string).split(',')[1])
          reader.onerror = reject
          reader.readAsDataURL(new Blob([trialGLB(r)]))
        })
      : undefined
    return { summary, review, glb, plate: plate ? await flatten(r) : undefined }
  }
  if (fixed && rework) {
    const out = await revise(
      block,
      p,
      fabric,
      { paper: Float64Array.from(fixed), closed: pack(xyz(Float32Array.from(rework), 1, 3)) },
      signal,
      (s, n) => {
        if (!n) console.log(s)
      },
    )
    return JSON.stringify({ ...(await encode(out.supported)), contact: await encode(out.contact) })
  }
  const r = await sew(
    block,
    p,
    mode,
    fabric,
    signal,
    (s, n) => {
      if (!n || n % 1024 === 0) console.log(n ? `${s} · ${n}` : s)
    },
    iterations,
    support,
    fixed && Float64Array.from(fixed),
  )
  return JSON.stringify(await encode(r))
}
Object.assign(window, { run, refinement })
