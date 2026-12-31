// Lossless replay of completed trials. A snapshot is never a starting state
// for the solver. A different body, net, material or tolerance is a miss.
import { gunzipSync } from 'fflate'
import type { Pattern } from '../pattern.ts'
import { fabrics } from '../stitch.ts'
import { bendingRigidityMicroNm, materialSupport, screens, trialFormat } from './criteria.ts'
import { loadBlock, type Block } from './template.ts'
import type { Trial } from './trial.ts'
import { routeLimits } from './routes.ts'
import { junctions } from './junctions.ts'
import { digest } from '../../engine/digest.ts'

export { digest }

export async function trialKey(p: Pattern, b: Block) {
  const schema = new TextEncoder().encode(
    JSON.stringify({
      format: trialFormat,
      contactOrder: 'body-first-in-local-ring',
      screens,
      routeLimits,
      endpoints: junctions(b.seams.some((s) => s.key === 'heel-L')),
      materialSupport,
      bendingRigidityMicroNm,
      fabrics,
      template: b.id,
      panels: b.panels,
      scale: b.mmPerPixel,
      topology: b.topology,
      seams: b.seams.map((s) => [s.key, s.points.length]),
    }),
  )
  const fields = [
    schema,
    p.body,
    p.triangles,
    b.raw,
    b.balanced,
    b.graded,
    b.offset,
    b.attachment,
    b.triangles,
    b.weld,
    b.sewn,
    b.panel,
    ...b.seams.map((s) => s.points),
  ]
  const data = new Uint8Array(fields.reduce((n, x) => n + 4 + x.byteLength, 0))
  const sizes = new DataView(data.buffer)
  let at = 0
  for (const part of fields) {
    sizes.setUint32(at, part.byteLength, true)
    data.set(new Uint8Array(part.buffer, part.byteOffset, part.byteLength), at + 4)
    at += 4 + part.byteLength
  }
  return digest(data)
}

export function decodeTrial(
  data: Uint8Array,
  block: Block,
  backing: number,
  mode: 'balanced' | number = 'balanced',
): Trial {
  const raw = gunzipSync(data)
  function check(ok: boolean) {
    if (!ok) throw Error('试缝存档与当前条件不匹配')
  }
  const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength)
  const len = view.getUint32(0, true)
  const meta: Pick<Trial, 'constraints' | 'report'> & { separated: boolean; staged: boolean } =
    JSON.parse(new TextDecoder().decode(raw.subarray(4, 4 + len)))
  const { report, constraints } = meta
  const scale = typeof mode === 'number' ? mode / 120 : block.mmPerPixel
  check(
    report.template === block.id &&
      report.mode === mode &&
      report.routes?.runs?.length === block.seams.length &&
      (mode === 'balanced'
        ? report.digitalPass && report.routes.passed
        : mode > 0 && mode <= 1000) &&
      !report.customBody &&
      !report.adjustment &&
      report.fabric === 'CL02' &&
      report.backingKPaPerMm === backing &&
      report.lineNPerMPerMm === materialSupport.line &&
      report.bendingRigidityMicroNm === bendingRigidityMicroNm &&
      report.iterations === 1024 &&
      report.mmPerPixel === scale &&
      report.productionReady === false &&
      JSON.stringify(report.thresholds) === JSON.stringify(screens),
  )
  let cursor = Math.ceil((4 + len) / 8) * 8
  const n = block.paperNodes,
    m = block.sewnNodes
  const take64 = (length: number) => {
    const a = new Float64Array(raw.buffer, raw.byteOffset + cursor, length)
    cursor += 8 * length
    return a
  }
  const take32 = (length: number) => {
    const a = new Float32Array(raw.buffer, raw.byteOffset + cursor, length)
    cursor += 4 * length
    return a
  }
  const packed = (count: number) => {
    const src = take32(count * 3),
      dst = new Float32Array(count * 4)
    for (let i = 0; i < count; i++) for (let j = 0; j < 3; j++) dst[4 * i + j] = src[3 * i + j]
    return dst
  }
  const trial: Trial = {
    block,
    report,
    constraints,
    paper:
      mode === 'balanced'
        ? Float64Array.from(block.balanced)
        : Float64Array.from(block.raw, (v) => v * scale),
    raw: Float64Array.from(block.raw, (v) => v * scale),
    parted: meta.separated ? take64(3 * n) : null,
    waypoint: meta.staged ? take64(3 * m) : null,
    before: packed(m),
    baseNormals: packed(m),
    initial: packed(n),
    loose: packed(n),
    prevOpen: packed(n),
    points: packed(m),
    prevClosed: packed(m),
    strain: take32(block.faces),
    load: take32(m),
  }
  check(cursor === raw.length)
  return trial
}

export async function recordedTrials(
  p: Pattern,
  signal: AbortSignal,
  mode: 'balanced' | number = 'balanced',
) {
  const { mesh } = p
  const basis = mesh.block?.positions
  if (!globalThis.crypto?.subtle || (basis && basis.some((v, i) => v !== mesh.positions[i]))) return
  const block = await loadBlock(signal)
  const key = await trialKey(p, block)
  const url = import.meta.env.BASE_URL + 'examples/sewn/'
  const manifest = await fetch(url + 'index.json', { signal })
  if (!manifest.ok) return
  const info = await manifest.json()
  if (info.key !== key) return
  const pair = mode === 'balanced' ? info : info.printed?.[String(mode)]
  if (!pair?.supported || !pair?.contact) return
  const read = async (file: string, backing: number) => {
    if (!/^[a-f0-9]{64}$/.test(file)) throw Error('未找到试缝存档')
    const response = await fetch(url + file + '.zfr', { signal })
    if (!response.ok) throw Error('试缝存档暂时不可用')
    const data = new Uint8Array(await response.arrayBuffer())
    if ((await digest(data)) !== file) throw Error('试缝存档校验失败')
    signal.throwIfAborted()
    return decodeTrial(data, block, backing, mode)
  }
  const [supported, contact] = await Promise.all([
    read(pair.supported, materialSupport.backing),
    read(pair.contact, 0),
  ])
  return { supported, contact }
}
