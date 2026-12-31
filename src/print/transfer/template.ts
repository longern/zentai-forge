import { gunzipSync } from 'fflate'
import { bodyTopology, type Block } from '../../simulation/sewn/template.ts'
import type { MeshData } from '../../engine/mesh.ts'
import { auditSphere, type Chart } from './common.ts'
import { refine, transport } from './motion.ts'

// An immutable transfer registration can be reused across artworks and
// resolutions for the same pair of solved surfaces. No colours are stored.
export type Registration = { body: Chart; cloth: Chart }
export type Blank = {
  initial: Float32Array
  settled: Float32Array
  net: Float32Array
  fabric: string
  mode: 'balanced' | number
  allowance: number
}

// A seam can move to a different side of a limb without changing a single
// triangle. Bind the atlas to the exact body addresses and normal offsets.
function fieldId(a: Float32Array) {
  return bodyTopology(new Uint32Array(a.buffer, a.byteOffset, a.length))
}

export function bridge(data: Uint8Array, mesh: MeshData, block: Block) {
  const bytes = gunzipSync(data)
  if (bytes.length < 32) throw Error('转印模板不完整。')
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const n = view.getUint32(8, true),
    m = view.getUint32(12, true)
  const index = Uint32Array.from(mesh.index, (i) => mesh.weld[i])
  if (
    new TextDecoder().decode(bytes.subarray(0, 8)) !== 'ZFMAP2  ' ||
    m !== block.sewnNodes ||
    bytes.length !== 32 + 24 * (n + m) ||
    2 * n - 4 !== index.length / 3 ||
    view.getUint32(16, true) !== bodyTopology(index) ||
    view.getUint32(20, true) !== bodyTopology(block.sewn) ||
    view.getUint32(24, true) !== fieldId(block.attachment) ||
    view.getUint32(28, true) !== fieldId(block.offset)
  )
    throw Error('设计模型与布料模板不匹配。')
  const directions = new Float64Array(bytes.slice(32).buffer)
  const body: Chart = { nodes: directions.subarray(0, 3 * n), index }
  const cloth: Chart = { nodes: directions.subarray(3 * n), index: block.sewn }
  auditSphere(body)
  auditSphere(cloth)
  return { body, cloth }
}

export async function solvedCharts(
  mesh: MeshData,
  block: Block,
  blank: Blank,
  progress?: (v: number) => void,
) {
  const response = await fetch(import.meta.env.BASE_URL + 'cuts/ZF-Atlas-6.zfmap', {
    cache: 'no-cache',
  })
  if (!response.ok) throw Error('无法载入转印模板，请重试。')
  const { body, cloth } = bridge(new Uint8Array(await response.arrayBuffer()), mesh, block)
  progress?.(0.025)
  const fitted = transport(cloth, blank.initial, blank.settled)
  progress?.(0.04)
  return refine(body, fitted, blank.settled, mesh)
}
