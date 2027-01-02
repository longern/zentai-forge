import { vertexNormals } from '../simulation/sewn/normals.ts'
import { Surface, xyz } from '../simulation/sewn/surface.ts'
import { shapeBlend } from './gpu.ts'
import type { Identity, MeshData } from './mesh.ts'

export type Mannequin = Pick<MeshData, 'positions' | 'index' | 'normals'>

// The original GNM skin and the closed garment have different topology.
// Share the solved coefficients, pose, floor and scale, never the garment's
// vertices, UVs, colours or the imported model's positions.
export async function createMannequin(buffer: ArrayBuffer) {
  const invalid = '人体模型数据不完整。'
  if (buffer.byteLength < 20 || new TextDecoder().decode(buffer.slice(0, 8)) !== 'ZFSKIN1 ')
    throw Error(invalid)
  const [count, length, modes] = new Uint32Array(buffer, 8, 3)
  const start = 20 + 12 * count
  const end = start + 6 * count * modes
  if (
    !count ||
    count > 65535 ||
    !modes ||
    !length ||
    length % 3 ||
    end + 2 * length !== buffer.byteLength
  )
    throw Error(invalid)
  const base = new Float32Array(buffer, 20, 3 * count)
  const index = new Uint16Array(buffer, end, length)
  if (index.some((i) => i >= count) || !base.every(Number.isFinite)) throw Error(invalid)
  const blend = await shapeBlend(new Int16Array(buffer, start, base.length * modes), base.length)
  return async ({ weights, floor, stretch }: Identity): Promise<Mannequin> => {
    const deltas = await blend.evaluate(weights)
    const positions = new Float32Array(base.length)
    for (let i = 0; i < base.length; i++) {
      const cm = base[i] + deltas[i] / 819100
      positions[i] = (i % 3 === 1 ? (cm - floor) * stretch : cm) / 100
    }
    return { positions, normals: vertexNormals(positions, index), index }
  }
}

// Only keep the part visible through the openings and a band underneath
// the edge. A closed hood is smoother than a face and a sock bridges the
// toes. Drawing the complete skin through those parts would pierce them.
// 0 = covered, 1 = mixed, 2 = open, in the original shell's face order.
export function exposedSkin(mesh: MeshData, body: Mannequin, open: Uint8Array): Mannequin {
  const { weld, index } = mesh
  if (open.length * 3 !== index.length) throw Error('人体与设计区域不匹配。')
  const near = new Uint8Array(weld.length),
    edge = new Uint8Array(weld.length)
  for (let i = 0; i < index.length; i++) {
    const state = open[Math.floor(i / 3)]
    const id = weld[index[i]]
    if (state) near[id] = 1
    if (state < 2) edge[id] = 1
  }
  const shell = new Surface(xyz(mesh.positions, 1000), index)
  for (let i = 0; i < shell.normals.length; i++) shell.normals[i].fromArray(mesh.normals, 3 * i)
  const skin = xyz(body.positions, 1000)
  const keep = new Uint8Array(skin.length)
  const inset = new Float32Array(skin.length * 3)
  const contact = new Uint8Array(skin.length)
  for (let i = 0; i < skin.length; i++) {
    const p = skin[i]
    const { face, point, normal } = shell.nearest(p)
    const f = face * 3
    for (let j = f; j < f + 3; j++) {
      const id = weld[index[j]]
      keep[i] |= near[id]
      contact[i] |= edge[id]
    }
    // Dot against the smooth, welded shell normal on both sides of a UV cut.
    // Only the narrow overlap is tucked in, never scale the body or move
    // print coordinates. All distances in this contact calculation are mm.
    const distance = p.dot(normal) - point.dot(normal)
    normal.multiplyScalar(Math.max(0, distance + 1)).toArray(inset, 3 * i)
  }
  const used = new Uint8Array(skin.length)
  const faces: number[] = []
  const tri = body.index
  for (let i = 0; i < tri.length; i += 3) {
    const a = tri[i],
      b = tri[i + 1],
      c = tri[i + 2]
    if (!(keep[a] || keep[b] || keep[c])) continue
    used[a] = used[b] = used[c] = 1
    faces.push(a, b, c)
  }
  const ids = new Uint16Array(used.length)
  let n = 0
  for (let i = 0; i < used.length; i++) if (used[i]) ids[i] = n++
  const positions = new Float32Array(n * 3)
  for (let i = 0; i < used.length; i++) {
    if (!used[i]) continue
    for (let d = 0; d < 3; d++) {
      const k = 3 * i + d
      positions[3 * ids[i] + d] = body.positions[k] - (contact[i] ? inset[k] * 0.001 : 0)
    }
  }
  const remapped = Uint16Array.from(faces, (id) => ids[id])
  return { positions, normals: vertexNormals(positions, remapped), index: remapped }
}

export async function fitMannequin(mesh: MeshData, open: Uint8Array) {
  if (!open.some(Boolean)) return
  const response = await fetch(import.meta.env.BASE_URL + 'mannequin.bin')
  if (!response.ok) throw Error('无法载入人体模型，请重新导入。')
  const fit = await createMannequin(await response.arrayBuffer())
  const body = exposedSkin(mesh, await fit(mesh.identity), open)
  if (!body.index.length) throw Error('无法定位露肤区域。')
  return body
}
