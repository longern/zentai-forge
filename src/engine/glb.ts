import { conformSubdivision } from './subdivision.ts'
import { facePanels } from '../simulation/pattern.ts'
import { matchFaces } from './correspondence.ts'
import type { InkMesh } from '../print/plan.ts'
import type { MeshData } from './mesh.ts'
export const profile = 'ZF-Atlas-6'
const jsonTag = 0x4e4f534a,
  binTag = 0x004e4942,
  gltf = 0x46546c67
const align = (n: number) => (n + 3) & ~3
export const maxFile = 48 * 1024 * 1024
export function writeGLB(mesh: MeshData, image: Uint8Array, mimeType = 'image/png') {
  return texturedMesh(mesh, image, mimeType)
}

export function texturedMesh(
  mesh: Pick<MeshData, 'positions' | 'normals' | 'uv' | 'index'>,
  image: Uint8Array,
  mimeType: string,
  review?: Record<string, unknown>,
) {
  const { positions, normals, uv, index } = mesh
  const chunks = [positions, normals, uv, index, image]
  let offset = 0
  const bufferViews = chunks.map((a, i) => {
    const view = {
      buffer: 0,
      byteOffset: offset,
      byteLength: a.byteLength,
      target: i < 3 ? 34962 : i === 3 ? 34963 : undefined,
    }
    offset += align(a.byteLength)
    return view
  })
  const min = [Infinity, Infinity, Infinity],
    max = min.map(() => -Infinity)
  positions.forEach((x, i) => {
    min[i % 3] = Math.min(min[i % 3], x)
    max[i % 3] = Math.max(max[i % 3], x)
  })
  const meta = {
    asset: {
      version: '2.0',
      generator: 'Zentai Forge',
      copyright:
        'Derived from Google GNM Body v4.0 (Apache-2.0), modified garment mesh and UV by Zentai Forge',
      extras: {
        profile: review ? undefined : profile,
        stance: 'standing-v1',
        license: 'https://www.apache.org/licenses/LICENSE-2.0',
      },
    },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0, name: review ? '印花试缝成衣' : 'Zentai' }],
    extras: review,
    meshes: [
      {
        name: review ? 'Sewn print preview' : profile,
        primitives: [
          { attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 }, indices: 3, material: 0 },
        ],
      },
    ],
    materials: [
      {
        name: 'Fabric',
        doubleSided: true,
        pbrMetallicRoughness: {
          baseColorTexture: { index: 0 },
          metallicFactor: 0,
          roughnessFactor: 0.74,
        },
      },
    ],
    textures: [{ source: 0, sampler: 0 }],
    samplers: [{ wrapS: 33071, wrapT: 33071 }],
    images: [{ bufferView: 4, mimeType }],
    buffers: [{ byteLength: offset }],
    bufferViews,
    accessors: [
      { bufferView: 0, componentType: 5126, count: positions.length / 3, type: 'VEC3', min, max },
      { bufferView: 1, componentType: 5126, count: normals.length / 3, type: 'VEC3' },
      { bufferView: 2, componentType: 5126, count: uv.length / 2, type: 'VEC2' },
      { bufferView: 3, componentType: 5123, count: index.length, type: 'SCALAR' },
    ],
  }
  return encodeGLB(meta, chunks)
}

export function encodeGLB(
  meta: { buffers: { byteLength: number }[]; bufferViews: { byteOffset: number }[] },
  chunks: ArrayBufferView[],
) {
  const { bufferViews } = meta
  const offset = meta.buffers[0].byteLength
  const json = new TextEncoder().encode(JSON.stringify(meta))
  const start = 28 + align(json.length)
  const buffer = new ArrayBuffer(start + offset),
    out = new Uint8Array(buffer),
    d = new DataView(buffer)
  ;[gltf, 2, buffer.byteLength, align(json.length), jsonTag].forEach((v, i) =>
    d.setUint32(4 * i, v, true),
  )
  out.fill(32, 20, start - 8)
  out.set(json, 20)
  d.setUint32(start - 8, offset, true)
  d.setUint32(start - 4, binTag, true)
  chunks.forEach((c, i) =>
    out.set(
      new Uint8Array(c.buffer, c.byteOffset, c.byteLength),
      start + bufferViews[i].byteOffset,
    ),
  )
  return buffer
}
function requireValue(ok: unknown, msg = 'GLB 文件结构不完整，请重新导出。'): asserts ok {
  if (!ok) throw new Error(msg)
}
// Compare every textured triangle, also allowing exporters that reorder vertices.
function verify(mesh: MeshData, pos: Float32Array, uv: Float32Array, idx: Uint32Array) {
  const same =
    idx.length === mesh.index.length &&
    pos.length === mesh.positions.length &&
    idx.every((v, i) => v === mesh.index[i])
  if (same && uv.every((v, i) => Math.abs(v - mesh.uv[i]) < 1e-6)) {
    requireValue(
      pos.every((v, i) => Math.abs(v - mesh.positions[i]) < 1e-5),
      '模型尺寸或形状已改变。请恢复导出时的尺寸，或直接导入原 UV 贴图。',
    )
    return { coverage: undefined, parentOf: undefined, local: undefined }
  }
  const { covered, parentOf, local } = matchFaces(mesh, { positions: pos, uv }, idx)
  return { coverage: covered.includes(0) ? covered : undefined, parentOf, local }
}

export function readGLB(data: ArrayBuffer, mesh: MeshData) {
  const { image, coverage } = readGarment(data, mesh)
  requireValue(!coverage, '模型有缺片，仅支持人台预览。')
  requireValue(image, '材质或顶点色需要按 UV 渲染。')
  return image
}
// The file's UVs address surface texels. For MSAA only, project the same
// triangle corners onto the slightly wider support of the curved cut.
// Shared UV knots get the exact same Float32 raster position, even if
// independently rounded barycentric coordinates were recovered on each side.
function rasterCorners(
  mesh: MeshData,
  vertices: Float32Array,
  parents?: Uint32Array,
  local?: Float32Array,
) {
  const out = vertices.slice()
  const { index, uv, rasterUV } = mesh
  const first = new Map<number, number>()
  const bits = new Uint32Array(vertices.buffer, vertices.byteOffset, vertices.length)
  const addresses = new Map<number, Map<number, number>>()
  for (let i = 0; i < vertices.length / 6; i++) {
    const offset = 6 * i
    if (!parents || !local) {
      out[offset] = rasterUV[2 * index[i]]
      out[offset + 1] = rasterUV[2 * index[i] + 1]
      continue
    }
    const u = bits[offset],
      v = bits[offset + 1]
    const found = first.get(u)
    if (found !== undefined) {
      const pos = bits[found + 1] === v ? found : addresses.get(u)?.get(v)
      if (pos !== undefined) {
        out[offset] = out[pos]
        out[offset + 1] = out[pos + 1]
        continue
      }
      if (!addresses.has(u)) addresses.set(u, new Map())
      addresses.get(u)!.set(v, offset)
    } else first.set(u, offset)
    const parent = parents[Math.floor(i / 3)] * 3
    const x = local[2 * i],
      y = local[2 * i + 1]
    for (let d = 0; d < 2; d++) {
      const a = 2 * index[parent] + d,
        b = 2 * index[parent + 1] + d,
        c = 2 * index[parent + 2] + d
      out[offset + d] +=
        (1 - x - y) * (rasterUV[a] - uv[a]) + x * (rasterUV[b] - uv[b]) + y * (rasterUV[c] - uv[c])
    }
  }
  return out
}
export function readGarment(data: ArrayBuffer, mesh: MeshData) {
  const dv = new DataView(data)
  const u = (i: number) => dv.getUint32(i, true)
  requireValue(
    data.byteLength >= 28 &&
      data.byteLength <= maxFile &&
      u(0) === gltf &&
      u(4) === 2 &&
      u(8) === data.byteLength &&
      u(16) === jsonTag,
    '请选择 glTF 2.0 二进制文件（.glb）。',
  )
  const start = 28 + u(12)
  requireValue(
    start <= data.byteLength &&
      start < 2e6 &&
      u(start - 4) === binTag &&
      u(start - 8) + start === data.byteLength,
  )
  let g: Record<string, any>
  try {
    g = JSON.parse(new TextDecoder().decode(new Uint8Array(data, 20, u(12))))
  } catch {
    throw Error('无法读取模型数据。')
  }
  requireValue(
    g?.asset?.version === '2.0' &&
      g.buffers?.length === 1 &&
      !g.buffers[0].uri &&
      g.meshes?.length === 1 &&
      Array.isArray(g.meshes[0].primitives) &&
      g.meshes[0].primitives.length > 0 &&
      g.meshes[0].primitives.length <= 256 &&
      !g.extensionsRequired?.length,
    '仅支持保留原 UV 的单网格、未压缩 GLB。',
  )
  const node = g.nodes?.find((n: { mesh: number }) => n.mesh === 0)
  const identity = (v: number[] | undefined, expected: number[]) =>
    v == null ||
    (Array.isArray(v) && v.length === expected.length && v.every((a, i) => a === expected[i]))
  requireValue(
    node &&
      node.skin == null &&
      !g.skins?.length &&
      !g.animations?.length &&
      g.nodes.length === 1 &&
      identity(node.matrix, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]) &&
      identity(node.rotation, [0, 0, 0, 1]) &&
      identity(node.translation, [0, 0, 0]) &&
      identity(node.scale, [1, 1, 1]),
    '检测到骨骼或变换。请导出未变形的单网格 GLB。',
  )
  const integer = (n: number) => Number.isSafeInteger(n) && n >= 0
  function view(id: number) {
    const v = g.bufferViews?.[id]
    requireValue(
      v?.buffer === 0 &&
        integer(v.byteOffset ?? 0) &&
        integer(v.byteLength) &&
        start + (v.byteOffset ?? 0) + v.byteLength <= data.byteLength,
    )
    return { offset: start + (v.byteOffset ?? 0), size: v.byteLength, stride: v.byteStride }
  }
  const cache = new Map<string, Float32Array>()
  let decoded = 0
  function values(id: number, dim: number, color = false) {
    requireValue(integer(id))
    const key = [id, dim, color].join('/')
    const cached = cache.get(key)
    if (cached) return cached
    const a = g.accessors?.[id],
      idx = dim === 1
    requireValue(
      a &&
        integer(a.count) &&
        !a.sparse &&
        a.count > 0 &&
        a.count <= mesh.index.length * 16 &&
        integer(a.byteOffset ?? 0) &&
        a.type === (idx ? 'SCALAR' : 'VEC' + dim),
    )
    requireValue(
      idx
        ? [5121, 5123, 5125].includes(a.componentType) && !a.normalized
        : (a.componentType === 5126 && !a.normalized) ||
            (color && a.normalized === true && [5121, 5123].includes(a.componentType)),
      '请使用未量化的顶点和 UV。',
    )
    const bytes = a.componentType === 5123 ? 2 : a.componentType === 5121 ? 1 : 4
    const v = view(a.bufferView),
      stride = v.stride ?? dim * bytes
    requireValue(
      integer(stride) &&
        stride >= bytes * dim &&
        (a.byteOffset ?? 0) + (a.count - 1) * stride + bytes * dim <= v.size,
    )
    decoded += a.count * dim
    requireValue(decoded <= mesh.index.length * 16 * 12, '模型数据过大。')
    const result = new Float32Array(a.count * dim)
    for (let i = 0; i < a.count; i++)
      for (let j = 0; j < dim; j++) {
        const off = v.offset + (a.byteOffset ?? 0) + i * stride + j * bytes
        const x =
          a.componentType === 5126
            ? dv.getFloat32(off, true)
            : bytes === 1
              ? dv.getUint8(off)
              : bytes === 2
                ? dv.getUint16(off, true)
                : dv.getUint32(off, true)
        const value = a.normalized ? x / (bytes === 1 ? 255 : 65535) : x
        requireValue(Number.isFinite(value) && (!color || (value >= 0 && value <= 1)))
        result[i * dim + j] = value
      }
    cache.set(key, result)
    return result
  }
  // Combine the primitives before checking coverage. Primitives often
  // share accessors and divide a single shell into different materials.
  const images: Blob[] = []
  const imageIds = new Map<number, number>()
  const groups: InkMesh['groups'] = []
  const blocks = new Map<string, { pos: Float32Array; uv: Float32Array; offset: number }>()
  const corners: {
    idx: Float32Array
    offset: number
    uv: Float32Array
    color?: Float32Array
    dim: number
    factor: number[]
  }[] = []
  let total = 0,
    count = 0,
    identityPaint = true
  for (const prim of g.meshes[0].primitives) {
    const att = prim.attributes
    requireValue(
      (prim.mode ?? 4) === 4 && !prim.targets && att?.TEXCOORD_0 != null,
      '模型缺少标准 UV 坐标或已改变拓扑。',
    )
    const pos = values(att.POSITION, 3),
      uv = values(att.TEXCOORD_0, 2)
    const key = att.POSITION + '/' + att.TEXCOORD_0
    if (!blocks.has(key)) {
      blocks.set(key, { pos, uv, offset: count })
      count += pos.length / 3
      requireValue(count <= mesh.index.length * 16, '模型顶点过多。')
    }
    const idx =
      prim.indices == null
        ? Float32Array.from({ length: pos.length / 3 }, (_, i) => i)
        : values(prim.indices, 1)
    requireValue(
      pos.length / 3 === uv.length / 2 &&
        idx.length % 3 === 0 &&
        idx.every((i) => i < pos.length / 3),
      '三角形数量或顶点索引已更改。请勿重新建模。',
    )
    requireValue(total + idx.length <= mesh.index.length * 16, '模型细分过密。')
    const material = g.materials?.[prim.material]
    requireValue(prim.material == null || !!material)
    requireValue(
      !material?.extensions?.KHR_materials_pbrSpecularGlossiness,
      '请使用标准基础色材质。',
    )
    const pbr = material?.pbrMetallicRoughness
    const tex = pbr?.baseColorTexture
    const factor = pbr?.baseColorFactor ?? [1, 1, 1, 1]
    requireValue(
      Array.isArray(factor) &&
        factor.length === 4 &&
        factor.every((v) => Number.isFinite(v) && v >= 0 && v <= 1),
      '材质基础色无效。',
    )
    const dim = g.accessors?.[att.COLOR_0]?.type === 'VEC4' ? 4 : 3
    const color = att.COLOR_0 == null ? undefined : values(att.COLOR_0, dim, true)
    requireValue(!color || color.length === dim * (pos.length / 3), '顶点色数量不匹配。')
    let texture: number | undefined
    if (tex) {
      requireValue(
        !tex.extensions?.KHR_texture_transform && !(tex.texCoord ?? 0),
        '请保留原 UV，不要使用纹理变换。',
      )
      const image = g.images?.[g.textures?.[tex.index]?.source]
      requireValue(
        image && !image.uri && ['image/png', 'image/jpeg'].includes(image.mimeType),
        '需要内嵌 PNG 或 JPEG 基础色贴图。',
      )
      texture = imageIds.get(image.bufferView)
      if (texture === undefined) {
        const { offset, size } = view(image.bufferView)
        texture = images.length
        imageIds.set(image.bufferView, texture)
        images.push(new Blob([data.slice(offset, offset + size)], { type: image.mimeType }))
      }
    }
    if (texture !== 0 || color || !identity(factor, [1, 1, 1, 1])) identityPaint = false
    corners.push({ idx, offset: blocks.get(key)!.offset, uv, color, dim, factor })
    groups.push({ start: total, count: idx.length, texture })
    total += idx.length
  }
  const pos = new Float32Array(count * 3),
    uv = new Float32Array(count * 2)
  for (const b of blocks.values()) {
    pos.set(b.pos, b.offset * 3)
    uv.set(b.uv, b.offset * 2)
  }
  const index = new Uint32Array(total)
  let cursor = 0
  for (const b of corners) for (const i of b.idx) index[cursor++] = b.offset + i
  const { coverage, parentOf, local } = verify(mesh, pos, uv, index)
  // A shared bitmap on unchanged UVs already is the full atlas. Preserve
  // every native texel (including artwork outside the mesh triangles).
  if (identityPaint) return { image: images[0], coverage }
  const vertices = new Float32Array(total * 6)
  cursor = 0
  for (const b of corners)
    for (const i of b.idx) {
      vertices[cursor++] = b.uv[2 * i]
      vertices[cursor++] = b.uv[2 * i + 1]
      for (let c = 0; c < 4; c++)
        vertices[cursor++] = b.factor[c] * (b.color && c < b.dim ? b.color[b.dim * i + c] : 1)
    }
  const labels = facePanels(mesh)
  const panels = parentOf ? Uint8Array.from(parentOf, (i) => labels[i]) : labels
  const original = { vertices, groups, panels }
  const paint = parentOf && local ? conformSubdivision(mesh, original, parentOf, local) : original
  // Display vertex colours on their original 3D faces, so filtering a
  // downscaled atlas cannot mix in the backdrop at UV boundaries.
  const binding = !images.length && !coverage ? { vertices, parentOf, local } : undefined
  const support = { ...original, vertices: rasterCorners(mesh, vertices, parentOf, local) }
  const raster = parentOf && local ? conformSubdivision(mesh, support, parentOf, local) : support
  const surface = images.length ? { vertices, parentOf, local, groups } : undefined
  return { coverage, binding, paint: { ...paint, images, raster, surface } }
}
