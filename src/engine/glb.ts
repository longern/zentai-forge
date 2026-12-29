import type { MeshData } from './mesh.ts'
export const profile = 'ZF-Atlas-3'
const jsonTag = 0x4e4f534a,
  binTag = 0x004e4942,
  gltf = 0x46546c67
const align = (n: number) => (n + 3) & ~3
export const maxFile = 48 * 1024 * 1024
export function writeGLB(mesh: MeshData, image: Uint8Array, mimeType = 'image/png') {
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
      extras: { profile, stance: 'standing-v1', license: 'https://www.apache.org/licenses/LICENSE-2.0' },
    },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0, name: 'Zentai' }],
    meshes: [
      {
        name: profile,
        primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 }, indices: 3, material: 0 }],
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
    out.set(new Uint8Array(c.buffer, c.byteOffset, c.byteLength), start + bufferViews[i].byteOffset),
  )
  return buffer
}
function requireValue(ok: unknown, msg = 'GLB 文件结构不完整，请重新导出。'): asserts ok {
  if (!ok) throw new Error(msg)
}
// Compare every textured triangle, also allowing exporters that reorder vertices.
function verify(mesh: MeshData, pos: Float32Array, uv: Float32Array, idx: Uint32Array) {
  const key = (p: Float32Array, u: Float32Array, i: number) =>
    [p[i * 3], p[i * 3 + 1], p[i * 3 + 2], u[i * 2], u[i * 2 + 1]]
      .map((x) => Math.round(x * 1e5))
      .join(',')
  const same = idx.every((v, i) => v === mesh.index[i]) && pos.length === mesh.positions.length
  if (same && uv.every((v, i) => Math.abs(v - mesh.uv[i]) < 1e-6)) {
    requireValue(
      pos.every((v, i) => Math.abs(v - mesh.positions[i]) < 1e-5),
      '模型尺寸或形状已改变。请恢复导出时的尺寸，或直接导入原 UV 贴图。',
    )
    return
  }
  const signatures = (p: Float32Array, u: Float32Array, indices: Uint16Array | Uint32Array) => {
    const list = Array.from({ length: p.length / 3 }, (_, i) => key(p, u, i))
    const result: string[] = []
    for (let i = 0; i < indices.length; i += 3)
      result.push([list[indices[i]], list[indices[i + 1]], list[indices[i + 2]]].sort().join('/'))
    return result.sort()
  }
  const a = signatures(mesh.positions, mesh.uv, mesh.index),
    b = signatures(pos, uv, idx)
  requireValue(
    a.every((v, i) => v === b[i]),
    '网格或 UV 与当前模型不匹配。请保留原模型的尺寸和 UV，仅修改颜色贴图。',
  )
}
export function readGLB(data: ArrayBuffer, mesh: MeshData) {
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
      g.meshes[0].primitives?.length === 1 &&
      !g.extensionsRequired?.length,
    '仅支持保留原网格的单材质、未压缩 GLB。',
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
  const prim = g.meshes[0].primitives[0]
  requireValue(
    (prim.mode ?? 4) === 4 && !prim.targets && prim.attributes?.TEXCOORD_0 != null,
    '模型缺少标准 UV 坐标或已改变拓扑。',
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
  function values(id: number, dim: number) {
    const a = g.accessors?.[id],
      idx = dim === 1
    requireValue(
      a &&
        integer(a.count) &&
        !a.sparse &&
        a.count > 0 &&
        a.count <= mesh.index.length &&
        integer(a.byteOffset ?? 0) &&
        a.type === (idx ? 'SCALAR' : 'VEC' + dim),
    )
    requireValue(
      idx ? [5121, 5123, 5125].includes(a.componentType) : a.componentType === 5126,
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
    const result = new Float32Array(a.count * dim)
    for (let i = 0; i < a.count; i++)
      for (let j = 0; j < dim; j++) {
        const off = v.offset + (a.byteOffset ?? 0) + i * stride + j * bytes
        const x = !idx
          ? dv.getFloat32(off, true)
          : bytes === 1
            ? dv.getUint8(off)
            : bytes === 2
              ? dv.getUint16(off, true)
              : dv.getUint32(off, true)
        requireValue(Number.isFinite(x))
        result[i * dim + j] = x
      }
    return result
  }
  const pos = values(prim.attributes.POSITION, 3),
    uv = values(prim.attributes.TEXCOORD_0, 2)
  const idx =
    prim.indices == null
      ? Uint32Array.from({ length: pos.length / 3 }, (_, i) => i)
      : new Uint32Array(values(prim.indices, 1))
  requireValue(
    pos.length / 3 === uv.length / 2 &&
      idx.length === mesh.index.length &&
      idx.every((i) => i < pos.length / 3),
    '三角形数量或顶点索引已更改。请勿重新建模。',
  )
  verify(mesh, pos, uv, idx)
  const mat = g.materials?.[prim.material]?.pbrMetallicRoughness,
    tex = mat?.baseColorTexture
  const image = g.images?.[g.textures?.[tex?.index]?.source]
  requireValue(
    image && !image.uri && ['image/png', 'image/jpeg'].includes(image.mimeType),
    '需要内嵌 PNG 或 JPEG 基础色贴图。',
  )
  requireValue(
    !tex.extensions?.KHR_texture_transform &&
      !(tex.texCoord ?? 0) &&
      identity(mat.baseColorFactor, [1, 1, 1, 1]),
    '请将纹理变换和材质颜色烘焙进基础色贴图。',
  )
  const { offset, size } = view(image.bufferView)
  return new Blob([data.slice(offset, offset + size)], { type: image.mimeType })
}
