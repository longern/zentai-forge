import { samplerMode, textureSet, textureTransform } from './texture.ts'
import { conformSubdivision } from './subdivision.ts'
import { facePanels } from '../simulation/pattern.ts'
import { matchFaces } from './correspondence.ts'
import type { InkMesh } from '../print/plan.ts'
import type { MeshData } from './mesh.ts'
import type { Mannequin } from './mannequin.ts'
import { Color } from 'three'
import { mannequinColor } from './atlas.ts'
import { fabricCutoff } from './surface.ts'
export const profile = 'ZF-Atlas-6'
const jsonTag = 0x4e4f534a,
  binTag = 0x004e4942,
  gltf = 0x46546c67
const align = (n: number) => (n + 3) & ~3
export const maxFile = 512 * 1024 * 1024
export function writeGLB(mesh: MeshData, image: Uint8Array, mimeType = 'image/png') {
  return texturedMesh(mesh, image, mimeType)
}

function positionAccessor(bufferView: number, positions: Float32Array) {
  const min = [Infinity, Infinity, Infinity],
    max = min.map(() => -Infinity)
  positions.forEach((x, i) => {
    min[i % 3] = Math.min(min[i % 3], x)
    max[i % 3] = Math.max(max[i % 3], x)
  })
  return { bufferView, componentType: 5126, count: positions.length / 3, type: 'VEC3', min, max }
}

export function texturedMesh(
  mesh: Pick<MeshData, 'positions' | 'normals' | 'uv' | 'index'>,
  image: Uint8Array,
  mimeType: string,
  review?: Record<string, unknown>,
  opening?: { body?: Mannequin },
) {
  const { positions, normals, uv, index } = mesh
  const body = opening?.body
  const chunks = [positions, normals, uv, index, image]
  if (body) chunks.push(body.positions, body.normals, body.index)
  let offset = 0
  const bufferViews = chunks.map((a, i) => {
    const view = {
      buffer: 0,
      byteOffset: offset,
      byteLength: a.byteLength,
      target: i === 4 ? undefined : i === 3 || i === 7 ? 34963 : 34962,
    }
    offset += align(a.byteLength)
    return view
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
    scenes: [{ nodes: body ? [0, 1] : [0] }],
    nodes: [
      { mesh: 0, name: review ? '印花试缝成衣' : 'Zentai' },
      ...(body ? [{ mesh: 1, name: '量体人台' }] : []),
    ],
    extras: review,
    meshes: [
      {
        name: review ? 'Sewn print preview' : profile,
        primitives: [
          { attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 }, indices: 3, material: 0 },
        ],
      },
      ...(body
        ? [
            {
              name: 'GNM Body',
              primitives: [{ attributes: { POSITION: 4, NORMAL: 5 }, indices: 6, material: 1 }],
            },
          ]
        : []),
    ],
    materials: [
      {
        name: 'Fabric',
        doubleSided: true,
        alphaMode: opening ? 'MASK' : undefined,
        alphaCutoff: opening ? fabricCutoff : undefined,
        pbrMetallicRoughness: {
          baseColorTexture: { index: 0 },
          metallicFactor: 0,
          roughnessFactor: 0.74,
        },
      },
      ...(body
        ? [
            {
              name: 'Mannequin',
              pbrMetallicRoughness: {
                baseColorFactor: [...new Color(mannequinColor).toArray(), 1],
                metallicFactor: 0,
                roughnessFactor: 0.8,
              },
            },
          ]
        : []),
    ],
    textures: [{ source: 0, sampler: 0 }],
    samplers: [{ wrapS: 33071, wrapT: 33071 }],
    images: [{ bufferView: 4, mimeType }],
    buffers: [{ byteLength: offset }],
    bufferViews,
    accessors: [
      positionAccessor(0, positions),
      { bufferView: 1, componentType: 5126, count: normals.length / 3, type: 'VEC3' },
      { bufferView: 2, componentType: 5126, count: uv.length / 2, type: 'VEC2' },
      { bufferView: 3, componentType: 5123, count: index.length, type: 'SCALAR' },
      ...(body
        ? [
            positionAccessor(5, body.positions),
            { bufferView: 6, componentType: 5126, count: body.normals.length / 3, type: 'VEC3' },
            { bufferView: 7, componentType: 5123, count: body.index.length, type: 'SCALAR' },
          ]
        : []),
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
function verify(mesh: MeshData, pos: Float32Array, idx: Uint32Array) {
  const same =
    idx.length === mesh.index.length &&
    pos.length === mesh.positions.length &&
    idx.every((v, i) => v === mesh.index[i])
  if (same) {
    requireValue(
      pos.every((v, i) => Math.abs(v - mesh.positions[i]) < 1e-5),
      '模型尺寸或形状已改变。请恢复导出时的尺寸，或直接导入原 UV 贴图。',
    )
    return { coverage: undefined, parentOf: undefined, local: undefined }
  }
  const { covered, parentOf, local } = matchFaces(mesh, { positions: pos }, idx)
  return { coverage: covered.includes(0) ? covered : undefined, parentOf, local }
}

// Extracting an atlas is only correct for a single unmodified template UV.
// The actual importer below accepts independent per-material UVs.
export function readGLB(data: ArrayBuffer, mesh: MeshData) {
  const { image, coverage } = readGarment(data, mesh)
  requireValue(!coverage, '模型有缺片，仅支持人台预览。')
  requireValue(image, '该模型不能直接提取标准 UV 贴图。')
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
const integer = (n: number) => Number.isSafeInteger(n) && n >= 0
const supported = new Set(['KHR_texture_transform', 'KHR_materials_unlit', 'EXT_texture_webp'])
const identity = (v: number[] | undefined, expected: number[]) =>
  v == null ||
  (Array.isArray(v) && v.length === expected.length && v.every((a, i) => a === expected[i]))
function documentOf(data: ArrayBuffer, size: number) {
  const dv = new DataView(data)
  const u = (i: number) => dv.getUint32(i, true)
  requireValue(
    data.byteLength >= 28 &&
      size <= maxFile &&
      u(0) === gltf &&
      u(4) === 2 &&
      u(8) === size &&
      u(16) === jsonTag,
    '请选择 glTF 2.0 二进制文件（.glb）。',
  )
  const start = 28 + u(12)
  requireValue(
    start <= data.byteLength &&
      start < 2e6 &&
      u(start - 4) === binTag &&
      u(start - 8) + start === size,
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
      Array.isArray(g.meshes) &&
      g.meshes.length > 0 &&
      Array.isArray(g.nodes) &&
      g.nodes.length > 0 &&
      !g.skins?.length &&
      !g.animations?.length &&
      (!g.extensionsRequired ||
        (Array.isArray(g.extensionsRequired) &&
          g.extensionsRequired.every((k: string) => supported.has(k)))),
    '请使用未压缩的静态 GLB，贴图需嵌入文件。',
  )
  // Exporting separate material slots as separate mesh nodes is common.
  // Read only the active scene. Every referenced node must still be in
  // template space, and every original triangle must be covered just once.
  const roots = g.scenes?.[g.scene ?? 0]?.nodes
  requireValue(!g.scenes || Array.isArray(roots))
  const children = new Set<number>()
  if (!roots) for (const node of g.nodes) for (const i of node.children ?? []) children.add(i)
  const pending: number[] =
    roots?.slice() ??
    g.nodes.map((_: unknown, i: number) => i).filter((i: number) => !children.has(i))
  const visited = new Set<number>(),
    used = new Set<number>()
  const primitives: Record<string, any>[] = []
  for (let j = 0; j < pending.length; j++) {
    const i = pending[j],
      node = g.nodes[i]
    requireValue(integer(i) && node && !visited.has(i))
    visited.add(i)
    requireValue(
      node.skin == null &&
        identity(node.matrix, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]) &&
        identity(node.rotation, [0, 0, 0, 1]) &&
        identity(node.translation, [0, 0, 0]) &&
        identity(node.scale, [1, 1, 1]),
      '检测到骨骼或变换。请按标准模型的尺寸和站姿导出。',
    )
    if (node.children) {
      requireValue(Array.isArray(node.children))
      for (const id of node.children) pending.push(id)
    }
    if (node.mesh == null) continue
    const list = g.meshes[node.mesh]?.primitives
    requireValue(
      integer(node.mesh) && !used.has(node.mesh) && Array.isArray(list) && list.length > 0,
    )
    requireValue(primitives.length + list.length <= 256, '材质分组过多，请合并到 256 组以内。')
    used.add(node.mesh)
    for (const prim of list) primitives.push(prim)
  }
  requireValue(primitives.length > 0)
  function view(id: number) {
    const v = g.bufferViews?.[id]
    requireValue(
      integer(id) &&
        v?.buffer === 0 &&
        integer(v.byteOffset ?? 0) &&
        integer(v.byteLength) &&
        start + (v.byteOffset ?? 0) + v.byteLength <= size,
    )
    return { offset: start + (v.byteOffset ?? 0), size: v.byteLength, stride: v.byteStride }
  }
  return { g, view, primitives }
}
type DocumentData = ReturnType<typeof documentOf>
type Range = ReturnType<DocumentData['view']>
export function readGarment(data: ArrayBuffer, mesh: MeshData) {
  return parse(
    documentOf(data, data.byteLength),
    mesh,
    (_, v) => new DataView(data, v.offset, v.size),
    (v, type) => new Blob([new Uint8Array(data, v.offset, v.size)], { type }),
  )
}

// The texture payload usually dominates a large file. In the browser keep
// these as Blob slices throughout import, instead of copying the entire GLB
// into JS and then duplicating all of its embedded images.
export async function readDesign(file: Blob, mesh: MeshData) {
  requireValue(file.size >= 28 && file.size <= maxFile, 'GLB 为空或超过 512 MiB。')
  const head = new DataView(await file.slice(0, 20).arrayBuffer())
  const end = 28 + head.getUint32(12, true)
  requireValue(end < 2e6 && end <= file.size)
  const doc = documentOf(await file.slice(0, end).arrayBuffer(), file.size)
  const { g, view, primitives } = doc
  const ranges = new Map<number, Range>()
  for (const prim of primitives) {
    const tex = g.materials?.[prim.material]?.pbrMetallicRoughness?.baseColorTexture
    const att = prim.attributes
    for (const id of [
      prim.indices,
      att?.POSITION,
      att?.COLOR_0,
      tex ? att?.[textureSet(tex)] : undefined,
    ]) {
      if (id == null) continue
      const ref = g.accessors?.[id]?.bufferView
      ranges.set(ref, view(ref))
    }
  }
  let bytes = 0
  const blocks = new Map<number, DataView>()
  for (const v of ranges.values()) bytes += v.size
  requireValue(bytes <= 160 * 1024 * 1024, '网格数据过大，请减少细分或移除未使用的顶点。')
  await Promise.all(
    Array.from(ranges, async ([key, v]) => {
      blocks.set(key, new DataView(await file.slice(v.offset, v.offset + v.size).arrayBuffer()))
    }),
  )
  return parse(
    doc,
    mesh,
    (key) => blocks.get(key)!,
    (v, type) => file.slice(v.offset, v.offset + v.size, type),
  )
}

function parse(
  { g, view, primitives }: DocumentData,
  mesh: MeshData,
  access: (id: number, v: Range) => DataView,
  imageBlob: (v: Range, mime: string) => Blob,
) {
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
            ((color || dim === 2) &&
              a.normalized === true &&
              [5121, 5123].includes(a.componentType)),
      '请使用浮点顶点，UV 可使用浮点数或归一化无符号整数。',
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
    const dv = access(a.bufferView, v)
    const result = new Float32Array(a.count * dim)
    for (let i = 0; i < a.count; i++)
      for (let j = 0; j < dim; j++) {
        const off = (a.byteOffset ?? 0) + i * stride + j * bytes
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
  const imageIds = new Map<string, number>()
  const groups: InkMesh['groups'] = []
  const blocks = new Map<number, { pos: Float32Array; offset: number }>()
  const corners: {
    idx: Float32Array
    offset: number
    uv?: Float32Array
    matrix?: number[]
    color?: Float32Array
    dim: number
    factor: number[]
  }[] = []
  let total = 0,
    count = 0,
    identityPaint = true
  for (const prim of primitives) {
    const att = prim.attributes
    requireValue(
      (prim.mode ?? 4) === 4 && !prim.targets && att?.POSITION != null,
      '模型需要包含三角面和顶点位置。',
    )
    const pos = values(att.POSITION, 3)
    if (!blocks.has(att.POSITION)) {
      blocks.set(att.POSITION, { pos, offset: count })
      count += pos.length / 3
      requireValue(count <= mesh.index.length * 16, '模型顶点过多。')
    }
    const idx =
      prim.indices == null
        ? Float32Array.from({ length: pos.length / 3 }, (_, i) => i)
        : values(prim.indices, 1)
    requireValue(
      idx.length % 3 === 0 && idx.every((i) => i < pos.length / 3),
      '三角形顶点索引无效。',
    )
    requireValue(total + idx.length <= mesh.index.length * 16, '模型细分过密。')
    const material = g.materials?.[prim.material]
    requireValue(prim.material == null || (integer(prim.material) && !!material))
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
    let texture: number | undefined,
      uv: Float32Array | undefined,
      matrix: number[] | undefined,
      wrap: number | undefined
    if (tex) {
      const name = textureSet(tex)
      requireValue(att[name] != null, '模型缺少材质引用的 UV 通道 ' + name + '。')
      uv = values(att[name], 2)
      requireValue(pos.length / 3 === uv.length / 2, 'UV 坐标数量与顶点不符。')
      matrix = textureTransform(tex)
      const descriptor = g.textures?.[tex.index]
      requireValue(integer(tex.index) && !!descriptor)
      requireValue(
        descriptor.sampler == null ||
          (integer(descriptor.sampler) && !!g.samplers?.[descriptor.sampler]),
      )
      wrap = samplerMode(g.samplers?.[descriptor.sampler])
      const id = descriptor.extensions?.EXT_texture_webp?.source ?? descriptor.source
      const image = g.images?.[id]
      requireValue(
        integer(id) &&
          image &&
          !image.uri &&
          ['image/png', 'image/jpeg', 'image/webp'].includes(image.mimeType),
        '请在 GLB 内嵌 PNG、JPEG 或 WebP 基础色贴图。',
      )
      const v = view(image.bufferView),
        key = v.offset + '/' + v.size
      texture = imageIds.get(key)
      if (texture === undefined) {
        texture = images.length
        images.push(imageBlob(v, image.mimeType))
        imageIds.set(key, texture)
      }
    }
    if (texture !== 0 || color || !identity(factor, [1, 1, 1, 1])) identityPaint = false
    corners.push({ idx, offset: blocks.get(att.POSITION)!.offset, uv, matrix, color, dim, factor })
    groups.push({ start: total, count: idx.length, texture, wrap })
    total += idx.length
  }
  const pos = blocks.size === 1 ? blocks.values().next().value!.pos : new Float32Array(count * 3)
  if (blocks.size > 1) for (const b of blocks.values()) pos.set(b.pos, b.offset * 3)
  const index = new Uint32Array(total)
  let cursor = 0
  for (const b of corners) for (const i of b.idx) index[cursor++] = b.offset + i
  const { coverage, parentOf, local } = verify(mesh, pos, index)
  const vertices = new Float32Array(total * 6)
  cursor = 0
  for (const b of corners) {
    for (const i of b.idx) {
      const offset = cursor * 6
      // Untextured material geometry lives in the template atlas only for
      // display. Textured corners retain their own material coordinates.
      const base = 3 * (parentOf?.[Math.floor(cursor / 3)] ?? Math.floor(cursor / 3))
      const x = local?.[2 * cursor] ?? Number(cursor % 3 === 1)
      const y = local?.[2 * cursor + 1] ?? Number(cursor % 3 === 2)
      for (let d = 0; d < 2; d++) {
        const standard =
          (1 - x - y) * mesh.uv[2 * mesh.index[base] + d] +
          x * mesh.uv[2 * mesh.index[base + 1] + d] +
          y * mesh.uv[2 * mesh.index[base + 2] + d]
        const v =
          b.uv && b.matrix
            ? b.matrix[3 * d] * b.uv[2 * i] +
              b.matrix[3 * d + 1] * b.uv[2 * i + 1] +
              b.matrix[3 * d + 2]
            : standard
        vertices[offset + d] = v
        requireValue(Number.isFinite(vertices[offset + d]), '贴图坐标无效。')
        if (Math.abs(v - standard) > 1e-6) identityPaint = false
      }
      for (let c = 0; c < 4; c++)
        vertices[offset + 2 + c] = b.factor[c] * (b.color && c < b.dim ? b.color[b.dim * i + c] : 1)
      cursor++
    }
  }
  const labels = facePanels(mesh)
  if (images.length) {
    // Draw the preview on the canonical body, using exactly one parent
    // triangle per template face. A custom UV island never changes its
    // position here. The shader chooses its child / material independently.
    const vertices2 = new Float32Array(mesh.index.length * 6)
    const spans: InkMesh['groups'] = []
    for (let i = 0; i < mesh.index.length; i++) {
      const f = Math.floor(i / 3)
      if (coverage && !coverage[f]) continue
      const addr = mesh.index[i] * 2
      vertices2[i * 6] = mesh.rasterUV[addr]
      vertices2[i * 6 + 1] = mesh.rasterUV[addr + 1]
      vertices2[i * 6 + 2] = Number(i % 3 === 1)
      vertices2[i * 6 + 3] = Number(i % 3 === 2)
      const last = spans.at(-1)
      if (last && last.start + last.count === i) last.count++
      else spans.push({ start: i, count: 1 })
    }
    const preview = { vertices: vertices2, groups: spans, panels: labels }
    const surface = { vertices, parentOf, local, groups }
    return {
      image: identityPaint ? images[0] : undefined,
      coverage,
      paint: { ...preview, raster: preview, images, surface },
    }
  }
  const panels = parentOf ? Uint8Array.from(parentOf, (i) => labels[i]) : labels
  const original = { vertices, groups, panels }
  const paint = parentOf && local ? conformSubdivision(mesh, original, parentOf, local) : original
  const binding = !coverage ? { vertices, parentOf, local } : undefined
  const support = { ...original, vertices: rasterCorners(mesh, vertices, parentOf, local) }
  const raster = parentOf && local ? conformSubdivision(mesh, support, parentOf, local) : support
  return { coverage, binding, paint: { ...paint, images, raster, surface: undefined } }
}
