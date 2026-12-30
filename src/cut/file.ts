import { panelEdges, uncovered, type Cut } from './mapping.ts'
import type { MeshData } from '../engine/mesh.ts'

const magic = [90, 70, 67, 85, 84] // ZFCUT
export const maxFileSize = 4 * 1024 * 1024
const maxRawSize = 8 * 1024 * 1024
const maxMetaSize = 512 * 1024
const headerSize = 12

function check(value: unknown, msg = '剪裁文件内容有误'): asserts value {
  if (!value) throw Error(msg)
}

function validate(cut: Cut, mesh: MeshData) {
  const { name, width, height, panels, points, body, uv, piece, pairs } = cut
  const text = (s: string, limit = 80) =>
    typeof s === 'string' && s.trim().length > 0 && s.length <= limit
  const id = (s: string) => text(s, 48) && /^[\w.-]+$/.test(s)
  const path = (s: string) => text(s, 65536) && /^M[0-9MCLZ.,\s-]+$/.test(s)
  check(
    text(name) &&
      Number.isFinite(width) &&
      width >= 1 &&
      width <= 1e6 &&
      Number.isFinite(height) &&
      height >= 1 &&
      height <= 1e6,
  )
  check(Array.isArray(panels) && panels.length > 0 && panels.length <= 256)
  const keys = new Set<string>()
  for (const p of panels) {
    check(
      p && id(p.id) && !keys.has(p.id) && text(p.title) && path(p.outline),
      '裁片标识或轮廓无效',
    )
    check(
      Array.isArray(p.at) &&
        p.at.length === 2 &&
        p.at.every((v, i) => Number.isFinite(v) && v >= 0 && v <= (i ? height : width)),
    )
    check(
      (p.candidate === undefined || path(p.candidate)) &&
        (p.detail === undefined || text(p.detail, 1024)) &&
        (p.clue === undefined || text(p.clue, 1024)),
    )
    if (p.traces !== undefined) {
      check(p.traces && typeof p.traces === 'object' && !Array.isArray(p.traces))
      check(
        Object.entries(p.traces).every(
          ([k, d]) => ['visible', 'inferred', 'marks'].includes(k) && path(d),
        ),
        '参考细线无效',
      )
    }
    keys.add(p.id)
  }
  check(
    body.length === mesh.index.length &&
      uv.length === body.length * 2 &&
      piece.length * 3 === body.length,
    '人体拓扑不兼容',
  )
  for (let i = 0; i < body.length; i++)
    check(body[i] === mesh.weld[mesh.index[i]], '人体拓扑不兼容')
  check(
    uv.every((v) => v >= 0 && v <= 1),
    '版图坐标超出范围',
  )
  const used = new Set<number>()
  for (let f = 0; f < piece.length; f++) {
    if (piece[f] === uncovered) {
      for (let k = f * 6; k < f * 6 + 6; k++) check(uv[k] === 0, '未覆盖面必须留空')
      continue
    }
    check(piece[f] < panels.length, '裁片引用无效')
    used.add(piece[f])
    const i = f * 6
    check(
      (uv[i + 2] - uv[i]) * (uv[i + 5] - uv[i + 1]) !==
        (uv[i + 4] - uv[i]) * (uv[i + 3] - uv[i + 1]),
      '版图包含退化的三角形',
    )
  }
  check(used.size === panels.length, '存在没有对应人体表面的裁片')
  const expected = panelEdges(body, piece)
  check(
    pairs.length === expected.length && pairs.every((v, i) => v === expected[i]),
    '跨片边配对不一致',
  )
  check(Array.isArray(points) && points.length <= 2048)
  keys.clear()
  for (const p of points) {
    check(
      p &&
        id(p.id) &&
        !keys.has(p.id) &&
        text(p.label) &&
        Number.isInteger(p.face) &&
        p.face >= 0 &&
        p.face < piece.length &&
        piece[p.face] !== uncovered,
      '关键点引用无效',
    )
    check(
      Array.isArray(p.bary) &&
        p.bary.length === 3 &&
        p.bary.every((v) => Number.isFinite(v) && v >= 0 && v <= 1) &&
        Math.abs(p.bary[0] + p.bary[1] + p.bary[2] - 1) < 1e-8,
      '关键点权重无效',
    )
    keys.add(p.id)
  }
}

// Little endian on disk, including on hosts with another native byte order.
// Only the descriptor is JSON. No scripts, embedded models, URLs or textures.
export async function encodeCut(cut: Cut, mesh: MeshData) {
  validate(cut, mesh)
  const { name, width, height, panels, points, body, uv, piece, pairs } = cut
  const meta = new TextEncoder().encode(JSON.stringify({ name, width, height, panels, points }))
  const n = 16 + meta.length + body.byteLength + uv.byteLength + piece.byteLength + pairs.byteLength
  check(meta.length <= maxMetaSize && n <= maxRawSize, '剪裁数据过大')
  const raw = new Uint8Array(n),
    view = new DataView(raw.buffer)
  view.setUint32(0, meta.length, true)
  view.setUint32(4, piece.length, true)
  view.setUint32(8, pairs.length / 2, true)
  view.setUint32(12, 1, true) // normalized UV, atlas units
  raw.set(meta, 16)
  let at = 16 + meta.length
  for (const v of body) {
    view.setUint16(at, v, true)
    at += 2
  }
  for (const v of uv) {
    view.setFloat32(at, v, true)
    at += 4
  }
  for (const v of piece) {
    view.setUint16(at, v, true)
    at += 2
  }
  for (const v of pairs) {
    view.setUint32(at, v, true)
    at += 4
  }
  const stream = new Blob([raw]).stream().pipeThrough(new CompressionStream('gzip'))
  const gzip = await new Response(stream).arrayBuffer()
  check(gzip.byteLength + headerSize <= maxFileSize, '剪裁文件过大')
  const file = new Uint8Array(headerSize + gzip.byteLength)
  file.set([...magic, 1, 0, 0])
  new DataView(file.buffer).setUint32(8, n, true)
  file.set(new Uint8Array(gzip), headerSize)
  return file
}

export async function decodeCut(file: Blob, mesh: MeshData): Promise<Cut> {
  check(file.size >= headerSize && file.size <= maxFileSize, '剪裁文件长度无效')
  const header = new Uint8Array(await file.slice(0, headerSize).arrayBuffer())
  check(
    magic.every((v, i) => header[i] === v),
    '请选择 .zfcut 剪裁文件',
  )
  check(header[5] === 1 && !header[6] && !header[7], '暂不支持此剪裁版本')
  const n = new DataView(header.buffer).getUint32(8, true)
  check(n >= 16 && n <= maxRawSize, '剪裁数据长度无效')
  const raw = new Uint8Array(n)
  let offset = 0
  const reader = file
    .slice(headerSize)
    .stream()
    .pipeThrough(new DecompressionStream('gzip'))
    .getReader()
  try {
    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      if (offset + value.length > n) {
        await reader.cancel()
        throw Error()
      }
      raw.set(value, offset)
      offset += value.length
    }
    check(offset === n)
  } catch {
    throw Error('剪裁数据损坏或不完整')
  }
  const view = new DataView(raw.buffer)
  const size = view.getUint32(0, true),
    faces = view.getUint32(4, true),
    edges = view.getUint32(8, true)
  check(view.getUint32(12, true) === 1, '未知的版图坐标单位')
  check(faces * 3 === mesh.index.length, '人体拓扑不兼容')
  check(size <= maxMetaSize && n === 16 + size + faces * 32 + edges * 8, '剪裁数据长度无效')
  let at = 16 + size
  let desc: Pick<Cut, 'name' | 'width' | 'height' | 'panels' | 'points'>
  try {
    desc = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(raw.subarray(16, at)))
  } catch {
    throw Error('剪裁描述损坏')
  }
  const u16 = () => {
    at += 2
    return view.getUint16(at - 2, true)
  }
  const body = Uint16Array.from({ length: faces * 3 }, u16)
  const uv = Float32Array.from({ length: faces * 6 }, () => {
    at += 4
    return view.getFloat32(at - 4, true)
  })
  const piece = Uint16Array.from({ length: faces }, u16)
  const pairs = Uint32Array.from({ length: edges * 2 }, () => {
    at += 4
    return view.getUint32(at - 4, true)
  })
  const cut = { ...desc, body, uv, piece, pairs }
  validate(cut, mesh)
  return cut
}
