import { gunzipSync } from 'fflate'
import { Vector3 } from 'three'
import type { Pattern } from '../pattern.ts'
import { type Indices } from './surface.ts'

type Run = { key: string; count: number }
type Header = {
  id: string
  paperNodes: number
  sewnNodes: number
  faces: number
  runs: Run[]
  panels: string[]
  mmPerPixel: number
  topology: number
  balancedBits?: 64
}
export type Seam = { key: string; points: Uint16Array }
export type Block = Omit<Header, 'runs'> & {
  raw: Float32Array
  graded: Float32Array
  balanced: Float32Array | Float64Array
  offset: Float32Array
  attachment: Float32Array
  triangles: Uint16Array
  weld: Uint16Array
  sewn: Uint16Array
  panel: Uint8Array
  seams: Seam[]
  // A mesh-resolution study can specify the unsolved parent block.
  refinement?: { coarse: Block; paperEdges: Uint16Array }
}

function check(ok: unknown, why = '纸样数据损坏'): asserts ok {
  if (!ok) throw Error(why)
}

export function bodyTopology(t: Indices) {
  let h = 2166136261
  for (const x of t) h = Math.imul(h ^ x, 16777619)
  return h >>> 0
}

export function decodeBlock(compressed: Uint8Array): Block {
  const data = gunzipSync(compressed)
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength)
  const decoder = new TextDecoder()
  check(decoder.decode(data.subarray(0, 8)) === 'ZFSEW2  ')
  let at = 12 + view.getUint32(8, true)
  check(at < data.length && at % 4 === 0)
  const { runs, ...h }: Header = JSON.parse(decoder.decode(data.subarray(12, at)))
  const { paperNodes: u, sewnNodes: v, faces: f } = h
  // Only the two vertex index spaces are uint16. The JSON face count is
  // larger on a uniformly subdivided shell. It is fixed by 3F=2E and
  // V-E+F=2, both rechecked against the actual incidences below.
  check([u, v].every((x) => Number.isInteger(x) && x > 0 && x <= 65535))
  check(f > 0 && f === 2 * v - 4)
  check(h.mmPerPixel > 0 && h.mmPerPixel < 100 && h.panels.length > 0 && h.panels.length < 256)
  const take = (size: number) => {
    const a = at
    at += size
    check(at <= data.length)
    return data.buffer.slice(data.byteOffset + a, data.byteOffset + at)
  }
  const floats = (n: number) => {
    const x = new Float32Array(take(n * 4))
    check(x.every(Number.isFinite))
    return x
  }
  const ints = (n: number, max: number) => {
    const x = new Uint16Array(take(2 * n))
    check(x.every((v) => v < max))
    return x
  }
  // A refined rest mesh keeps exact dyadic midpoints. Rounding a point
  // in sheet space can change strain on a short edge far from the origin.
  check(h.balancedBits === undefined || h.balancedBits === 64)
  const raw = floats(2 * u),
    graded = floats(2 * u),
    balanced = h.balancedBits === 64 ? new Float64Array(take(u * 16)) : floats(2 * u),
    offset = floats(3 * v),
    attachment = floats(3 * v)
  if (h.balancedBits === 64) check(balanced.every(Number.isFinite))
  const triangles = ints(3 * f, u),
    weld = ints(u, v),
    sewn = Uint16Array.from(triangles, (i) => weld[i])
  const seams = runs.map(({ key, count }) => {
    check(Number.isInteger(count) && count >= 2 && count <= u)
    return { key, points: ints(count * 2, u) }
  })
  const panel = new Uint8Array(take(f))
  check(panel.every((i) => i < h.panels.length) && at === data.length)
  const block = {
    ...h,
    raw,
    graded,
    balanced,
    offset,
    attachment,
    triangles,
    weld,
    sewn,
    panel,
    seams,
  }
  auditTopology(block)
  return block
}

// Check directed boundary consumption before welding. A repeated seam, a
// flipped pair, a pinched vertex or two shells touching at a point must fail.
export function auditTopology(b: Block) {
  const { paperNodes: u, sewnNodes: v, triangles: t, weld, sewn, seams } = b
  check(new Set(seams.map((s) => s.key)).size === seams.length, '缝线标识重复使用')
  check(new Set(b.panels).size === b.panels.length, '裁片标识重复')
  const edges = new Set<number>()
  const fans = Array.from({ length: v }, () => new Map<number, number>())
  const assigned = new Int32Array(u).fill(-1)
  for (let j = 0; j < t.length; j++) {
    const k = j % 3 === 2 ? j - 2 : j + 1,
      l = k % 3 === 2 ? k - 2 : k + 1
    const i = t[j],
      n = t[k],
      edge = i * u + n
    check(i !== n && !edges.has(edge), '纸样存在重复边')
    const panel = b.panel[Math.floor(j / 3)]
    check(assigned[i] === -1 || assigned[i] === panel, '不同裁片共享了纸面节点')
    assigned[i] = panel
    edges.add(edge)
    const a = sewn[j],
      c = sewn[k],
      d = sewn[l]
    check(a === weld[i], '缝合索引与纸样节点不符')
    check(a !== c && !fans[a].has(c), '缝合后出现重边或缩边')
    fans[a].set(c, d)
  }
  const rim = new Set<number>()
  for (const e of edges) if (!edges.has((e % u) * u + Math.floor(e / u))) rim.add(e)
  const total = rim.size
  const loops = b.panels.map(() => new Map<number, number>())
  for (const e of rim) {
    const a = Math.floor(e / u),
      loop = loops[assigned[a]]
    check(!loop.has(a), '纸样边界分叉')
    loop.set(a, e % u)
  }
  for (const loop of loops) {
    const start = loop.keys().next().value
    check(start !== undefined, '裁片没有轮廓')
    let i = start
    do {
      const j = loop.get(i)
      check(j !== undefined, '纸样轮廓有缺口')
      loop.delete(i)
      i = j
    } while (i !== start)
    check(!loop.size, '裁片存在多个独立轮廓')
  }
  const consume = (a: number, c: number) => {
    if (rim.delete(a * u + c)) return 1
    check(rim.delete(c * u + a), '缝边被重复使用或未沿纸样边界行走')
    return -1
  }
  for (const { points: q } of seams) {
    for (let i = 0; i < q.length; i += 2) {
      check(weld[q[i]] === weld[q[i + 1]], '两侧缝点没有对应')
      if (i) check(consume(q[i - 2], q[i]) !== consume(q[i - 1], q[i + 1]), '两侧缝向不一致')
    }
  }
  check(!rim.size, '存在未接合的纸样边')
  check(!assigned.includes(-1), '纸样有游离点')
  const visited = new Set<number>([0])
  for (const i of visited) for (const j of fans[i].keys()) visited.add(j)
  check(visited.size === v, '缝合后有独立的壳体')
  for (const map of fans) {
    const start = map.keys().next().value
    check(start !== undefined, '存在游离点')
    let j = start
    for (let k = 0; k < map.size; k++) {
      const next = map.get(j)
      check(next !== undefined && (next !== start || k === map.size - 1), '点周围没有形成唯一闭环')
      j = next
    }
    check(j === start, '缝合壳体有裂口')
  }
  check(v - sewn.length / 2 + sewn.length / 3 === 2, '缝合壳体存在多余孔洞')
  return { paperEdges: total, joinedEdges: total / 2, euler: 2 }
}

export function attach(block: Block, p: Pattern) {
  check(block.topology === bodyTopology(p.triangles), '人体拓扑与试缝模板不一致')
  const { attachment: a, offset } = block
  return Array.from({ length: block.sewnNodes }, (_, i) => {
    const j = i * 3,
      b = a[j + 1],
      c = a[j + 2],
      weights = [1 - b - c, b, c]
    check(
      Number.isInteger(a[j]) &&
        a[j] >= 0 &&
        a[j] * 3 < p.triangles.length &&
        weights.every((v) => v >= -1e-6),
    )
    const position = new Vector3().fromArray(offset, j)
    for (let k = 0; k < 3; k++) {
      const idx = p.triangles[a[j] * 3 + k]
      position.addScaledVector(new Vector3().fromArray(p.body, 3 * idx), 1000 * weights[k])
    }
    return position
  })
}

let cached: Block | undefined
export async function loadBlock(signal: AbortSignal) {
  if (cached) return cached
  const response = await fetch(import.meta.env.BASE_URL + 'cuts/ZF-Atlas-6.zfsew', {
    signal,
    cache: 'no-cache',
  })
  if (!response.ok) throw Error('无法载入试缝模板')
  const block = decodeBlock(new Uint8Array(await response.arrayBuffer()))
  signal.throwIfAborted()
  return (cached = block)
}
