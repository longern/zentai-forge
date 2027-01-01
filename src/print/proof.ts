import { samplePages, stored } from './transfer/cache.ts'
import { referencePixels } from './transfer/footprint.ts'
import { compareStitches, difference } from './transfer/stitches.ts'
import type { MeshData } from '../engine/mesh.ts'
import type { SurfaceBinding } from '../engine/surface.ts'
import type { Projection } from './transfer/project.ts'
import type { Source, Size, Layout } from './plan.ts'
import regions from '../engine/regions.json' with { type: 'json' }
import tips from '../engine/fingertips.json' with { type: 'json' }
import { facePanels, pattern } from '../simulation/pattern.ts'
import { bands, inspect } from './source.ts'

// Never infer fingers from the colours in the artwork. These marks are
// selected on the skeleton before fitting the two sides of the glove.
const labels = ['拇指', '食指', '中指', '无名指', '小指']
const names = Object.keys(regions)
export function fingerTopology(mesh: MeshData, panels = facePanels(mesh)) {
  const hits = new Map<number, Map<string, number>>()
  for (const pin of tips) hits.set(pin.vertex, new Map())
  for (let i = 0; i < mesh.index.length; i++) {
    const v = mesh.index[i],
      m = hits.get(mesh.weld[v])
    if (m) m.set(names[panels[Math.floor(i / 3)] - 1], mesh.uv[2 * v])
  }
  return tips.map(({ side, vertex, finger, faces }) => {
    const expected = finger ? ['A', 'C'] : ['D']
    const found = hits.get(vertex)!
    const ok =
      found.size === expected.length &&
      expected.every((prefix) => {
        const key = prefix + '-' + side
        const x = found.get(key)
        if (x === undefined || !faces.some((f) => names[panels[f] - 1] === key)) return false
        if (finger < 2) return true
        const prev = tips.find((t) => t.side === side && t.finger === finger - 1)!
        const other = hits.get(prev.vertex)!.get(key)
        return other !== undefined && (side === 'L' ? x < other : x > other)
      })
    return { name: '纸面' + (side === 'L' ? '左' : '右') + ' · ' + labels[finger], ok }
  })
}

export const bary = [
  [1 / 3, 1 / 3],
  [0.2, 0.2],
  [0.6, 0.2],
  [0.2, 0.6],
]
const per = bary.length

// Check where the original fingertips actually landed on the paper,
// independently of their old design UVs. Panel translation cannot change
// the order of the four fingers within the same cut.
export function printedFingers({ probes, panelAt }: Pick<Projection, 'probes' | 'panelAt'>) {
  const marks = tips.map(({ faces }) => {
    const widths = new Map<string, number[]>()
    for (const face of faces)
      for (let k = 0; k < per; k++) {
        const i = per * face + k
        const name = names[panelAt[i] - 1]
        const list = widths.get(name) ?? []
        list.push(probes[2 * i])
        widths.set(name, list)
      }
    const centers = new Map<string, number>()
    for (const [panel, list] of widths) {
      list.sort((a, b) => a - b)
      centers.set(panel, list[list.length >> 1])
    }
    return centers
  })
  return tips.map(({ side, finger }, i) => {
    const expected = finger ? ['A', 'C'] : ['D']
    if (marks[i].size !== expected.length) return false
    return expected.every((prefix) => {
      const key = prefix + '-' + side
      const current = marks[i].get(key)
      if (current === undefined || !Number.isFinite(current)) return false
      if (finger < 2) return true
      const prev = marks[tips.findIndex((t) => t.side === side && t.finger === finger - 1)].get(key)
      return prev !== undefined && (side === 'L' ? current < prev : current > prev)
    })
  })
}
const srgb = (v: number) => (v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055)
const byte = (v: number) => Math.round(Math.max(0, Math.min(v, 1)) * 255)
export function probes(mesh: MeshData) {
  const count = (mesh.index.length / 3) * per
  const coords = new Float64Array(2 * count)
  for (let i = 0; i < count; i++) {
    const [x, y] = bary[i % per]
    const j = 3 * Math.floor(i / per)
    for (let d = 0; d < 2; d++)
      coords[i * 2 + d] =
        (1 - x - y) * mesh.uv[2 * mesh.index[j] + d] +
        x * mesh.uv[2 * mesh.index[j + 1] + d] +
        y * mesh.uv[2 * mesh.index[j + 2] + d]
  }
  return coords
}

// Look up the original linear RGBA in parent barycentric space. This does
// not read the export UVs, display canvas, shader, or post-split print data.
export function originalColors(
  binding: SurfaceBinding,
  count: number,
  evaluate?: (i: number, f: number, c: number, value: number) => number,
) {
  const { vertices, local, parentOf } = binding
  const rgba = new Uint8Array(count * 4)
  const found = new Uint8Array(count)
  for (let f = 0; f < vertices.length / 18; f++) {
    const base = 6 * f
    const x = local?.[base] ?? 0,
      y = local?.[base + 1] ?? 0
    const u = (local?.[base + 2] ?? 1) - x,
      v = (local?.[base + 3] ?? 0) - y
    const r = (local?.[base + 4] ?? 0) - x,
      s = (local?.[base + 5] ?? 1) - y
    const det = u * s - v * r
    if (!det) throw Error('设计含有退化三角面。')
    for (let j = 0; j < per; j++) {
      const i = per * (parentOf?.[f] ?? f) + j
      if (found[i]) continue
      const a = bary[j][0] - x,
        b = bary[j][1] - y
      const m = (a * s - b * r) / det,
        n = (u * b - v * a) / det
      if (Math.min(m, n, 1 - m - n) < -1e-5) continue
      for (let k = 0; k < 4; k++) {
        const o = 18 * f + 2 + k
        const c = (1 - m - n) * vertices[o] + m * vertices[o + 6] + n * vertices[o + 12]
        const result = evaluate ? evaluate(i, f, k, c) : c
        rgba[4 * i + k] = byte(k === 3 ? result : srgb(result))
      }
      found[i] = 1
    }
  }
  if (found.includes(0)) throw Error('原模型未覆盖全部回贴采样点。')
  return rgba
}
export type Proof = ReturnType<typeof compare>
export function compare(
  mesh: MeshData,
  expected: Uint8Array,
  actual: Uint8Array,
  transfer?: Projection,
  points?: Uint8Array,
  stitches?: ReturnType<typeof compareStitches>,
) {
  const panels = facePanels(mesh),
    fingers = fingerTopology(mesh, panels)
  const n = panels.length
  if (expected.length !== 4 * per * n || actual.length !== expected.length)
    throw Error('回贴采样数量不符。')
  const cuts =
    transfer &&
    names.map((name, i) => ({
      name,
      total: 0,
      failed: 0,
      lost: 0,
      stretched: transfer.deformation[i],
    }))
  const counts = new Uint8Array(n)
  const missing = new Uint8Array(n)
  const errors = new Uint8Array(n)
  let worst = 0,
    centerLoss = 0
  const base = pattern(mesh)
  const { area } = base
  const distortion = transfer?.ratio ?? base.distortion
  for (let i = 0; i < n * per; i++) {
    const f = Math.floor(i / per)
    const cut = transfer && cuts![transfer.panelAt[i] - 1]
    if (transfer && !cut) throw Error('无法确定图案所在的裁片。')
    if (cut) cut.total++
    const o = i * 4,
      a = actual[o + 3],
      b = expected[o + 3]
    const err = difference(actual, expected, o)
    worst = Math.max(worst, err)
    if (err > 8) {
      counts[f]++
      if (cut) cut.failed++
      errors[f] = Math.max(errors[f], Math.ceil(err))
    }
    if ((b >= 250 || (points?.[o + 3] ?? 0) >= 250) && a === 0) {
      missing[f]++
      if (cut) cut.lost++
      if (i % per === 0) centerLoss++
    }
  }
  const summarize = (name: string, faces: number[], limit: number) => {
    const total = faces.length * per
    const failed = faces.reduce((sum, i) => sum + counts[i], 0)
    const lost = faces.reduce((sum, i) => sum + missing[i], 0)
    const rate = 1 - failed / total
    const surface = faces.reduce((sum, i) => sum + area[i], 0)
    const stretched =
      faces.reduce(
        (sum, i) => sum + area[i] * (transfer?.total[i] ?? Number(distortion[i] > 2)),
        0,
      ) / surface
    return {
      name,
      total,
      failed,
      lost,
      rate,
      stretched,
      ok: Number.isFinite(rate) && rate >= limit && lost === 0,
    }
  }
  const all = Array.from({ length: n }, (_, f) => f)
  const overall = summarize('整件', all, 0.99)
  const regionsOnDesign = names.map((name, i) =>
    summarize(
      name,
      all.filter((f) => panels[f] === i + 1),
      0.98,
    ),
  )
  const pieces =
    cuts?.map((c) => {
      const rate = c.total ? 1 - c.failed / c.total : 0
      return { ...c, rate, ok: rate >= 0.98 && c.lost === 0 }
    }) ?? regionsOnDesign
  const printed = transfer && printedFingers(transfer)
  const hands = tips.map((tip, i) => {
    const stats = summarize(fingers[i].name, tip.faces, 0.98)
    const paired = fingers[i].ok && (printed?.[i] ?? true)
    return { ...stats, ok: stats.ok && paired, paired }
  })
  return {
    overall,
    registration: transfer?.registration,
    stitches,
    regionsOnDesign,
    pieces,
    hands,
    worst: Math.ceil(worst),
    centerLoss,
    ok:
      (!transfer ||
        (stitches?.ok === true && stitches.total === transfer.stitches.uv.length / 2)) &&
      [overall, ...pieces, ...regionsOnDesign, ...hands].every((m) => m.ok),
    errors,
    distortion,
  }
}

export function overlay(proof: Proof, mode: 'distortion' | 'errors'): SurfaceBinding {
  const vertices = new Float32Array(proof.errors.length * 18)
  for (let f = 0; f < proof.errors.length; f++) {
    const value = mode === 'errors' ? proof.errors[f] > 8 : proof.distortion[f] > 2
    const color = value ? [0.98, 0.09, 0.025, 1] : [0.23, 0.32, 0.43, 1]
    for (let k = 0; k < 3; k++) vertices.set(color, 18 * f + 6 * k + 2)
  }
  return { vertices }
}

type ReadBand = (y: number, height: number, pixels: Uint8Array<ArrayBuffer>) => void | Promise<void>
async function sample(
  source: Source,
  coords: Float64Array,
  progress: (v: number) => void,
  read?: ReadBand,
) {
  const store = stored(source)
  if (store && !read) return samplePages(source, store, coords, progress)
  const n = coords.length / 2
  const pixels = new Uint8Array(n * 4)
  // Bucket probes by scanline in O(points + height). Keep decoding the
  // entire actual exported file, including rows with no probes at all.
  const first = new Int32Array(source.height).fill(-1),
    next = new Int32Array(n),
    column = new Uint32Array(n)
  for (let i = 0; i < n; i++) {
    const x = Math.floor(source.width * coords[2 * i]),
      y = Math.floor(source.height * coords[2 * i + 1])
    if (!(x >= 0 && x < source.width && y >= 0 && y < source.height))
      throw Error('回贴坐标超出版图。')
    column[i] = x
    next[i] = first[y]
    first[y] = i
  }
  let found = 0
  for await (const band of bands(source, 128)) {
    const end = band.y + band.height
    for (let y = band.y; y < end; y++) {
      const offset = (y - band.y) * source.width
      for (let i = first[y]; i >= 0; i = next[i]) {
        const k = 4 * (offset + column[i])
        for (let c = 0; c < 4; c++) pixels[4 * i + c] = band.pixels[k + c]
        found++
      }
    }
    await read?.(band.y, band.height, band.pixels)
    progress(end / source.height)
  }
  if (found !== n) throw Error('回贴采样不完整。')
  return pixels
}
export async function verifyFile(
  file: Blob,
  pack: boolean,
  size: Size,
  source: Source,
  mesh: MeshData,
  binding: SurfaceBinding | undefined,
  progress: (v: number) => void,
  read: ReadBand | undefined,
  { projection: target, outlines }: { projection: Projection; outlines: Layout },
) {
  const output = await inspect(file, pack, outlines)
  if (output.width !== size.width || output.height !== size.height)
    throw Error('导出文件尺寸与设定不符。')
  const paper = new Float64Array(target.probes.length + target.stitches.uv.length)
  paper.set(target.probes)
  paper.set(target.stitches.uv, target.probes.length)
  // For vertex colours the original design has an exact point test.
  // At the seam and on bitmap designs compare whole pixel footprints.
  const refs = await referencePixels(
    mesh,
    source,
    { ...target, probes: binding ? target.stitches.uv : paper },
    size,
    binding ? new Float64Array() : probes(mesh),
    bary,
    sample,
    (v) => progress(v / 2),
    binding,
  )
  const actual = await sample(output, paper, (v) => progress(binding ? v : 0.5 + v / 2), read)
  const end = target.probes.length * 2
  const expected = binding
    ? originalColors(binding, target.probes.length / 2)
    : refs.pixels.subarray(0, end)
  const seamReference = binding ? refs.pixels : refs.pixels.subarray(end)
  const stitches = compareStitches(target.stitches, seamReference, actual.subarray(end))
  return compare(mesh, expected, actual.subarray(0, end), target, refs.points, stitches)
}

// Pair identical UV half-edges including both sides of a folded finger slit.
// Traverse each remaining edge in pixel space, stepping at grid crossings.
// Point sampling the triangle interiors alone would miss a clipped perimeter.
export function* rimPixels({ uv, index }: Pick<MeshData, 'uv' | 'index'>, size: Size) {
  const ids = new Map<string, number>()
  const nodes = Uint32Array.from({ length: uv.length / 2 }, (_, i) => {
    const key = uv[i * 2] + ',' + uv[i * 2 + 1]
    if (!ids.has(key)) ids.set(key, i)
    return ids.get(key)!
  })
  const edges = new Set<number>()
  for (let i = 0; i < index.length; i++) {
    const a = nodes[index[i]],
      b = nodes[index[i % 3 === 2 ? i - 2 : i + 1]]
    if (!edges.delete(b * 65536 + a)) edges.add(a * 65536 + b)
  }
  const { width, height } = size
  for (const e of edges) {
    const i = 2 * Math.floor(e / 65536),
      j = 2 * (e % 65536)
    const x = uv[i] * width,
      y = uv[i + 1] * height,
      u = uv[j] * width,
      v = uv[j + 1] * height
    const dx = u - x,
      dy = v - y
    const sx = Math.sign(dx),
      sy = Math.sign(dy)
    let a = Math.floor(x),
      b = Math.floor(y)
    const endA = Math.floor(u),
      endB = Math.floor(v)
    yield b * width + a
    while (a !== endA || b !== endB) {
      const tx = a === endA ? Infinity : (a + (sx > 0 ? 1 : 0) - x) / dx
      const ty = b === endB ? Infinity : (b + (sy > 0 ? 1 : 0) - y) / dy
      if (tx <= ty) a += sx
      if (ty <= tx) b += sy
      yield b * width + a
    }
  }
}
