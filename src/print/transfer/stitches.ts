import type { Block } from '../../simulation/sewn/template.ts'
import type { Blank } from './template.ts'

// The same sewn arc has two independent addresses on the sheet. Sample
// both at equal fractions of each stitch, even when one lip has more ease.
export function stitchSamples(
  { weld, seams }: Pick<Block, 'weld' | 'seams'>,
  { net, settled }: Pick<Blank, 'net' | 'settled'>,
) {
  const sites: number[] = []
  const groups = seams.map(({ key, points }) => {
    const start = sites.length / 2
    for (let i = 2; i < points.length; i += 2) {
      const a = 4 * weld[points[i - 2]],
        b = 4 * weld[points[i]]
      const mm = Math.hypot(
        settled[a] - settled[b],
        settled[a + 1] - settled[b + 1],
        settled[a + 2] - settled[b + 2],
      )
      if (!(mm > 0 && Number.isFinite(mm))) throw Error('缝线位置异常，无法检查图案。')
      const count = Math.ceil(mm / 0.5)
      for (let j = 0; j < count; j++) {
        const t = (j + 0.5) / count
        for (let side = 0; side < 2; side++) {
          const l = 2 * points[i - 2 + side],
            r = 2 * points[i + side]
          sites.push((1 - t) * net[l] + t * net[r], (1 - t) * net[l + 1] + t * net[r + 1])
        }
      }
    }
    return { key, start, total: sites.length / 2 - start }
  })
  return { groups, uv: Float64Array.from(sites) }
}

export function difference(actual: Uint8Array, expected: Uint8Array, o: number) {
  const a = actual[o + 3],
    b = expected[o + 3]
  let err = Math.abs(a - b)
  for (let i = o; i < o + 3; i++)
    err = Math.max(err, Math.abs(actual[i] * a - expected[i] * b) / 255)
  return err
}

// A design may deliberately change colour at a seam. Compare each side
// against its own original pixel footprint, not the other side's colour.
export function compareStitches(
  { groups, uv }: ReturnType<typeof stitchSamples>,
  expected: Uint8Array,
  actual: Uint8Array,
) {
  if (actual.length !== expected.length || actual.length !== uv.length * 2)
    throw Error('缝线取样数量不符。')
  const lines = groups.map(({ key, start, total }) => {
    let lost = 0
    const errors = [0, 0]
    for (let i = start; i < start + total; i++) {
      if (difference(actual, expected, 4 * i) > 8) errors[i % 2]++
      if (expected[4 * i + 3] >= 250 && !actual[4 * i + 3]) lost++
    }
    // A perfect opposite lip must never hide a defect on this side.
    const rates = errors.map((n) => 1 - (2 * n) / total)
    return {
      key,
      total,
      failed: errors[0] + errors[1],
      lost,
      rates,
      ok: rates.every((rate) => rate >= 0.98) && !lost,
    }
  })
  const total = uv.length / 2,
    failed = lines.reduce((s, l) => s + l.failed, 0)
  return { lines, total, failed, ok: 1 - failed / total >= 0.99 && lines.every((l) => l.ok) }
}
