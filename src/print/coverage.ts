// Area mask of the fixed M/L/C/Z atlas paths. Integrate the signed area to
// the right of each edge. Store only changes in a scanline, so the atlas
// and any ZIP crop use identical pixels without a sheet-sized canvas.
import { width, height } from '../engine/atlas.ts'
import type { Rect, Size } from './plan.ts'

function raster(path: string, size: Size) {
  const rows = new Map<number, Map<number, number>>()
  const sx = size.width / width,
    sy = size.height / height
  let x = 0,
    y = 0,
    x0 = 0,
    y0 = 0
  function line(u: number, v: number) {
    const dx = u - x,
      dy = v - y
    // Split at every integer y and then at each integer x. A subsegment
    // contributes a trapezoid to its pixel and full height to the right.
    if (dy) {
      for (let j = Math.floor(Math.min(y, v)); j < Math.max(y, v); j++) {
        if (!rows.has(j)) rows.set(j, new Map())
        const row = rows.get(j)!
        let a = Math.max(j, Math.min(y, v)),
          b = Math.min(j + 1, Math.max(y, v))
        if (dy < 0) [a, b] = [b, a]
        const left = x + ((a - y) / dy) * dx,
          right = x + ((b - y) / dy) * dx
        const lo = Math.min(left, right),
          hi = Math.max(left, right)
        const first = Math.floor(lo),
          stop = Math.max(first + 1, Math.ceil(hi))
        for (let i = first; i < stop; i++) {
          const p = Math.max(lo, i),
            q = Math.min(hi, i + 1)
          const rise = hi === lo ? b - a : (b - a) * ((q - p) / (hi - lo))
          const part = rise * ((p + q) * 0.5 - i)
          row.set(i, (row.get(i) ?? 0) + (rise - part))
          row.set(i + 1, (row.get(i + 1) ?? 0) + part)
        }
      }
    }
    x = u
    y = v
  }
  // Bound deviation from the chord by the two interior control-point
  // offsets from the linear cubic. Measure it in final output pixels.
  function curve(a: number, b: number, c: number, d: number, u: number, v: number) {
    if (
      Math.max(
        Math.abs(3 * a - 2 * x - u),
        Math.abs(3 * b - 2 * y - v),
        Math.abs(3 * c - x - 2 * u),
        Math.abs(3 * d - y - 2 * v),
      ) <=
      3 / 4096
    ) {
      line(u, v)
      return
    }
    const p = (x + a) / 2,
      q = (y + b) / 2,
      r = (a + c) / 2,
      s = (b + d) / 2,
      t = (c + u) / 2,
      h = (d + v) / 2
    const i = (p + r) / 2,
      j = (q + s) / 2,
      k = (r + t) / 2,
      l = (s + h) / 2
    curve(p, q, i, j, (i + k) / 2, (j + l) / 2)
    curve(k, l, t, h, u, v)
  }
  for (const op of path.match(/[MLCZ][^MLCZ]*/g) ?? []) {
    const values = op
      .slice(1)
      .trim()
      .split(/[ ,]+/)
      .map((z, i) => Number(z) * (i % 2 ? sy : sx))
    if (
      op[0] !== 'Z' &&
      (values.length !== (op[0] === 'C' ? 6 : 2) || !values.every(Number.isFinite))
    )
      throw Error('印花分区轮廓无效')
    const [a, b, c, d, u, v] = values
    if (op[0] === 'M') {
      x0 = x = a
      y0 = y = b
    } else if (op[0] === 'L') line(a, b)
    else if (op[0] === 'C') curve(a, b, c, d, u, v)
    else line(x0, y0)
  }
  const offsets = new Uint32Array(size.height + 1),
    spans: number[] = []
  for (let j = 0; j < size.height; j++) {
    const row = rows.get(j)
    if (row) {
      let sum = 0,
        prev = 0
      for (const i of [...row.keys()].sort((a, b) => a - b)) {
        const area = Math.abs(sum)
        // Preserve a real sliver of coverage even below half an 8-bit
        // unit. Zero area stays transparent, including between panels.
        if (area > 1e-10 && i > prev)
          spans.push(prev, i, Math.max(1, Math.min(255, Math.round(area * 255))))
        sum += row.get(i)!
        prev = i
      }
    }
    offsets[j + 1] = spans.length
  }
  return { offsets, spans: Int32Array.from(spans) }
}

const cache = new Map<string, ReturnType<typeof raster>>()
export function mask(paths: string[], rect: Rect, size: Size, owners?: Uint8Array, ids?: number[]) {
  const alpha = new Uint8Array(Math.ceil((rect.width * rect.height) / 4) * 4)
  paths.forEach((path, id) => {
    const key = size.width + 'x' + size.height + path
    if (!cache.has(key)) {
      if (cache.size >= 32) cache.delete(cache.keys().next().value!)
      cache.set(key, raster(path, size))
    }
    const { offsets, spans } = cache.get(key)!
    for (let y = rect.y; y < rect.y + rect.height; y++) {
      const base = (y - rect.y) * rect.width - rect.x
      for (let i = offsets[y]; i < offsets[y + 1]; i += 3) {
        const a = Math.max(rect.x, spans[i]),
          b = Math.min(rect.x + rect.width, spans[i + 1])
        if (b <= a) continue
        const coverage = spans[i + 2],
          owner = ids?.[id] ?? id + 1
        if (coverage === 255) {
          alpha.fill(255, base + a, base + b)
          owners?.fill(owner, base + a, base + b)
        } else
          for (let j = base + a; j < base + b; j++) {
            if (coverage <= alpha[j]) continue
            alpha[j] = coverage
            if (owners) owners[j] = owner
          }
      }
    }
  })
  return alpha
}
