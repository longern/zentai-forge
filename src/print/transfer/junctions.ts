import type { Chart } from './common.ts'

// Two degrees of freedom per intersection. If one surface has an original
// vertex here, only its image in the other triangle can move. At a crossing
// each side can slide along its own edge. Coincident vertices are fixed.
export type Junctions = {
  source: Chart
  target: Chart
  order: Uint32Array
  shift: Float64Array
}

export function correct(fit: Junctions, a: Chart, b: Chart) {
  const { source, target, order, shift } = fit
  const fail = () => {
    throw Error('转印交点与当前试穿表面不匹配。')
  }
  if (
    source.nodes !== a.nodes ||
    target.nodes !== b.nodes ||
    source.index !== a.index ||
    target.index !== b.index
  )
    fail()
  let i = 0
  // Positive means toward the higher vertex id, regardless of which
  // triangle owns this copy of an edge (including the two seam lips).
  function slide(
    q: Float64Array,
    at: number,
    chart: Chart,
    f: number,
    edge: number,
    delta: number,
  ) {
    const j = (edge + 1) % 3
    const d = chart.index[3 * f + edge] < chart.index[3 * f + j] ? delta : -delta
    if (edge) q[at + edge - 1] -= d
    if (j) q[at + j - 1] += d
  }
  function move(f: number, g: number, q: Float64Array, n: number, roles: Uint8Array) {
    for (let k = 0; k < n; k++) {
      const code = order[i++],
        role = roles[k]
      if ((code & 31) !== role) fail()
      if (role >= 16) continue
      const index = 2 * (code >>> 5),
        j = 4 * k
      const u = shift[index],
        v = shift[index + 1]
      if (role < 6) {
        const r = j + (role < 3 ? 2 : 0)
        q[r] += u
        q[r + 1] += v
      } else {
        slide(q, j, a, f, Math.floor((role - 6) / 3), u)
        slide(q, j + 2, b, g, (role - 6) % 3, v)
      }
      for (let r = j; r <= j + 2; r += 2) {
        if (!(q[r] >= -1e-12 && q[r + 1] >= -1e-12 && q[r] + q[r + 1] <= 1 + 1e-12)) fail()
      }
    }
  }
  return {
    move,
    finish: () => {
      if (i !== order.length) fail()
    },
  }
}
