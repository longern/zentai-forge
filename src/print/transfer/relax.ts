// Every vertex stores a pair of 3-D positions and two physical directions
// in which the corresponding barycentric address may change. The flags
// indicate a movable design point (1), cloth point (2), or both edges (3).
export type Overlay = {
  pos: Float64Array
  basis: Float64Array
  kind: Uint8Array
  index: Uint32Array
  first: Int32Array
  next: Int32Array
}

// Lump the mass on the two surfaces equally. Each cotangent stiffness is
// opposite its corner. Retain signed cotangents: even an obtuse triangle
// contributes a positive semidefinite gradient energy as a whole.
function metric(
  mesh: Overlay,
  area: Float64Array,
  mass: Float64Array,
  cot: Float64Array,
  initial: boolean,
) {
  const { index: t, pos, kind } = mesh
  mass.fill(0)
  cot.fill(0)
  for (let j = 0; j < t.length; j += 3) {
    const i = t[j],
      u = t[j + 1],
      v = t[j + 2]
    let m = 0
    for (let d = 0; d <= 3; d += 3) {
      const x = 6 * i + d,
        y = 6 * u + d,
        z = 6 * v + d
      const a = pos[y] - pos[x],
        b = pos[y + 1] - pos[x + 1],
        c = pos[y + 2] - pos[x + 2]
      const e = pos[z] - pos[x],
        f = pos[z + 1] - pos[x + 1],
        g = pos[z + 2] - pos[x + 2]
      const aa = a * a + b * b + c * c,
        ab = a * e + b * f + c * g,
        bb = e * e + f * f + g * g
      const A = b * g - c * f,
        B = c * e - a * g,
        C = a * f - b * e
      const l = Math.sqrt(A * A + B * B + C * C)
      if (initial) area[2 * (j / 3) + d / 3] = l
      // Lock roundoff-sized slivers in place; their addresses and
      // coverage remain in the overlay and are still verified.
      if (l <= 1e-9 * Math.max(aa, bb, 1)) {
        kind[i] = kind[u] = kind[v] = 0
        continue
      }
      m += l / 12
      cot[j] += (ab / l) * 0.25
      cot[j + 1] += ((aa - ab) / l) * 0.25
      cot[j + 2] += ((bb - ab) / l) * 0.25
    }
    mass[i] += m
    mass[u] += m
    mass[v] += m
  }
}

// Only one corner moves, so signed double area is linear in the step.
// Limit the step on every incident triangle on BOTH surfaces. The
// original overlay sets the bounds even after metric re-evaluation.
function safeStep(
  mesh: Overlay,
  area: Float64Array,
  step: Float64Array,
  i: number,
  lo: number,
  hi: number,
) {
  const { index: t, first, next, pos } = mesh
  const o = 6 * i
  let factor = 1.12
  for (let j = first[i]; j >= 0; j = next[j]) {
    const a = 6 * t[j % 3 === 2 ? j - 2 : j + 1],
      b = 6 * t[j % 3 === 0 ? j + 2 : j - 1]
    for (let l = lo; l <= hi; l += 3) {
      const ax = pos[a + l] - pos[o + l],
        ay = pos[a + l + 1] - pos[o + l + 1],
        az = pos[a + l + 2] - pos[o + l + 2]
      const bx = pos[b + l] - pos[o + l],
        by = pos[b + l + 1] - pos[o + l + 1],
        bz = pos[b + l + 2] - pos[o + l + 2]
      const cx = ay * bz - az * by,
        cy = az * bx - ax * bz,
        cz = ax * by - ay * bx
      const len = Math.sqrt(cx * cx + cy * cy + cz * cz)
      const hx = bx - ax,
        hy = by - ay,
        hz = bz - az
      const inc =
        ((hy * step[l + 2] - hz * step[l + 1]) * cx +
          (hz * step[l] - hx * step[l + 2]) * cy +
          (hx * step[l + 1] - hy * step[l]) * cz) /
        len
      const initial = area[2 * Math.floor(j / 3) + l / 3]
      if (inc < 0) factor = Math.min(factor, ((initial * 0.2 - len) / inc) * 0.985)
      if (inc > 0) factor = Math.min(factor, ((initial * 5 - len) / inc) * 0.985)
    }
  }
  return factor
}

// D = position on design - position on worn cloth, in millimetres.
// Minimise a screened Dirichlet energy on the common physical mesh:
// integral |D|² / r² + |grad D|², with a weak anchor on each coordinate.
// This suppresses oscillations in the correspondence itself. Neither
// the material layout nor the simulated or designed geometry can move.
export function relax(mesh: Overlay) {
  const { pos, basis, kind, index: t, first, next } = mesh
  const n = kind.length,
    radiusMm = 3
  const shift = new Float64Array(2 * n)
  const mass = new Float64Array(n),
    area = new Float64Array((2 * t.length) / 3)
  const cot = new Float64Array(t.length),
    step = new Float64Array(6)
  for (let pass = 0; pass < 12; pass++) {
    if (pass % 6 === 0) metric(mesh, area, mass, cot, pass === 0)
    for (let q = 0; q < n; q++) {
      const i = pass % 2 ? q : n - 1 - q,
        k = kind[i]
      if (!k) continue
      const o = 6 * i
      const near = mass[i] / (radiusMm * radiusMm)
      let total = near,
        x = 0,
        y = 0,
        z = 0
      for (let j = first[i]; j >= 0; j = next[j]) {
        const u = j % 3 === 2 ? j - 2 : j + 1,
          v = j % 3 === 0 ? j + 2 : j - 1
        const a = t[u] * 6,
          b = t[v] * 6
        x += cot[v] * (pos[a] - pos[a + 3]) + cot[u] * (pos[b] - pos[b + 3])
        y += cot[v] * (pos[a + 1] - pos[a + 4]) + cot[u] * (pos[b + 1] - pos[b + 4])
        z += cot[v] * (pos[a + 2] - pos[a + 5]) + cot[u] * (pos[b + 2] - pos[b + 5])
        total += cot[v] + cot[u]
      }
      x = x / total - (pos[o] - pos[o + 3])
      y = y / total - (pos[o + 1] - pos[o + 4])
      z = z / total - (pos[o + 2] - pos[o + 5])
      // Project the optimal change of D onto the permitted directions.
      // A small diagonal damping keeps near-parallel crossings stable.
      const u = k === 2 ? -1 : 1,
        v = k === 1 ? 1 : -1
      const a = basis[o] * u,
        b = basis[o + 1] * u,
        c = basis[o + 2] * u
      const d = basis[o + 3] * v,
        e = basis[o + 4] * v,
        f = basis[o + 5] * v
      const aa = a * a + b * b + c * c,
        ab = a * d + b * e + c * f,
        bb = d * d + e * e + f * f
      const anchor = (0.025 * near) / total
      const rhs1 = a * x + b * y + c * z - anchor * aa * shift[2 * i]
      const rhs2 = d * x + e * y + f * z - anchor * bb * shift[2 * i + 1]
      const diag0 = aa * (1 + anchor + 0.0005),
        diag1 = bb * (1 + anchor + 0.0005)
      const determinant = diag0 * diag1 - ab * ab
      if (!(determinant > 0)) throw Error('转印交点的方向异常。')
      const h = (rhs1 * diag1 - rhs2 * ab) / determinant,
        s = (rhs2 * diag0 - rhs1 * ab) / determinant
      const lo = k === 2 ? 3 : 0,
        hi = k === 1 ? 0 : 3
      step.fill(0)
      for (let j = 0; j < 3; j++) {
        step[lo + j] += basis[o + j] * h
        step[hi + j] += basis[o + 3 + j] * s
      }
      const factor = safeStep(mesh, area, step, i, lo, hi)
      if (factor <= 0) continue
      shift[i * 2] += factor * h
      shift[i * 2 + 1] += factor * s
      for (let j = lo; j < hi + 3; j++) pos[o + j] += factor * step[j]
    }
  }
  return shift
}
