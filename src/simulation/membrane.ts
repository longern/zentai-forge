import type { Pattern } from './pattern.ts'

// A hard stitch identifies matching degrees of freedom across panels. The
// reference configuration is an already dressed, tangentially pinned shell.
// h >= 0 is the only unknown per node: cloth can bridge concave regions.
export interface System {
  nodes: Float32Array<ArrayBuffer>
  faces: Uint32Array<ArrayBuffer>
  rest: Float32Array<ArrayBuffer>
  offsets: Uint32Array<ArrayBuffer>
}
export interface Solution {
  gap: Float32Array
  gradient: Float32Array
  stretch: Float32Array
  steps: number
  backend: 'WebGPU' | 'CPU'
}
export function assemble(
  pattern: Pick<Pattern, 'body' | 'normals' | 'triangles'>,
  metric: Float32Array,
): System {
  const { body, normals, triangles } = pattern,
    n = body.length / 3
  const nodes = new Float32Array(n * 8)
  const offsets = new Uint32Array(n + 1 + triangles.length)
  const faces = new Uint32Array(triangles)
  const rest = new Float32Array(metric)
  for (let i = 0; i < n; i++) {
    nodes.set(body.subarray(3 * i, 3 * i + 3), 8 * i)
    nodes.set(normals.subarray(3 * i, 3 * i + 3), 8 * i + 4)
  }
  // Area-weighted squared shape function gradients. Three times the
  // diagonal bounds the Hessian of the tension-only triangle energy.
  for (let i = 0; i < triangles.length; i += 3) {
    const f = i / 3,
      a = rest[4 * f],
      b = rest[4 * f + 1],
      c = rest[4 * f + 2],
      area = rest[4 * f + 3]
    nodes[8 * triangles[i] + 3] += area * (a * a + (b + c) ** 2)
    nodes[8 * triangles[i + 1] + 3] += area * (a * a + b * b)
    nodes[8 * triangles[i + 2] + 3] += area * c * c
  }
  for (const id of triangles) offsets[id + 1]++
  offsets[0] = n + 1
  for (let i = 0; i < n; i++) offsets[i + 1] += offsets[i]
  const write = offsets.slice(0, n)
  triangles.forEach((id, j) => (offsets[write[id]++] = j))
  return { nodes, faces, rest, offsets }
}

// Reference implementation mirrors the WGSL kernels. Material energy per
// triangle is K*A0/2 * sum(max(sigma_i - 1, 0)^2). The singular values
// sigma are the stretches of the 3x2 surface deformation gradient F.
// K cancels from the constrained solve and is applied to the reactions.
export function solveReference(s: System, steps: number): Solution {
  const { nodes, faces, rest } = s,
    n = nodes.length / 8
  const gap = new Float32Array(n),
    previous = new Float32Array(n)
  const gradient = new Float32Array(n),
    stretch = new Float32Array(faces.length / 3)
  const pos = new Float64Array(n * 3)
  for (let step = 0; step < steps; step++) {
    for (let i = 0; i < n; i++)
      for (let k = 0; k < 3; k++) pos[i * 3 + k] = nodes[8 * i + k] + gap[i] * nodes[8 * i + 4 + k]
    gradient.fill(0)
    for (let f = 0; f < stretch.length; f++) {
      const A = faces[3 * f],
        B = faces[3 * f + 1],
        C = faces[3 * f + 2]
      const a = rest[4 * f],
        b = rest[4 * f + 1],
        c = rest[4 * f + 2],
        area = rest[4 * f + 3]
      const x = pos[B * 3] - pos[A * 3],
        y = pos[B * 3 + 1] - pos[A * 3 + 1],
        z = pos[B * 3 + 2] - pos[A * 3 + 2]
      const u = x * a,
        v = y * a,
        w = z * a
      const r = x * b + (pos[C * 3] - pos[A * 3]) * c,
        t = y * b + (pos[C * 3 + 1] - pos[A * 3 + 1]) * c,
        h = z * b + (pos[C * 3 + 2] - pos[A * 3 + 2]) * c
      const m = u * u + v * v + w * w,
        l = u * r + v * t + w * h,
        k = r * r + t * t + h * h
      const mid = 0.5 * (m + k),
        d = 0.5 * (m - k),
        radius = Math.sqrt(d * d + l * l)
      const hi = Math.sqrt(Math.max(0, mid + radius)),
        lo = Math.sqrt(Math.max(0, mid - radius))
      stretch[f] = hi
      if (hi <= 1) continue
      const sh = 1 - 1 / hi,
        sl = lo > 1 ? 1 - 1 / lo : 0
      const mean = (sh + sl) * 0.5,
        delta = ((sh - sl) * 0.5) / Math.max(1e-8, radius)
      const p = mean + d * delta,
        q = l * delta,
        o = mean - d * delta
      const cx = (u * q + r * o) * area,
        cy = (v * q + t * o) * area,
        cz = (w * q + h * o) * area
      const bx = (u * p + r * q) * a * area + b * cx,
        by = (v * p + t * q) * a * area + b * cy,
        bz = (w * p + h * q) * a * area + b * cz
      gradient[A] -=
        (bx + c * cx) * nodes[8 * A + 4] +
        (by + c * cy) * nodes[8 * A + 5] +
        (bz + c * cz) * nodes[8 * A + 6]
      gradient[B] += bx * nodes[8 * B + 4] + by * nodes[8 * B + 5] + bz * nodes[8 * B + 6]
      gradient[C] += c * (cx * nodes[8 * C + 4] + cy * nodes[8 * C + 5] + cz * nodes[8 * C + 6])
    }
    if (step + 1 < steps)
      for (let i = 0; i < n; i++) {
        const next = Math.max(0, gap[i] - (0.5 * gradient[i]) / nodes[i * 8 + 3])
        gap[i] = Math.max(0, next + 0.85 * (next - previous[i]))
        previous[i] = next
      }
  }
  return { gap, gradient, stretch, steps, backend: 'CPU' }
}
