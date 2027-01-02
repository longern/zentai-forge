import type { MeshData } from './mesh.ts'
import type { Readback } from '../print/plan.ts'

// Original GLB corners, before UV rasterization. Bind them to the current
// body so a new size never reuses positions from the imported file.
export type SurfaceBinding = {
  vertices: Float32Array
  parentOf?: Uint32Array
  local?: Float32Array
}

// A half-covered pixel is the silhouette in both WebGPU and glTF MASK.
// The mask never changes the source RGBA values used for printing.
export const fabricCutoff = 0.5

// Match the viewer's level-zero alpha test when picking a piece or drawing
// its stitches. Only the coverage channel of the preview is sampled here.
export function fabricAt({ width, height, rgba }: Readback, u: number, v: number) {
  const x = Math.min(width - 1, Math.max(0, u * width - 0.5))
  const y = Math.min(height - 1, Math.max(0, v * height - 0.5))
  const i = Math.floor(x),
    j = Math.floor(y)
  const a = (j * width + i) * 4 + 3
  const b = j < height - 1 ? a + 4 * width : a
  const step = i < width - 1 ? 4 : 0
  const top = rgba[a] + (rgba[a + step] - rgba[a]) * (x - i)
  const bottom = rgba[b] + (rgba[b + step] - rgba[b]) * (x - i)
  return top + (bottom - top) * (y - j) >= 255 * fabricCutoff
}

export function vertexOpenings(
  mesh: Pick<MeshData, 'index'>,
  { vertices, parentOf }: SurfaceBinding,
) {
  // Accumulate across *all* children. A single parent may straddle the
  // opening even though every individual child has a uniform material.
  const flags = new Uint8Array(mesh.index.length / 3)
  for (let i = 0; i < vertices.length; i += 18) {
    const f = parentOf?.[i / 18] ?? i / 18
    for (let j = i + 5; j < i + 18; j += 6) flags[f] |= vertices[j] < fabricCutoff ? 2 : 1
  }
  return flags.map((x) => (x === 3 ? 1 : x === 1 ? 0 : 2))
}

// Walk the UV triangles, not the whole rectangle. The space *between*
// islands and the anti-aliased paper perimeter are not holes in clothing.
// Only the visibility of the underlying body uses these face classes.
// The exact silhouette still comes from the material in the fragment shader.
export function textureOpenings(
  { index, uv }: Pick<MeshData, 'index' | 'uv'>,
  width: number,
  height: number,
  rgba: Uint8ClampedArray,
  paper: Uint8Array,
) {
  const result = new Uint8Array(index.length / 3)
  for (let i = 0; i < index.length; i += 3) {
    const a = 2 * index[i],
      b = 2 * index[i + 1],
      c = 2 * index[i + 2]
    const ax = uv[a] * width,
      ay = uv[a + 1] * height
    const bx = uv[b] * width,
      by = uv[b + 1] * height
    const cx = uv[c] * width,
      cy = uv[c + 1] * height
    const x0 = Math.ceil(Math.min(ax, bx, cx) - 0.5),
      x1 = Math.max(ax, bx, cx) - 0.5
    const y0 = Math.ceil(Math.min(ay, by, cy) - 0.5),
      y1 = Math.max(ay, by, cy) - 0.5
    const u = bx - ax,
      v = by - ay,
      s = cx - ax,
      t = cy - ay
    const sign = Math.sign(u * t - v * s)
    let open = false,
      closed = false
    for (let y = y0; y <= y1 && !(open && closed); y++) {
      for (let x = x0; x <= x1; x++) {
        const id = y * width + x
        if (paper[id] < 250) continue
        const dx = x + 0.5 - ax,
          dy = y + 0.5 - ay
        const m = dx * t - dy * s,
          n = dy * u - dx * v
        if (m * sign < 0 || n * sign < 0 || (u * t - v * s - m - n) * sign < 0) continue
        if (rgba[id * 4 + 3] < 255 * fabricCutoff) open = true
        else closed = true
      }
    }
    if (open) result[i / 3] = closed ? 1 : 2
  }
  return result
}

export function surfaceAttributes(mesh: MeshData, { vertices, parentOf, local }: SurfaceBinding) {
  const count = vertices.length / 6
  const positions = new Float32Array(count * 3)
  const normals = new Float32Array(count * 3)
  const colors = new Float32Array(count * 4)
  for (let i = 0; i < count; i++) {
    const face = Math.floor(i / 3)
    const base = 3 * (parentOf?.[face] ?? face)
    const x = local ? local[i * 2] : Number(i % 3 === 1)
    const y = local ? local[i * 2 + 1] : Number(i % 3 === 2)
    const a = 3 * mesh.index[base],
      b = 3 * mesh.index[base + 1],
      c = 3 * mesh.index[base + 2]
    colors[4 * i + 3] = vertices[6 * i + 5]
    for (let j = 0; j < 3; j++) {
      const k = 3 * i + j
      positions[k] =
        (1 - x - y) * mesh.positions[a + j] + x * mesh.positions[b + j] + y * mesh.positions[c + j]
      normals[k] =
        (1 - x - y) * mesh.normals[a + j] + x * mesh.normals[b + j] + y * mesh.normals[c + j]
      colors[4 * i + j] = vertices[6 * i + 2 + j]
    }
  }
  return { positions, normals, colors }
}
