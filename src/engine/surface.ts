import type { MeshData } from './mesh.ts'

// Original GLB corners, before UV rasterization. Bind them to the current
// body so a new size never reuses positions from the imported file.
export type SurfaceBinding = {
  vertices: Float32Array
  parentOf?: Uint32Array
  local?: Float32Array
}

export function surfaceAttributes(
  mesh: MeshData,
  { vertices, parentOf, local }: SurfaceBinding,
  skin: number[],
) {
  const count = vertices.length / 6
  const positions = new Float32Array(count * 3)
  const normals = new Float32Array(count * 3)
  const colors = new Float32Array(count * 3)
  for (let i = 0; i < count; i++) {
    const face = Math.floor(i / 3)
    const base = 3 * (parentOf?.[face] ?? face)
    const x = local ? local[i * 2] : Number(i % 3 === 1)
    const y = local ? local[i * 2 + 1] : Number(i % 3 === 2)
    const a = 3 * mesh.index[base],
      b = 3 * mesh.index[base + 1],
      c = 3 * mesh.index[base + 2]
    const alpha = vertices[6 * i + 5]
    for (let j = 0; j < 3; j++) {
      const k = 3 * i + j
      positions[k] =
        (1 - x - y) * mesh.positions[a + j] + x * mesh.positions[b + j] + y * mesh.positions[c + j]
      normals[k] = (1 - x - y) * mesh.normals[a + j] + x * mesh.normals[b + j] + y * mesh.normals[c + j]
      colors[k] = alpha * vertices[6 * i + 2 + j] + (1 - alpha) * skin[j]
    }
  }
  return { positions, normals, colors }
}
