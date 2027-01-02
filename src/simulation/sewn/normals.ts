export function normals4(src: Float32Array, ids: Uint16Array) {
  return vertexNormals(src, ids, 4)
}

export function vertexNormals(src: Float32Array, ids: Uint16Array, stride: 3 | 4 = 3) {
  const normals = new Float32Array(src.length)
  for (let j = 0; j < ids.length; j += 3) {
    const a = ids[j] * stride,
      d = ids[j + 1] * stride,
      c = ids[j + 2] * stride
    const x = src[d] - src[a],
      y = src[d + 1] - src[a + 1],
      z = src[d + 2] - src[a + 2]
    const u = src[c] - src[a],
      v = src[c + 1] - src[a + 1],
      w = src[c + 2] - src[a + 2]
    for (let k = 0; k < 3; k++) {
      const i = ids[j + k] * stride
      normals[i] += y * w - z * v
      normals[i + 1] += z * u - x * w
      normals[i + 2] += x * v - y * u
    }
  }
  for (let i = 0; i < normals.length; i += stride) {
    const s = Math.hypot(normals[i], normals[i + 1], normals[i + 2]) || 1
    for (let j = 0; j < 3; j++) normals[i + j] /= s
  }
  return normals
}
