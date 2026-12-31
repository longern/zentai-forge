// The origin of the turntable is fixed at half the measured height. In
// Three's XYZ order yaw projects (x,z) onto the horizontal axis, so the
// maximum possible half-width is the largest horizontal radius. A sphere
// about the pivot bounds the vertical projection even when tilted.
export function bodyBounds(positions: ArrayLike<number>, height: number) {
  let horizontal = 0
  let radial = (height / 2) ** 2
  for (let i = 0; i < positions.length; i += 3) {
    const r2 = positions[i] ** 2 + positions[i + 2] ** 2
    horizontal = Math.max(horizontal, r2)
    radial = Math.max(radial, r2 + (positions[i + 1] - height / 2) ** 2)
  }
  return { width: 2 * Math.sqrt(horizontal), height: 2 * Math.sqrt(radial) }
}

// Height of the orthographic window in world units. Only explicit zoom and
// viewport changes affect the scale for a given body, never a viewing angle.
export function bodySpan(
  bounds: ReturnType<typeof bodyBounds>,
  width: number,
  height: number,
  zoom: number,
) {
  return Math.max(bounds.height * 1.085, (bounds.width * 1.085 * height) / width) / zoom
}

// For a rotating detail, follow a fixed point in object space and fit the
// entire selection at any angle. Input units are cm, as for mesh guides.
export function detailBounds(line: number[][]) {
  const min = [Infinity, Infinity, Infinity]
  const max = [-Infinity, -Infinity, -Infinity]
  for (const p of line) {
    for (let i = 0; i < 3; i++) {
      min[i] = Math.min(min[i], p[i])
      max[i] = Math.max(max[i], p[i])
    }
  }
  const center = min.map((x, i) => (x + max[i]) / 2)
  let r2 = 0
  for (const [x, y, z] of line)
    r2 = Math.max(r2, (x - center[0]) ** 2 + (y - center[1]) ** 2 + (z - center[2]) ** 2)
  return { center, diameter: 2 * Math.sqrt(r2) }
}
