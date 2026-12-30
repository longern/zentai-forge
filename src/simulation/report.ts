import { assemble, type Solution } from './membrane.ts'
import { solve } from './compute.ts'
import { fitMetric, factors, parts, type Pattern, type Conditions, type Cut } from './pattern.ts'

export async function experiment(p: Pattern, reduction: number, cut: Cut, steps = 288) {
  const { scales, metric } = fitMetric(p, reduction, cut)
  const system = assemble(p, metric)
  const result = await solve(system, steps)
  return { cut, reduction, scales, ...inspect(p, result, system.offsets) }
}

// Probe from the centre of a body triangle in its outward direction. Accept
// only a local same-facing cloth triangle on the original one-ring. A miss
// is kept as an uncertainty, not silently counted as good contact.
function probes(p: Pattern, cloth: Float32Array, offsets: Uint32Array) {
  const { triangles: F, body: X } = p
  const gaps = new Float32Array(p.area.length)
  for (let f = 0; f < gaps.length; f++) {
    const i = 3 * f,
      a = 3 * F[i],
      b = 3 * F[i + 1],
      c = 3 * F[i + 2]
    const x = (X[a] + X[b] + X[c]) / 3,
      y = (X[a + 1] + X[b + 1] + X[c + 1]) / 3,
      z = (X[a + 2] + X[b + 2] + X[c + 2]) / 3
    const bx = X[b] - X[a],
      by = X[b + 1] - X[a + 1],
      bz = X[b + 2] - X[a + 2]
    const cx = X[c] - X[a],
      cy = X[c + 1] - X[a + 1],
      cz = X[c + 2] - X[a + 2]
    const s = 0.5 / p.area[f]
    const nx = (by * cz - bz * cy) * s,
      ny = (bz * cx - bx * cz) * s,
      nz = (bx * cy - by * cx) * s
    function probe(j: number) {
      const A = F[j] * 3,
        B = F[j + 1] * 3,
        C = F[j + 2] * 3
      const e = cloth[B] - cloth[A],
        g = cloth[B + 1] - cloth[A + 1],
        h = cloth[B + 2] - cloth[A + 2]
      const r = cloth[C] - cloth[A],
        t = cloth[C + 1] - cloth[A + 1],
        w = cloth[C + 2] - cloth[A + 2]
      const u = ny * w - nz * t,
        v = nz * r - nx * w,
        l = nx * t - ny * r
      const det = e * u + g * v + h * l
      if (det >= -1e-12) return Infinity
      const dx = x - cloth[A],
        dy = y - cloth[A + 1],
        dz = z - cloth[A + 2]
      const alpha = (dx * u + dy * v + dz * l) / det
      if (alpha < -1e-5 || alpha > 1.00001) return Infinity
      const qx = dy * h - dz * g,
        qy = dz * e - dx * h,
        qz = dx * g - dy * e
      const beta = (nx * qx + ny * qy + nz * qz) / det
      if (beta < -1e-5 || alpha + beta > 1.00001) return Infinity
      const distance = (r * qx + t * qy + w * qz) / det
      return distance < -1e-6 ? Infinity : Math.max(0, distance * 1000)
    }
    let hit = probe(i)
    if (!Number.isFinite(hit))
      for (let j = i; j < i + 3; j++) {
        const id = F[j]
        for (let k = offsets[id]; k < offsets[id + 1]; k++)
          hit = Math.min(hit, probe(3 * Math.floor(offsets[k] / 3)))
      }
    gaps[f] = hit
  }
  return gaps
}
export function inspect(p: Pattern, result: Solution, offsets: Uint32Array) {
  const { gradient, gap, stretch, steps, backend } = result
  const cloth = p.body.map((x, j) => x + p.normals[j] * gap[Math.floor(j / 3)])
  const dual = new Float64Array(gap.length)
  const mass = new Float64Array(gap.length)
  for (let i = 0; i < p.triangles.length; i += 3) {
    const a = p.triangles[i] * 3,
      b = p.triangles[i + 1] * 3,
      c = p.triangles[i + 2] * 3
    const x = cloth[b] - cloth[a],
      y = cloth[b + 1] - cloth[a + 1],
      z = cloth[b + 2] - cloth[a + 2]
    const u = cloth[c] - cloth[a],
      v = cloth[c + 1] - cloth[a + 1],
      w = cloth[c + 2] - cloth[a + 2]
    const third = Math.hypot(y * w - z * v, z * u - x * w, x * v - y * u) / 6
    if (!Number.isFinite(third) || third <= 0 || !(stretch[i / 3] > 0))
      throw Error('无效的模拟结果，请检查设备和量体数据。')
    for (let j = i; j < i + 3; j++) {
      const id = p.triangles[j]
      dual[id] += third
      mass[id] += p.area[i / 3] / 3
    }
  }
  // Lump normal constraint reactions over the adjacent deformed area. The
  // stiffness multiplier is applied later; it does not change equilibrium.
  const pressure = gradient.map((g, i) => (gap[i] < 1e-6 ? Math.max(0, g) / (1000 * dual[i]) : 0))
  const residual = gradient.map(
    (g, i) => (gap[i] < 1e-6 ? Math.max(0, -g) : Math.abs(g)) / (1000 * dual[i]),
  )
  const distances = probes(p, cloth, offsets)
  return { steps, backend, cloth, stretch, pressure, residual, distances, gap, mass }
}
export type Run = Awaited<ReturnType<typeof experiment>>

export function percentile(
  indices: number[],
  values: ArrayLike<number>,
  weights: ArrayLike<number>,
  fraction: number,
) {
  const sorted = [...indices].sort((a, b) => values[a] - values[b])
  let target = indices.reduce((s, j) => s + weights[j], 0) * fraction
  for (const i of sorted) {
    target -= weights[i]
    if (target <= 0) return values[i]
  }
  return values[sorted.at(-1)!]
}
function regions(zone: Uint8Array) {
  const groups = Array.from({ length: parts.length + 1 }, () => [] as number[])
  zone.forEach((z, i) => {
    groups[0].push(i)
    groups[1 + z].push(i)
  })
  return groups
}
export function report(p: Pattern, run: Run, config: Conditions) {
  const { maxStretch, pressureLimit, gapLimit, stiffness } = config
  const { mass, pressure, stretch, distances } = run
  const faces = regions(p.zones)
  const allNodes = Array.from(mass.keys())
  // Share the area of boundary vertices among their incident zones.
  const localMass = new Float64Array(mass.length)
  const limit = 1 + maxStretch / 100,
    scale = 1 - run.reduction / 100
  const results = faces.map((ids, i) => {
    let slack = 0,
      area = 0,
      near = 0,
      over = 0,
      covered = 0,
      miss = 0,
      raw = 0
    let contact = 0,
      high = 0,
      weight = 0
    for (const f of ids) {
      const a = p.area[f],
        close = distances[f] <= gapLimit,
        within = stretch[f] <= limit
      area += a
      if (!Number.isFinite(distances[f])) miss += a
      if (close) near += a
      if (!within) over += a
      if (stretch[f] < 0.99) slack += a
      if (close && within) covered += a
      if (p.rawRatio[f] <= limit * scale) raw += a
    }
    const vertices = i === 0 ? allNodes : ([] as number[])
    const weights = i === 0 ? mass : localMass
    if (i !== 0) {
      localMass.fill(0)
      for (const f of ids)
        for (let k = 3 * f; k < 3 * f + 3; k++) {
          const v = p.triangles[k]
          if (localMass[v] === 0) vertices.push(v)
          localMass[v] += p.area[f] / 3
        }
    }
    for (const j of vertices) {
      weight += weights[j]
      if (stiffness * pressure[j] > 0.02) contact += weights[j]
      if (stiffness * pressure[j] > pressureLimit) high += weights[j]
    }
    return {
      name: i === 0 ? '全身' : parts[i - 1],
      areaCm2: area * 1e4,
      withinRawStretch: raw / area,
      stretchP95: Math.max(0, percentile(ids, stretch, p.area, 0.95) - 1),
      rawStretchP95: Math.max(0, percentile(ids, p.rawRatio, p.area, 0.95) / scale - 1),
      slack: slack / area,
      overStretch: over / area,
      near: near / area,
      unresolved: miss / area,
      closeWithinLimit: covered / area,
      loaded: contact / weight,
      highPressure: high / weight,
      medianKPa: percentile(vertices, pressure, weights, 0.5) * stiffness,
      p95KPa: percentile(vertices, pressure, weights, 0.95) * stiffness,
    }
  })
  const size = p.nominal * scale
  // A stitch can only follow its assigned anatomical edge if both pieces
  // have enough stretch to reach it. Excess cloth may still need easing.
  let length = 0,
    tooShort = 0,
    failed = 0
  const seams = p.joins
    .map((t) => {
      let bodyM = 0,
        shortM = 0,
        shortEdges = 0
      for (const j of t.links) {
        const target = p.stitchLength[j]
        bodyM += target
        if (target > limit * size * p.shortEdgePx[j]) {
          shortM += target
          shortEdges++
        }
      }
      length += bodyM
      tooShort += shortM
      failed += shortEdges
      return {
        pair: t.left + ' / ' + t.right,
        edges: t.edges,
        leftPx: t.a,
        rightPx: t.b,
        difference: Math.max(t.a, t.b) / Math.min(t.a, t.b) - 1,
        targetCm: bodyM * 100,
        reachCm: Math.min(t.a, t.b) * limit * size * 100,
        shortEdges,
        shortFraction: shortM / bodyM,
      }
    })
    .sort((a, b) => b.shortFraction - a.shortFraction)
  return {
    template: 'ZF-Atlas-6',
    cut: run.cut,
    conditions: { ...config, reduction: run.reduction },
    steps: run.steps,
    backend: run.backend,
    zoneFactors:
      run.cut === 'zoned' ? Object.fromEntries(parts.map((part, i) => [part, factors[i]])) : undefined,
    residual99KPa: percentile(allNodes, run.residual, mass, 0.99) * stiffness,
    areaM2: p.total,
    restAreaM2: p.pieces.reduce((sum, t, i) => sum + t.area * run.scales[i] ** 2, 0),
    mmPerPixel: size * 1000,
    pieces: p.pieces.map((piece, i) => ({
      name: piece.name,
      bodyCm2: piece.area * 1e4,
      rawCm2: piece.pixels * size ** 2 * 1e4,
      restCm2: piece.area * run.scales[i] ** 2 * 1e4,
      restScale: run.scales[i],
    })),
    matchedEdges: p.boundaries.length / 2,
    internalUVEdges: p.internalCuts,
    seams,
    shortGroups: seams.filter((t) => t.reachCm < t.targetCm).length,
    shortEdges: failed,
    seamLengthM: length,
    shortSeamFraction: tooShort / length,
    overall: results[0],
    regions: results.slice(1),
  }
}
export type Report = ReturnType<typeof report>
