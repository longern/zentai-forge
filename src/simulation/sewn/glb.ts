import { encodeGLB } from '../../engine/glb.ts'
import { trialFormat } from './criteria.ts'
import { panelNames, pieceColor, seamName } from './labels.ts'
import { normals4 } from './normals.ts'
import type { Trial } from './trial.ts'

// A review mesh, not an importable design template. Keep the computed
// positions welded across the eleven material groups. Seam polylines
// point to the very same POSITION accessor through extras.
type ReviewMesh = Pick<Trial, 'block' | 'points'> & {
  report: Pick<
    Trial['report'],
    | 'template'
    | 'mode'
    | 'fabric'
    | 'backingKPaPerMm'
    | 'bendingRigidityMicroNm'
    | 'lineNPerMPerMm'
    | 'fixedPaper'
    | 'adjustment'
    | 'routes'
    | 'digitalPass'
    | 'bandPass'
    | 'tightAnkles'
  >
}
export function trialGLB({ block: b, points, report }: ReviewMesh) {
  const normals = normals4(points, b.sewn)
  const positions = new Float32Array(b.sewnNodes * 3),
    directions = positions.slice()
  const min = [Infinity, Infinity, Infinity],
    max = min.map(() => -Infinity)
  for (let i = 0; i < b.sewnNodes; i++) {
    for (let j = 0; j < 3; j++) {
      const at = 3 * i + j
      positions[at] = points[4 * i + j] / 1000
      directions[at] = normals[4 * i + j]
      min[j] = Math.min(min[j], positions[at])
      max[j] = Math.max(max[j], positions[at])
    }
  }
  const indices = b.panels.map(() => [] as number[])
  b.sewn.forEach((id, i) => indices[b.panel[Math.floor(i / 3)]].push(id))
  const chunks = [positions, directions, ...indices.map((a) => Uint16Array.from(a))]
  let offset = 0
  const bufferViews = chunks.map((a, i) => {
    const view = {
      buffer: 0,
      byteOffset: offset,
      byteLength: a.byteLength,
      target: i < 2 ? 34962 : 34963,
    }
    offset += (a.byteLength + 3) & ~3
    return view
  })
  const accessors = chunks.map((a, i) =>
    i < 2
      ? {
          bufferView: i,
          componentType: 5126,
          count: b.sewnNodes,
          type: 'VEC3',
          ...(i ? {} : { min, max }),
        }
      : { bufferView: i, componentType: 5123, count: a.length, type: 'SCALAR' },
  )
  const materials = b.panels.map((k) => {
    const hex = pieceColor[k[0]]
    const rgb = [1, 3, 5].map(
      (j) => ((parseInt(hex.slice(j, j + 2), 16) / 255 + 0.055) / 1.055) ** 2.4,
    )
    return {
      name: k + ' · ' + panelNames[k[0]],
      doubleSided: true,
      pbrMetallicRoughness: {
        baseColorFactor: [...rgb, 1],
        metallicFactor: 0,
        roughnessFactor: 0.86,
      },
    }
  })
  const primitives = materials.map((_, i) => ({
    attributes: { POSITION: 0, NORMAL: 1 },
    material: i,
    indices: i + 2,
  }))
  const seams = b.seams.map(({ key, points: q }, i) => ({
    route: report.routes.runs[i],
    key,
    name: seamName(key),
    vertices: Array.from({ length: q.length / 2 }, (_, i) => b.weld[q[2 * i]]),
  }))
  const meta = {
    asset: {
      version: '2.0',
      generator: 'Zentai Forge · digital sewing',
      copyright: 'Derived from Google GNM Body v4.0 (Apache-2.0), modified garment by Zentai Forge',
      extras: { license: 'https://www.apache.org/licenses/LICENSE-2.0' },
    },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0, name: '试缝校样' }],
    meshes: [{ primitives }],
    extras: {
      format: trialFormat,
      units: 'm',
      productionReady: false,
      template: report.template,
      mode: report.mode,
      fabric: report.fabric,
      backingKPaPerMm: report.backingKPaPerMm,
      bendingRigidityMicroNm: report.bendingRigidityMicroNm,
      lineNPerMPerMm: report.lineNPerMPerMm,
      fixedPaper: !!report.fixedPaper,
      adjustment: report.adjustment,
      digitalPass: report.digitalPass,
      bandPass: report.bandPass,
      routePass: report.routes.passed,
      tightAnkles: report.tightAnkles,
      seams,
    },
    materials,
    accessors,
    bufferViews,
    buffers: [{ byteLength: offset }],
  }
  return encodeGLB(meta, chunks)
}
