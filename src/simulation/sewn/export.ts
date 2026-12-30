import type { Pattern } from '../pattern.ts'
import type { Trial } from './trial.ts'
import { seamName } from './labels.ts'
import { trialFormat } from './criteria.ts'

// Include the actual independently simulated lips and both checkpoints.
// A receiving auditor can compute lengths, gaps, singular values, coverage
// and collision pairs without rerunning our solver or relying on face order.
export function trialFile(p: Pattern, r: Trial) {
  const b = r.block
  const xyz = (x: Float32Array) => Array.from(x).filter((_, i) => i % 4 !== 3)
  return {
    format: trialFormat,
    units: 'mm',
    strain: 'engineering',
    productionReady: false,
    note: '静态数字试缝。净线含推断。没有缝份、实际印宽、穿脱或人体压强标定。',
    measurementsCm: p.mesh.values,
    report: r.report,
    // Optional merged intermediate coordinates in mm, indexed by closed node.
    motion: r.waypoint ? Array.from(r.waypoint) : null,
    paper: {
      referencePx: Array.from(b.raw),
      xy: Array.from(r.paper),
      index: Array.from(b.triangles),
      panels: b.panels,
      panelPerFace: Array.from(b.panel),
      paperToSewn: Array.from(b.weld),
      seams: b.seams.map((s) => ({
        key: s.key,
        name: seamName(s.key),
        pairedPaperIds: Array.from(s.points),
      })),
    },
    contact: {
      bodyXYZ: Array.from(p.body, (x) => x * 1000),
      bodyIndex: Array.from(p.triangles),
      triangleAndWeights: Array.from(b.attachment),
      offsetXYZ: Array.from(b.offset),
      placedXYZ: xyz(r.before),
      tangentNormals: xyz(r.baseNormals),
    },
    open: {
      // initialXYZ is the numerical guess only. Follow partedXYZ -> xyz
      // -> motion (if present) -> closed.xyz for the verified route.
      initialXYZ: xyz(r.initial),
      partedXYZ: r.parted ? Array.from(r.parted) : null,
      xyz: xyz(r.loose),
      previousXYZ: xyz(r.prevOpen),
      constraints: r.constraints.open,
    },
    closed: {
      constraints: r.constraints.closed,
      xyz: xyz(r.points),
      previousXYZ: xyz(r.prevClosed),
      index: Array.from(b.sewn),
      principalExtensionPerFace: Array.from(r.strain),
      normalLoadKPaPerNode: Array.from(r.load),
    },
  }
}
