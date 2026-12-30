// Registration seeds for pack.py, in reference coordinates. Each row is [y,left edge,right edge].
// Coordinates are derived from the supplied silhouette, not physical millimetres.
export type V2 = [number, number]
export const width = 1200,
  height = 1600
type Strip = number[][]
const mid: Strip = [
  [107, 578],
  [110, 564],
  [118, 547],
  [140, 521],
  [156, 509],
  [190, 492],
  [222, 483],
  [240, 499],
  [253, 528],
  [282, 502],
  [302, 499],
  [323, 526],
  [331, 523],
  [368, 521],
  [394, 521],
  [412, 518],
  [433, 504],
  [447, 494],
  [455, 473],
  [480, 467],
  [500, 450],
  [520, 425],
  [544, 430],
  [561, 434],
  [586, 444],
  [610, 450],
  [640, 454],
  [676, 455],
  [687, 453],
  [706, 444],
  [712, 441],
  [732, 433],
  [756, 423],
  [810, 398],
  [863, 365],
]
const leg: Strip = [
  [863, 185, 587],
  [865, 182, 585],
  [881, 162, 576],
  [910, 201, 565],
  [943, 235, 555],
  [968, 251, 549],
  [1000, 267, 541],
  [1036, 282, 532],
  [1070, 296, 525],
  [1090, 293, 522],
  [1110, 290, 525],
  [1160, 292, 529],
  [1200, 294, 530],
  [1250, 290, 526],
  [1290, 299, 522],
  [1320, 302, 519],
  [1344, 297, 515],
  [1360, 295, 510],
  [1383, 311, 496],
  [1400, 305, 482],
  [1420, 311, 461],
  [1435, 327, 440],
  [1450, 352, 413],
  [1457, 373, 393],
]
const sleeve: Strip = [
  [129, 112, 171],
  [132, 100, 193],
  [137, 96, 198],
  [147, 94, 219],
  [162, 91, 242],
  [178, 88, 258],
  [193, 83, 260],
  [206, 81, 260],
  [216, 73, 271],
  [222, 56, 303],
  [231, 49, 308],
  [250, 53, 303],
  [275, 58, 295],
  [315, 65, 283],
  [361, 71, 271],
  [392, 74, 264],
  [410, 76, 262],
  [445, 81, 260],
  [490, 94, 257],
  [515, 104, 253],
  [528, 110, 255],
  [546, 102, 262],
  [560, 101, 261],
  [575, 124, 241],
  [590, 131, 224],
  [615, 123, 226],
  [639, 115, 232],
  [655, 117, 229],
  [669, 132, 217],
  [675, 142, 210],
  [685, 142, 210],
  [692, 163, 190],
  [699, 172, 181],
]
const back: Strip = [
  [905, 61, 76],
  [920, 50, 144],
  [939, 52, 162],
  [952, 55, 167],
  [978, 61, 169],
  [1000, 68, 170],
  [1035, 78, 175],
  [1061, 85, 185],
  [1078, 88, 193],
  [1104, 91, 229],
  [1124, 90, 202],
  [1152, 86, 184],
  [1181, 82, 202],
  [1214, 81, 237],
  [1242, 81, 239],
  [1270, 81, 224],
  [1310, 77, 202],
  [1341, 70, 194],
  [1360, 65, 195],
  [1383, 56, 198],
  [1407, 53, 199],
]
const palm: Strip = [
  [490, 358, 372],
  [500, 343, 381],
  [523, 315, 405],
  [549, 298, 414],
  [570, 296, 413],
  [599, 303, 401],
  [617, 311, 391],
  [634, 320, 392],
  [649, 332, 393],
  [654, 341, 390],
]
const sole: Strip = [
  [168, 369, 382],
  [184, 350, 406],
  [205, 342, 424],
  [225, 341, 436],
  [264, 353, 440],
  [291, 365, 439],
  [320, 383, 439],
  [360, 378, 441],
  [380, 362, 442],
  [395, 337, 444],
  [410, 354, 446],
  [418, 376, 447],
]
const thumb: Strip = [
  [701, 102, 120],
  [711, 88, 134],
  [734, 74, 153],
  [755, 67, 159],
  [776, 67, 158],
  [791, 71, 153],
  [807, 82, 139],
  [816, 96, 120],
]
const wing: Strip = [
  [678, 377, 387],
  [687, 354, 392],
  [706, 302, 401],
  [712, 286, 403],
  [732, 274, 412],
  [756, 266, 423],
  [775, 260, 414],
  [810, 239, 398],
  [835, 217, 383],
  [861, 186, 366],
]
const strips = { mid, leg, sleeve, back, palm, sole, thumb, wing }
export type Chart = keyof typeof strips
export const mix = (a: number, b: number, t: number) => a + (b - a) * t
export function at(chart: Chart, side: number, y: number, t: number): V2 {
  const rows = strips[chart]
  let i = 1
  while (i < rows.length - 1 && y > rows[i][0]) i++
  const a = rows[i - 1],
    b = rows[i],
    f = (y - a[0]) / (b[0] - a[0])
  const l = mix(a[1], b[1], f) + 1.8,
    r = chart === 'mid' ? 587 : mix(a[2], b[2], f) - 1.8
  const x = mix(l, r, t)
  return [(side === 1 ? 1174 - x : x) / width, y / height]
}

// Register the chest, knee, ankle and instep between the flat outline
// and the neutral shell. Values are relative, with no physical print scale.
function legRow(v: number) {
  if (v < 0.41) return mix(864, 1036, v / 0.41)
  if (v < 0.9) return mix(1036, 1296, (v - 0.41) / 0.49)
  if (v < 0.97) return mix(1296, 1352, (v - 0.9) / 0.07)
  return mix(1352, 1450, (v - 0.97) / 0.03)
}

// The maps are invariant under edits to the wearer. The signed region number
// is baked by tools/unwrap.py. No design is embedded in this atlas.
export function atlasPoint(key: number, u: number, v: number): V2 {
  const side = Math.sign(key)
  if (Math.abs(key) >= 7 && Math.abs(key) < 13) u = 1 - u
  switch (Math.abs(key)) {
    case 1:
      return at(
        'mid',
        u > 0.5 ? 1 : -1,
        v < 0.31
          ? mix(432, 544, v / 0.31)
          : v < 0.56
            ? mix(544, 674, (v - 0.31) / 0.25)
            : mix(674, 860, (v - 0.56) / 0.44),
        1 - Math.abs(2 * u - 1),
      )
    case 2:
      return at('back', side, mix(1080, 1407, v), u)
    case 3:
      return at('wing', side, mix(678, 858, v), u)
    case 4:
      return at('mid', side, mix(107, 429, v), u * 0.99)
    case 5:
      return at('leg', side, legRow(v), 1 - 0.49 * u)
    case 6:
      return at('leg', side, legRow(v), 0.49 - 0.49 * u)
    case 7:
      return at('sole', side, mix(171, 416, v), u)
    case 8:
      return at('thumb', side, mix(704, 813, v), 0.48 * u)
    case 14:
      return at('thumb', side, mix(704, 813, v), 0.52 + 0.48 * u)
    case 13:
      return at('back', side, mix(912, 1076, v), u)
    case 9:
      return at('sleeve', side, mix(132, 546, v), 0.59 * u)
    case 10:
      return at('sleeve', side, mix(132, 546, v), 0.62 + 0.38 * u)
    case 11:
      return at('sleeve', side, mix(552, 688, v), u)
    case 12:
      return at('palm', side, mix(492, 651, v), u)
    default:
      throw new Error('Unknown garment patch')
  }
}

import { readFileSync, writeFileSync } from 'node:fs'
const bytes = readFileSync(process.argv[2])
const [n, count] = new Uint32Array(bytes.buffer, bytes.byteOffset, 2)
const records = new Uint16Array(bytes.buffer, bytes.byteOffset + 12 + n * 12, count * 4)
const uv = new Float32Array(count * 2)
for (let i = 0; i < count; i++) {
  const [, chart, u, v] = records.subarray(i * 4, i * 4 + 4)
  uv.set(atlasPoint(chart - 16, u / 65535, v / 65535), i * 2)
}
writeFileSync(process.argv[3], new Uint8Array(uv.buffer))
