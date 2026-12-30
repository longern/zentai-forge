import { readFileSync, writeFileSync, mkdirSync } from 'node:fs'
import { createTemplate, type V3 } from '../src/engine/mesh.ts'
import { width, height } from '../src/engine/atlas.ts'
import regions from '../src/engine/regions.json' with { type: 'json' }
import measurements from '../src/engine/landmarks.json' with { type: 'json' }
import { pattern } from '../src/simulation/pattern.ts'
import {
  nextCorner,
  uncovered,
  onSheet,
  panelCenter,
  panelEdges,
  edgePoint,
  type Cut,
  type Panel,
} from '../src/cut/mapping.ts'
import { traces } from '../src/cut/traces.ts'
import { encodeCut } from '../src/cut/file.ts'

const groups = [
  {
    id: 'M',
    title: '前头套、前身与双腿',
    detail: '平铺照里的胸中线、膝前和脚背都能与中央片对上。上端接前头套，裆下分成两条腿。',
    clue: '两侧翼片可能绕到臀后。腰侧和裆部被遮挡，接缝走向仍待确认。',
    at: [587, 635],
  },
  {
    id: 'A',
    title: '衣袖与手背',
    detail: '肩头、前臂和腕口与平铺照的顺序一致。末端的四个圆凸与 C 片的指端相对。',
    clue: '从腋下量到腕口，两条袖边约 290 和 284 像素，推测向内合成袖筒。',
    at: [177, 318],
  },
  {
    id: 'B',
    title: '脚底与后跟（推测）',
    detail: '圆头朝脚尖，收腰处对应足弓，另一端可能上翻包住脚跟。',
    clue: '平铺照只露出脚背。此片长约 256 像素，轮廓近似足底，趾跟方向仍需核对。',
    at: [400, 257],
  },
  {
    id: 'C',
    title: '手掌与四指内侧',
    detail: '独立掌片的四个圆凸朝上，缝合时与 A 片向下的指端相对。',
    clue: '指端形状相近。原图看不清指缝的裁口深度和拇指开口。',
    at: [357, 565],
  },
  {
    id: 'D',
    title: '拇指补片（推测）',
    detail: '平铺照能看到分开的拇指。A 和 C 各有四个指端，小片可能对折包住拇指。',
    clue: '看不到虎口缝线，尚不能确定这一小片的用途。需核对手套翻面照。',
    at: [111, 760],
  },
  {
    id: 'E',
    title: '后头套、后颈与后背',
    detail: '上端圆弧接后脑，窄处过后颈，侧面凹口可能接袖山。两条较直的边在背中合拢。',
    clue: 'E 上端弧长约 158 像素，M 头顶半弧约 163 像素，可能配对，尚缺背面照。',
    at: [149, 1225],
  },
]
// Highlight only matching outer arcs. The inset construction lines aren't
// dimensioned in the reference, so these do not belong in any print export.
const pairs = [
  'M587 106.5 C534 106.5 498 160 484 217 M50 924 C49 913 56 902 71 904 L132 916 C153 920 166 936 168 961',
  'M51 243 C62 284 68 327 75 403L80 440C85 463 92 490 109 525 M252 521C260 479 259 445 263 403C268 359 289 293 305 243',
  'M304 1383C283 1408 342 1455 380 1458C406 1460 444 1433 466 1416 M341 221C338 193 358 167 375 167C387 167 400 177 413 192',
  'M122 613C110 638 113 669 137 673C139 688 150 691 160 687C166 703 184 704 192 689C205 693 214 685 215 673C228 669 235 647 230 622 M296 571C297 545 302 526 318 522C320 507 331 497 346 498C351 493 357 489 365 489C378 489 389 499 391 507C414 511 414 533 414 555',
  '',
]

const mesh = await (
  await createTemplate(readFileSync('public/garment.bin').buffer as ArrayBuffer)
)({})
const model = pattern(mesh)
const panels = Object.entries(regions).map(([id, outline]): Panel => {
  const i = groups.findIndex((p) => id.split('-')[0] === p.id)
  const { title, detail, clue, at } = groups[i]
  const arc = pairs[i === 5 ? 0 : i]
  let x = true
  const mirror = arc.replace(/[\d.]+/g, (n) => ((x = !x) ? n : String(1174 - Number(n))))
  const right = id.endsWith('-R')
  const candidate = arc ? (right ? mirror : id === 'M' ? arc + ' ' + mirror : arc) : undefined
  return {
    id,
    title,
    detail,
    clue,
    outline,
    traces: traces[id as keyof typeof traces],
    candidate,
    at: [right ? 1174 - at[0] : at[0], at[1]],
  }
})
const piece = Uint16Array.from(model.island, (i) =>
  panels.findIndex((p) => p.id === model.pieces[i].name),
)
const body = Uint16Array.from(model.triangles)
const uv = Float32Array.from(
  { length: body.length * 2 },
  (_, i) => mesh.uv[2 * mesh.index[i >> 1] + (i % 2)],
)
const cut: Cut = {
  name: 'ZF-Atlas-6',
  width,
  height,
  panels,
  body,
  uv,
  piece,
  pairs: panelEdges(body, piece),
  points: [],
}

// Freeze the anatomical edge and interpolation, not the position in this size.
const rings = {
  chest: '胸围',
  waist: '腰围',
  hip: '臀围',
  neck: '颈围',
  head: '头围',
  elbow: '肘围',
  wrist: '腕围',
  thigh: '大腿围',
  knee: '膝围',
  calf: '小腿围',
  ankle: '踝围',
} as const
for (const key of Object.keys(rings) as (keyof typeof rings)[]) {
  const loop = mesh.guides[key]
  const index = loop.reduce((best, p, i) => (p[2] > loop[best][2] ? i : best), 0)
  const [a, b, t] = measurements.landmarks[key][index]
  const face = piece.findIndex((_, f) => {
    const ids = body.subarray(3 * f, 3 * f + 3)
    return ids.includes(a) && ids.includes(b)
  })
  if (face === -1) throw Error(key + ' is not on an edge')
  const bary = Array.from(body.slice(3 * face, 3 * face + 3), (v) =>
    v === a ? 1 - t : v === b ? t : 0,
  ) as V3
  cut.points.push({ id: key, label: rings[key] + '前点', face, bary })
}
panels.forEach((p, i) =>
  cut.points.push({
    id: 'panel.' + p.id,
    label: p.id + ' · 片内参考点',
    ...panelCenter(cut, i),
  }),
)
// One reproducible example on each group of shared edges. Prefer a long
// edge to keep the two endpoints away from numerical slivers in the atlas.
const joins = new Map<string, { edge: number; length: number }>()
for (let i = 0; i < cut.pairs.length; i += 2) {
  const edge = cut.pairs[i],
    other = cut.pairs[i + 1]
  const key = [edge, other]
    .map((c) => panels[piece[Math.floor(c / 3)]].id)
    .sort()
    .join(' / ')
  const next = nextCorner(edge)
  const length = Math.hypot(uv[edge * 2] - uv[next * 2], uv[edge * 2 + 1] - uv[next * 2 + 1])
  if (length > (joins.get(key)?.length ?? 0)) joins.set(key, { edge, length })
}
for (const [label, { edge }] of joins)
  cut.points.push({
    id: 'join.' + edge,
    label: label + ' 共边',
    ...edgePoint(edge),
  })
const file = await encodeCut(cut, mesh)
mkdirSync('public/cuts', { recursive: true })
writeFileSync('public/cuts/ZF-Atlas-6.zfcut', file)
console.log(
  cut.name,
  panels.length,
  'panels,',
  cut.pairs.length / 2,
  'edge pairs,',
  cut.points.length,
  'points,',
  file.length,
  'bytes',
)

// A small interchange example. The sleeve, palm and thumb retain the same
// surface addresses, with different panel indices and a cropped atlas.
const subset = panels.filter((p) => ['A-L', 'C-L', 'D-L'].includes(p.id))
const sleeve: Cut = {
  name: 'ZF-Sleeve',
  width: 460,
  height: 900,
  panels: subset,
  body,
  uv: new Float32Array(uv.length),
  piece: Uint16Array.from(piece, (id) =>
    subset.indexOf(panels[id]) < 0 ? uncovered : subset.indexOf(panels[id]),
  ),
  points: [],
  pairs: new Uint32Array(),
}
for (let f = 0; f < sleeve.piece.length; f++) {
  if (sleeve.piece[f] === uncovered) continue
  for (let k = f * 6; k < f * 6 + 6; k++)
    sleeve.uv[k] = uv[k] * (k % 2 ? height / sleeve.height : width / sleeve.width)
}
sleeve.pairs = panelEdges(body, sleeve.piece)
sleeve.points = cut.points.filter(
  (p) =>
    sleeve.piece[p.face] !== uncovered &&
    (!p.id.startsWith('join.') || onSheet(sleeve, p).length > 1),
)
writeFileSync('public/cuts/ZF-Sleeve.zfcut', await encodeCut(sleeve, mesh))
