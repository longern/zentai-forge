// Hand-traced in the 1200 × 1600 source sheet, in the same coordinates as
// regions.json. Only thin inset strokes are represented; colour transitions,
// the printed motif and the overprint are not construction geometry.
import type regions from '../engine/regions.json'

export const traceKinds = ['visible', 'marks', 'inferred'] as const
export type TraceKind = (typeof traceKinds)[number]
export type Traces = Partial<Record<TraceKind, string>>
export type SheetTraces = Record<keyof typeof regions, Traces>

// Paired outlines share the reference's x=587 axis, not the canvas centre.
// Both copies use the same local geometry where both strokes are readable.
// Missing portions remain separate even if the opposite side is legible.
function reflect(d: string) {
  let i = 0
  return d.replace(/[\d.]+/g, (v) => (i++ % 2 ? v : String(1174 - Number(v))))
}
function both(d: string) {
  return d + ' ' + reflect(d)
}

// Centre panel. Split where the circular overprint crosses the neck, the
// waist and the legs. The pale toe transition cannot be traced reliably.
const hood =
  'M587 125 C543 125 515 159 501 222 L558 253 C541 260 528 274 520 295 C537 312 537 340 537 374 C537 404 523 428 510 445'
const armhole = 'M491 468 C483 494 471 510 445 521 C465 575 478 633 473 681'
const wing = 'M361 702 L301 725 C289 760 275 790 255 815 M219 852 L189 884 L232 917'
const shank =
  'M292 1019 C300 1038 307 1054 311 1069 C315 1083 311 1094 310 1109 M309 1157 C313 1207 305 1233 312 1265 C321 1302 324 1316 317 1340 M501 1158 C507 1206 501 1249 498 1283 C495 1318 492 1341 481 1362'

const obscured = [
  'M510 445 L491 468',
  'M473 681 L470 704 L423 790 L377 696 L361 702',
  'M255 815 C245 828 233 840 219 852',
  'M232 917 C261 947 276 982 292 1019',
  'M310 1109 C309 1127 309 1141 309 1157',
  'M317 1340 C312 1361 317 1373 325 1384 C314 1403 350 1438 381 1438 C417 1438 463 1385 481 1362',
  'M501 1158 C500 1124 499 1104 502 1085 C506 1063 512 1039 518 1014',
  'M518 1014 C530 964 543 905 558 868 C566 849 578 840 587 840',
]
// The crotch is occluded. The proposed curve stays on the fabric side of the V.
const centre: Traces = {
  visible: both([hood, armhole, wing, shank].join(' ')),
  inferred: both(obscured.join(' ')),
}

const sleeve = [
  'M165 146 C148 143 129 141 115 146 C110 187 96 215 70 230 C84 286 93 350 99 407 C103 453 117 501 129 526 L120 552 C142 551 145 560 140 575',
  'M193 151 C210 158 228 170 240 184 C227 207 251 225 291 229 C273 279 252 347 244 407 C238 461 238 497 229 518 L239 551 C219 548 211 559 215 575',
].join(' ')
const sleeveGap = 'M165 146 C175 147 185 149 193 151'
const fingers = [
  'M150 616 L152 611 L154 616 M168 618 L170 613 L172 618 M187 617 L189 612 L191 617',
  'M130 649 C132 652 135 652 137 649 M151 664 C153 667 156 667 158 664 M172 672 C174 675 178 675 180 672 M196 661 C198 664 201 664 203 661',
].join(' ')
const sole =
  'M375 183 C360 194 354 210 359 234 C365 263 388 289 388 324 C388 350 378 375 361 394 C380 400 405 404 427 406 C422 361 421 306 423 252 C424 226 404 202 375 183 Z'
// A hand has short registration marks, not a continuous four-finger cut.
const palm =
  'M318 543 C319 540 322 539 325 541 M337 520 C340 516 343 516 345 518 M361 511 C364 508 367 508 369 511 M389 527 C392 524 395 525 397 529'
const webs = 'M337 574 L339 579 L341 574 M357 565 L359 570 L361 565 M377 571 L379 576 L381 571'
const thumb =
  'M78 759 L95 723 C100 714 107 717 111 734 C116 717 122 714 128 723 L144 759 C144 780 131 796 111 796 C92 796 78 781 78 759 Z'
const back = [
  'M69 922 C67 966 111 1047 109 1102 C107 1148 97 1175 99 1211 L99 1262 C99 1307 87 1353 73 1389 L174 1389',
  'M174 1389 C163 1333 177 1311 196 1276 L217 1240 C223 1230 218 1223 211 1212 L173 1156 L215 1110',
  'M215 1110 C149 1091 158 999 148 958 C145 941 139 936 130 934 L69 922',
].join(' ')

export const traces: SheetTraces = {
  M: centre,
  'A-L': { visible: sleeve, inferred: sleeveGap, marks: fingers },
  'A-R': {
    visible: reflect(sleeve),
    inferred: reflect(sleeveGap),
    marks: reflect(fingers),
  },
  'B-L': { visible: sole },
  'B-R': { visible: reflect(sole) },
  'C-L': { marks: webs, inferred: palm },
  'C-R': { marks: reflect(palm + ' ' + webs) },
  'D-L': { visible: thumb },
  'D-R': { visible: reflect(thumb) },
  'E-L': { visible: back },
  'E-R': { visible: reflect(back) },
}
