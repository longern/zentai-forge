import { ChevronLeft, ChevronRight, X } from 'lucide-preact'
import { canvas, regionList, type Artwork } from '../engine/art'

export const panels = [
  {
    id: 'M',
    title: '前头套、前身与双腿',
    detail: '平铺照里的胸中线、膝前和脚背都能与中央片对上。上端接前头套，裆下分成两条腿。',
    clue: '两侧翼片可能绕到臀后。腰侧和裆部被遮挡，接缝走向仍待确认。',
    yaw: -0.25,
    at: [587, 635],
  },
  {
    id: 'A',
    title: '衣袖与手背',
    detail: '肩头、前臂和腕口与平铺照的顺序一致。末端的四个圆凸与 C 片的指端相对。',
    clue: '从腋下量到腕口，两条袖边约 290 和 284 像素，推测向内合成袖筒。',
    yaw: -0.7,
    at: [177, 318],
  },
  {
    id: 'B',
    title: '脚底与后跟（推测）',
    detail: '圆头朝脚尖，收腰处对应足弓，另一端可能上翻包住脚跟。',
    clue: '平铺照只露出脚背。此片长约 256 像素，轮廓近似足底，趾跟方向仍需核对。',
    yaw: 2.65,
    at: [400, 257],
  },
  {
    id: 'C',
    title: '手掌与四指内侧',
    detail: '独立掌片的四个圆凸朝上，缝合时与 A 片向下的指端相对。',
    clue: '指端形状相近。原图看不清指缝的裁口深度和拇指开口。',
    yaw: 0.64,
    at: [357, 565],
  },
  {
    id: 'D',
    title: '拇指补片（推测）',
    detail: '平铺照能看到分开的拇指。A 和 C 各有四个指端，小片可能对折包住拇指。',
    clue: '看不到虎口缝线，尚不能确定这一小片的用途。需核对手套翻面照。',
    yaw: -0.35,
    at: [111, 760],
  },
  {
    id: 'E',
    title: '后头套、后颈与后背',
    detail: '上端圆弧接后脑，窄处过后颈，侧面凹口可能接袖山。两条较直的边在背中合拢。',
    clue: 'E 上端弧长约 158 像素，M 头顶半弧约 163 像素，可能配对，尚缺背面照。',
    yaw: Math.PI,
    at: [149, 1225],
  },
]
export function guideTexture(index: number): Artwork {
  const surface = canvas(1200, 1600),
    g = surface.getContext('2d')!
  g.fillStyle = '#d1d8e4'
  g.fillRect(0, 0, 1200, 1600)
  g.fillStyle = '#126cf5'
  for (const [key, d] of regionList) if (key.startsWith(panels[index].id)) g.fill(new Path2D(d))
  return { canvas: surface, name: '版型对照' }
}
// Highlight only matching outer arcs. The inset construction lines aren't
// dimensioned in the reference, so these do not belong in any print export.
const pairs = [
  'M587 106.5 C534 106.5 498 160 484 217 M50 924 C49 913 56 902 71 904 L132 916 C153 920 166 936 168 961',
  'M51 243 C62 284 68 327 75 403L80 440C85 463 92 490 109 525 M252 521C260 479 259 445 263 403C268 359 289 293 305 243',
  'M304 1383C283 1408 342 1455 380 1458C406 1460 444 1433 466 1416 M341 221C338 193 358 167 375 167C387 167 400 177 413 192',
  'M122 613C110 638 113 669 137 673C139 688 150 691 160 687C166 703 184 704 192 689C205 693 214 685 215 673C228 669 235 647 230 622 M296 571C297 545 302 526 318 522C320 507 331 497 346 498C351 493 357 489 365 489C378 489 389 499 391 507C414 511 414 533 414 555',
  '',
]
export function PatternGuide({
  index,
  choose,
  close,
}: {
  index: number
  choose: (i: number) => void
  close: () => void
}) {
  const item = panels[index]
  const edges = pairs[index === 5 ? 0 : index]
  return (
    <div class="pattern">
      <header class="panel-title">
        <h1>版型对照</h1>
        <button class="exit-pattern" onClick={close} aria-label="关闭版型对照">
          <X size={19} />
        </button>
      </header>
      <div class="map-inner">
        <svg viewBox="25 84 1120 1400" aria-label="点选图中的裁片，查看在身体上的位置" class="map">
          {regionList.map(([key, d]) => {
            const i = panels.findIndex((row) => key.startsWith(row.id))
            const { id, at, title } = panels[i]
            return (
              <g
                key={key}
                tabIndex={key.endsWith('-R') ? -1 : 0}
                role="button"
                aria-label={key + ' ' + title}
                aria-pressed={index === i}
                onClick={() => choose(i)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault()
                    choose(i)
                  }
                }}
              >
                <path d={d} />
                <text x={key.endsWith('-R') ? 1174 - at[0] : at[0]} y={at[1]} dy=".35em">
                  {id}
                </text>
              </g>
            )
          })}
          {edges && (
            <g class="pair-lines">
              <path d={edges} />
              <path d={edges} transform="translate(1174 0) scale(-1 1)" />
            </g>
          )}
        </svg>
        <div class="map-detail">
          <header>
            <b>
              {item.id} · {item.title}
            </b>
            <div>
              <button aria-label="上一片" onClick={() => choose((index + 5) % 6)}>
                <ChevronLeft size={17} />
              </button>
              <button aria-label="下一片" onClick={() => choose((index + 1) % 6)}>
                <ChevronRight size={17} />
              </button>
            </div>
          </header>
          <p>{item.detail}</p>
          <p>{item.clue}</p>
          <small>
            {edges ? '橙线标记候选配对边。' : ''}原图内线可能是缝合线，图中只量了外轮廓，不能据此裁剪。
          </small>
        </div>
      </div>
    </div>
  )
}
