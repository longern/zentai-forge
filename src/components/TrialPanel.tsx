import { useEffect, useMemo, useRef, useState } from 'preact/hooks'
import SectionGauge from './SectionGauge'
import { ChevronLeft, ChevronRight, FileDown } from 'lucide-preact'
import type { Probe } from '../simulation/sewn/probe'
import type { Trial } from '../simulation/sewn/trial'
import type { Frame } from '../simulation/sewn/frames'
import { parts, type Pattern } from '../simulation/pattern'
import { mandrelProbe } from '../simulation/sewn/mandrel'
import { fields } from '../engine/measurements'
import { download } from '../engine/art'
import { drawGuides, guidePaths } from '../print/guides'
import { trialGLB } from '../simulation/sewn/glb'
import { trialFile } from '../simulation/sewn/export'
import { bandStatus, widthBounds } from '../simulation/sewn/criteria'
import { pieceColor, seamName, panelNames, seamPlacement } from '../simulation/sewn/labels'
import { label } from '../simulation/sewn/fit'
import { Allowance, CutSummary, useAllowance } from './Allowance'
import type { CuttingPlan } from '../simulation/sewn/allowance'
import { nearestEdge } from '../simulation/sewn/nearestEdge'
import { allowanceBand, polyline } from '../print/cutting'
import regions from '../engine/regions.json' with { type: 'json' }
import { referenceSpacingPx } from '../simulation/sewn/sourceMargin'

const pct = (x: number) => (x * 100).toFixed(1) + '%'
const mm = (x: number) => x.toFixed(1)
type Props = {
  p: Pattern
  result: Trial
  selected: number
  select: (i: number) => void
  pin: Probe
  fraction: number
  scrub: (t: number) => void
  locate: (i: number, t: number) => void
  compare?: Trial
  frame?: Frame
  seek: (position: number) => void
  expandPanel: () => void
}

// Paired close-ups at the same physical scale. Read the actual station on
// each lip so dart returns and nearby finger tips cannot swap at a corner.
function Loupe({
  result,
  selected,
  pin,
  plan,
}: Pick<Props, 'result' | 'selected' | 'pin'> & { plan?: CuttingPlan }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const { block, paper, report } = result
  const rims = useMemo(
    () =>
      block.seams.map(({ points }) =>
        [0, 1].map((side) => {
          const path = new Path2D()
          path.moveTo(paper[2 * points[side]], paper[2 * points[side] + 1])
          for (let j = side + 2; j < points.length; j += 2)
            path.lineTo(paper[2 * points[j]], paper[2 * points[j] + 1])
          return path
        }),
      ),
    [block, paper],
  )
  useEffect(() => {
    const ctx = canvas.current?.getContext('2d')
    if (!ctx || !pin) return
    const q = block.seams[selected].points
    ctx.clearRect(0, 0, 720, 200)
    const seam = report.seams.runs[selected]
    pin.paper.forEach(([x, y], side) => {
      const ink = side ? '#b53682' : '#007aff'
      ctx.save()
      ctx.translate(180 + side * 360, 100)
      ctx.beginPath()
      ctx.rect(-176, -100, 352, 200)
      ctx.clip()
      ctx.fillStyle = 'white'
      ctx.fill()
      ctx.save()
      const name = side ? seam.b : seam.a
      const piece = plan?.pieces.find((p) => p.name === name)
      const edge = piece && nearestEdge([x, y], piece.cut)
      const scale = Math.min(3.2, 78 / Math.max(1, plan?.widthMm ?? 1))
      ctx.scale(scale, scale)
      ctx.translate(-x, -y)
      ctx.lineJoin = ctx.lineCap = 'round'
      if (piece && edge && plan) {
        ctx.fillStyle = edge.distance > plan.widthMm + 1 ? '#ffecd2' : '#ccf1e9'
        ctx.fill(allowanceBand(piece.net, piece.cut), 'evenodd')
        ctx.strokeStyle = '#142f45'
        ctx.lineWidth = 3.5 / scale
        ctx.stroke(polyline(piece.cut))
        ctx.strokeStyle = '#00846c'
        ctx.beginPath()
        ctx.moveTo(x, y)
        ctx.lineTo(...edge.at)
        ctx.stroke()
      }
      ctx.strokeStyle = '#b8c4d0'
      ctx.lineWidth = 1.1
      rims.forEach((arcs, i) =>
        arcs.forEach((p, j) => {
          const run = report.seams.runs[i]
          if ((j ? run.b : run.a) === name) ctx.stroke(p)
        }),
      )
      ctx.lineWidth = 5 / scale
      ctx.lineCap = 'butt'
      ctx.setLineDash([11 / scale, 5 / scale])
      ctx.strokeStyle = ink
      ctx.stroke(rims[selected][side])
      ctx.restore()
      const j = 2 * pin.interval + side,
        i = 2 * q[j - 2],
        k = 2 * q[j]
      ctx.save()
      ctx.rotate(Math.atan2(paper[k + 1] - paper[i + 1], paper[k] - paper[i]))
      ctx.beginPath()
      ctx.moveTo(23, -10)
      ctx.lineTo(36, 0)
      ctx.lineTo(23, 10)
      ctx.strokeStyle = ink
      ctx.lineWidth = 5
      ctx.stroke()
      ctx.restore()
      ctx.beginPath()
      ctx.arc(0, 0, 12, 0, 2 * Math.PI)
      ctx.fillStyle = '#ff7620'
      ctx.fill()
      ctx.lineWidth = 4
      ctx.strokeStyle = 'white'
      ctx.stroke()
      ctx.font = 'bold 26px system-ui'
      ctx.lineWidth = 7
      ctx.strokeText(name, -160, -60)
      ctx.fillStyle = ink
      ctx.fillText(name, -160, -60)
      if (edge && plan) {
        ctx.textAlign = 'right'
        ctx.font = '600 24px system-ui'
        ctx.fillStyle = edge.distance > plan.widthMm + 1 ? '#ab5700' : '#007362'
        const text = mm(edge.distance) + ' mm'
        ctx.strokeText(text, 159, 82)
        ctx.fillText(text, 159, 82)
      }
      ctx.restore()
    })
  }, [block, paper, selected, report, rims, pin, plan])
  return (
    <canvas
      class="sew-loupe"
      width={720}
      height={200}
      ref={canvas}
      aria-label="两侧缝点局部放大，箭头指向缝线终点"
    />
  )
}

function Map({
  result,
  selected,
  select,
  pin,
  plan,
  original,
}: Pick<Props, 'result' | 'selected' | 'select' | 'pin'> & {
  plan?: CuttingPlan
  original: boolean
}) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const { block: b, report } = result
  const paper = useMemo(() => {
    if (!plan) return result.paper
    const xy = result.paper.slice()
    for (let i = 0; i < b.triangles.length; i++) {
      const id = b.triangles[i] * 2
      const [dx, dy] = plan.pieces[b.panel[Math.floor(i / 3)]].shift
      xy[id] = result.paper[id] + dx
      xy[id + 1] = result.paper[id + 1] + dy
    }
    return xy
  }, [plan, b, result])
  const px = report.mmPerPixel
  useEffect(() => {
    const ctx = canvas.current?.getContext('2d')
    if (!ctx) return
    ctx.clearRect(0, 0, 1200, 1600)
    const points = (i: number) => [paper[2 * i] / px, paper[2 * i + 1] / px] as const
    const faces = b.panels.map(() => new Path2D())
    for (let j = 0; j < b.triangles.length; j += 3) {
      const d = faces[b.panel[j / 3]]
      d.moveTo(...points(b.triangles[j]))
      d.lineTo(...points(b.triangles[j + 1]))
      d.lineTo(...points(b.triangles[j + 2]))
      d.closePath()
    }
    faces.forEach((shape, i) => {
      const id = b.panels[i]
      ctx.fillStyle = pieceColor[id[0]] + '28'
      ctx.fill(shape)
    })
    if (plan)
      for (const piece of plan.pieces) {
        ctx.save()
        ctx.scale(1 / px, 1 / px)
        ctx.translate(...piece.shift)
        ctx.fillStyle = '#bceade'
        ctx.fill(allowanceBand(piece.net, piece.cut), 'evenodd')
        ctx.strokeStyle = '#142f45'
        ctx.lineWidth = 2.1 * px
        ctx.stroke(polyline(piece.cut))
        ctx.fillStyle = '#e88826'
        ctx.beginPath()
        for (const { id } of piece.extra) {
          const x = result.paper[2 * id],
            y = result.paper[2 * id + 1]
          ctx.moveTo(x + 2.6 * px, y)
          ctx.arc(x, y, 2.6 * px, 0, 2 * Math.PI)
        }
        ctx.fill()
        ctx.restore()
      }
    if (original) {
      ctx.save()
      ctx.globalAlpha = 0.7
      ctx.strokeStyle = '#788291'
      ctx.lineWidth = 2.8
      ctx.stroke(new Path2D(Object.values(regions).join(' ')))
      drawGuides(ctx, guidePaths(), true, 3.2)
      ctx.restore()
    }
    ctx.lineCap = ctx.lineJoin = 'round'
    const trace = (i: number, side: number, stroke: string, size: number) => {
      const q = b.seams[i].points
      ctx.strokeStyle = stroke
      ctx.lineWidth = size
      ctx.beginPath()
      ctx.moveTo(...points(q[side]))
      for (let j = 2 + side; j < q.length; j += 2) ctx.lineTo(...points(q[j]))
      ctx.stroke()
    }
    ctx.lineCap = 'butt'
    ctx.setLineDash([7, 3])
    report.seams.runs.forEach((_, i) => {
      for (const side of [0, 1]) trace(i, side, selected === -1 ? '#0069c7' : '#62748b', 2.5)
    })
    ctx.setLineDash([])
    faces.forEach((_, i) => {
      const key = b.panels[i],
        t = b.triangles
      let x = 0,
        y = 0,
        n = 0
      for (let j = 0; j < t.length; j += 3)
        if (b.panel[j / 3] === i) {
          x += paper[t[j] * 2]
          y += paper[t[j] * 2 + 1]
          n++
        }
      // Put the label on a face rather than in empty space between legs.
      let id = 0,
        d = Infinity
      for (let j = 0; j < t.length; j += 3)
        if (b.panel[j / 3] === i) {
          const v = t[j]
          const dist = Math.hypot(paper[2 * v] - x / n, paper[2 * v + 1] - y / n)
          if (dist < d) {
            id = v
            d = dist
          }
        }
      ctx.textAlign = 'center'
      ctx.textBaseline = 'middle'
      ctx.font = 'bold 36px system-ui'
      ctx.fillStyle = '#223a5e'
      ctx.fillText(key, ...points(id))
    })
    if (selected < 0) return
    for (const side of [0, 1]) {
      const color = side ? '#bd3c91' : '#007aff'
      trace(selected, side, 'white', 7)
      trace(selected, side, color, 5)
      const q = b.seams[selected].points
      ctx.fillStyle = color
      ctx.beginPath()
      ctx.arc(...points(q[side]), 13, 0, Math.PI * 2)
      ctx.fill()
      const [x, y] = points(q[q.length - 2 + side])
      ctx.fillRect(x - 11, y - 11, 22, 22)
    }
  }, [result, selected, plan, paper, original])
  function nearest(ev: MouseEvent) {
    const rect = canvas.current!.getBoundingClientRect()
    const x = ((ev.clientX - rect.left) / rect.width) * 1200 * px,
      y = ((ev.clientY - rect.top) / rect.height) * 1600 * px
    let best = 48 * px,
      id = -1
    b.seams.forEach(({ points: q }, i) => {
      for (let j = 2; j < q.length; j++) {
        const a = q[j - 2] * 2,
          c = q[j] * 2
        const u = paper[c] - paper[a],
          v = paper[c + 1] - paper[a + 1],
          h = x - paper[a],
          k = y - paper[a + 1]
        const t = Math.max(0, Math.min(1, (h * u + k * v) / (u * u + v * v)))
        const d = Math.hypot(h - u * t, k - v * t)
        if (d < best) {
          id = i
          best = d
        }
      }
    })
    select(id === selected ? -1 : id)
  }
  return (
    <div class="sewn-sheet">
      <canvas
        width="1200"
        height="1600"
        class="grade-map"
        ref={canvas}
        onClick={nearest}
        aria-label="净样与缝线，点选缝边可定位模型"
      />
      {pin?.paper.map(([x, y], i) => {
        const j = b.seams[selected].points[i] * 2
        return (
          <i
            key={i}
            style={{
              left: (x + paper[j] - result.paper[j]) / (px * 12) + '%',
              top: (y + paper[j + 1] - result.paper[j + 1]) / (px * 16) + '%',
            }}
          />
        )
      })}
    </div>
  )
}

export default function TrialPanel({
  p,
  result,
  selected,
  select,
  pin,
  fraction,
  scrub,
  locate,
  compare,
  frame,
  seek,
  expandPanel,
}: Props) {
  const { report: r } = result,
    { runs } = r.seams
  const seam = runs[selected],
    bad = r.failures
  const project = useMemo(() => mandrelProbe(p), [p])
  const [gaugesVisible, showGauges] = useState(false)
  const [allowance, setAllowance] = useState(6)
  const [original, showOriginal] = useState(false)
  const spacing = original ? referenceSpacingPx() : undefined
  const { plan, error: allowanceError } = useAllowance(result, allowance)
  const viewer = useRef<HTMLElement>(null)
  const seamTitle = useRef<HTMLHeadingElement>(null)
  const viewing = Boolean(frame)
  useEffect(() => {
    if (!viewing) return
    const header = viewer.current,
      panel = header?.closest('.panel-scroll')
    if (header && panel)
      panel.scrollTop += header.getBoundingClientRect().top - panel.getBoundingClientRect().top - 8
  }, [viewing, result])
  const hit = pin && project(pin.closedCm.map((x) => 10 * x))
  const width = widthBounds(r.sheetWidthCm, r.rings)
  const conflict = r.originalScaleConflict
  const grades = [...r.initialRings.map((v) => ({ ...v, side: '' })), ...r.initialBands]
  const supported = r.backingKPaPerMm > 0
  const otherFailed = compare && !compare.report.digitalPass
  const filename =
    'Zentai-' +
    r.template +
    '-' +
    r.fabric +
    '-' +
    r.mode +
    (r.adjustment ? '-revised' : '') +
    (supported ? '-supported' : '-contact') +
    '-trial'
  const saveModel = () => {
    download(new Blob([trialGLB(result)], { type: 'model/gltf-binary' }), filename + '.glb')
  }
  const save = () => {
    download(
      new Blob(
        [
          JSON.stringify({
            ...trialFile(p, result),
            ...(plan
              ? {
                  note: '数字试缝，缝份和排料另见 cutting。未标定印宽和人体压强，无出血与穿脱结构。',
                  cutting: {
                    ...plan,
                    units: 'mm',
                    placement:
                      '每片 net 和 cut 均在原纸样坐标。排料和 PNG 使用两者加 shift 后的坐标。extra 是需复核分剪的净线点。',
                  },
                }
              : {}),
          }),
        ],
        {
          type: 'application/json',
        },
      ),
      filename + '.json',
    )
  }
  return (
    <>
      {frame && (
        <section ref={viewer} class="sew-playback" aria-label="查看合缝路径">
          <div>
            <b>{frame.label}</b>
            <span>
              {pin ? '此处' : '最大'}缝隙 {(pin?.shownGap ?? frame.gap).toFixed(2)} mm
            </span>
          </div>
          <input
            type="range"
            min="0"
            max={frame.keyframes.length - 1}
            step=".01"
            aria-label="合缝进度"
            aria-valuetext={frame.label}
            value={frame.position}
            onInput={(e) => seek(+e.currentTarget.value)}
          />
          <div role="group" aria-label="合缝阶段">
            {frame.keyframes.map((title, i) => (
              <button
                key={title}
                type="button"
                aria-pressed={frame.position === i}
                onClick={() => seek(i)}
              >
                {title}
              </button>
            ))}
          </div>
        </section>
      )}
      <h2 class={r.digitalPass && !otherFailed ? 'sew-good' : 'flag'}>
        {r.digitalPass
          ? otherFailed
            ? supported
              ? '仅接触复核未通过'
              : '弹性定位未通过'
            : compare
              ? '两组站姿试缝通过'
              : supported
                ? '弹性定位通过'
                : '仅接触通过'
          : r.mechanicalPass
            ? r.corePass
              ? '颈部或四肢缩量需调整'
              : '缝合通过，躯干缩量需调整'
            : '试缝未通过'}
      </h2>
      <p class="explain">
        {label(r.mode)} · {r.fabric} · 假定图宽 {mm(r.sheetWidthCm)} cm。
        {bad.length ? [...new Set(bad)].join('、') + '。' : ''}
        {!r.corePass && '躯干截线伸长超出范围。'}
        {!r.bandPass && '颈部或四肢有截线超出范围。'}
        {(r.tightAnkles.length > 0 || !!compare?.report.tightAnkles.length) &&
          '踝部整圈伸长超过 18%，已按偏紧例外单列。'}
        {r.bandPass && compare && !compare.report.bandPass && '另一组的颈部或四肢有截线超出范围。'}
        {r.digitalPass && otherFailed && '当前约束通过，另一组尚未通过。'}
        结果仅适用于当前网格和人台站姿。照片还原、实物压强和可生产性未确认。
        {r.history.length > 1 ? '已迭代放码 ' + (r.history.length - 1) + ' 次。' : ''}
        {r.adjustment &&
          `联合调整 ${r.adjustment.rounds.length} 轮，纸样顶点较首次放码最多移动 ${mm(r.adjustment.maxMm)} mm。`}
      </p>
      <div class="metrics seam-metrics">
        <div>
          <strong>{r.seams.gapMax.toFixed(2)}</strong>
          <small>拉合后最大缝隙 mm</small>
        </div>
        <div>
          <strong>{pct(r.closed.peak)}</strong>
          <small>合缝峰值伸长</small>
        </div>
        <div>
          <strong>{pct(r.coverage.near3)}</strong>
          <small>距布面 ≤ 3 mm</small>
        </div>
      </div>
      {compare ? (
        <details class="limits">
          <summary>
            同一纸样复核 ·{' '}
            {r.digitalPass && compare.report.digitalPass ? '两组通过' : '存在未通过项'}
          </summary>
          <table>
            <thead>
              <tr>
                <th>约束</th>
                <th>最大缝隙</th>
                <th>合缝峰值</th>
                <th>筛查</th>
              </tr>
            </thead>
            <tbody>
              {(supported ? [r, compare.report] : [compare.report, r]).map((row) => (
                <tr key={row.backingKPaPerMm}>
                  <th>{row.backingKPaPerMm ? '弹性定位' : '仅接触'}</th>
                  <td>{row.seams.gapMax.toFixed(2)} mm</td>
                  <td>{pct(row.closed.peak)}</td>
                  <td>{row.digitalPass ? '通过' : '未过'}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p>
            两组使用同一张纸样，均以固定分离面防穿透。「仅接触」撤去定位弹簧，保留分离面。两组都未计算摩擦和弯曲。
          </p>
        </details>
      ) : (
        <p class="caption">切到「仅接触」可保留当前净样，撤去弹性定位再测一次。</p>
      )}
      {r.path && (
        <details class="limits">
          <summary>
            合缝路径 ·{' '}
            {r.path.kind === 'unresolved'
              ? '未通过'
              : !r.opening
                ? '待复核'
                : r.path.kind === 'direct'
                  ? '直接合拢'
                  : '分两段合拢'}
          </summary>
          <p>
            {r.opening && (
              <>
                先分开缝边，{r.opening.gaps.stations} 个独立配对点的间距中位数为{' '}
                {r.opening.gaps.medianMm.toFixed(2)} mm。逐段检查两侧缝线在拉合时持续收近。
              </>
            )}
            从拉合到合缝，连续检查布面自交、与人台相交及翻面。
            {r.path.kind === 'staged' &&
              '直线路径未通过。先将两侧缝边合拢，再让相连的布面滑到终点。'}
            {r.path.widthMm != null && <>过渡区沿布面延伸 {r.path.widthMm} mm。</>}
            {r.path.localShiftMm != null && (
              <>为避开相交，中间姿态的局部位移最多为 {r.path.localShiftMm.toFixed(3)} mm。</>
            )}
            {r.path.waypointAdjustmentMm != null && (
              <>为控制过渡区伸长，中间姿态最多调整 {r.path.waypointAdjustmentMm.toFixed(3)} mm。</>
            )}
            {r.path.kind === 'unresolved' && '现有路径无法确认安全通过。'}
          </p>
          {r.path.segments.length > 0 && (
            <table>
              <thead>
                <tr>
                  <th>路径</th>
                  <th>检查面片对</th>
                  <th>未排除</th>
                  <th>峰值伸长</th>
                </tr>
              </thead>
              <tbody>
                {[...(r.opening ? [r.opening] : []), ...r.path.segments].map((segment, i, all) => (
                  <tr key={i}>
                    <th>
                      {i === 0 && r.opening ? '拉合' : i === all.length - 1 ? '合缝' : '并边'}
                    </th>
                    <td>
                      {(segment.self.sweptPairs + segment.body.sweptPairs).toLocaleString('zh-CN')}
                    </td>
                    <td>{segment.self.unresolved + segment.body.unresolved}</td>
                    <td>{pct(segment.peak)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          <p>
            路径以站姿拉合结果反推起点。滑块按几何进度移动，实际车缝顺序、穿脱和过程受力仍需实测。
          </p>
          {r.digitalPass && !frame && (
            <button type="button" class="sew-watch" onClick={() => seek(0)}>
              在 3D 模型中查看
            </button>
          )}
        </details>
      )}
      <h2 ref={seamTitle} tabIndex={-1}>
        缝边对位
      </h2>
      <div class="seam-nav">
        <button
          aria-label="上一段缝线"
          onClick={() => select(selected <= 0 ? runs.length - 1 : selected - 1)}
        >
          <ChevronLeft size={19} />
        </button>
        <select
          class="seam-select"
          value={String(selected)}
          aria-label="试缝段"
          onChange={(e) => select(+e.currentTarget.value)}
        >
          <option value="-1">整件 · {runs.length} 段</option>
          {runs.map((row, i) => (
            <option value={String(i)} key={row.key}>
              {String(i + 1).padStart(2, '0')}　{seamName(row.key)}
            </option>
          ))}
        </select>
        <button aria-label="下一段缝线" onClick={() => select((selected + 1) % runs.length)}>
          <ChevronRight size={19} />
        </button>
      </div>
      <Allowance plan={plan} width={allowance} error={allowanceError} setWidth={setAllowance} />
      {seam ? (
        <div class="sew-detail">
          <div>
            <b>{seam.a}</b> {panelNames[seam.a[0]]}　{mm(seam.left)} mm
          </div>
          <div>
            <b>{seam.b}</b> {panelNames[seam.b[0]]}　{mm(seam.right)} mm
          </div>
          <p class={r.routes.runs[selected].passed ? '' : 'flag'}>
            {seamPlacement(r.routes, selected)}
          </p>
          <p>
            长度差 {pct(seam.mismatch)}，最大缝隙 {seam.gapMax.toFixed(2)}{' '}
            mm。圆点为起点，方点为终点。
          </p>
          {pin && (
            <label class="sew-probe">
              <Loupe result={result} selected={selected} pin={pin} plan={plan} />
              {plan && <span class="edge-caption">放大图标注缝点到本片裁剪线的最短距离。</span>}
              <span>沿缝线 {mm(pin.at)} mm</span>
              <span>拉合时此处缝隙 {pin.gap.toFixed(2)} mm</span>
              <input
                type="range"
                aria-label="沿缝线查看对位点"
                min="0"
                max="1000"
                value={Math.round(fraction * 1000)}
                onInput={(e) => scrub(e.currentTarget.valueAsNumber / 1000)}
              />
              {hit && (
                <>
                  <span>合缝后靠近{parts[hit.zone]}</span>
                  <span>距人台 {hit.distanceMm.toFixed(2)} mm</span>
                </>
              )}
            </label>
          )}
          <button class="text-btn" onClick={() => select(-1)}>
            显示整件
          </button>
        </div>
      ) : (
        <p class="explain">
          {seamPlacement(r.routes, -1)}点选缝线可放大对应部位。左右按纸样方向标记。
        </p>
      )}
      <Map
        result={result}
        selected={selected}
        select={select}
        pin={pin}
        plan={plan}
        original={original}
      />
      <button class="show-trace" aria-pressed={original} onClick={() => showOriginal(!original)}>
        {original ? '隐藏原图细线' : '叠加原图细线'}
      </button>
      <p class="caption">
        {pin && '两个橙点对应模型上的同一位置。'}
        {spacing?.median != null && (
          <>
            原图灰色外缘和内线保留原坐标，橙色虚线为推断。可见内线到外缘的中位间距约{' '}
            {mm(spacing.median)} 像素，按此图宽约 {mm(spacing.median * r.mmPerPixel)}{' '}
            mm，可能含印花出血。
          </>
        )}
        缝点移动中位数 {r.change.median.toFixed(2)} mm，最大 {mm(r.change.max)} mm。
      </p>
      {plan && <CutSummary key={filename + '-' + plan.widthMm} plan={plan} filename={filename} />}
      <h2>躯干截线 · mm</h2>
      <table>
        <thead>
          <tr>
            <th>位置</th>
            <th>原净线</th>
            <th>试样</th>
            <th>合缝</th>
            <th>伸长</th>
          </tr>
        </thead>
        <tbody>
          {r.rings.map((row) => (
            <tr key={row.key}>
              <th>{fields[row.key][0]}</th>
              <td>{mm(row.raw)}</td>
              <td>{mm(row.relaxed)}</td>
              <td>{mm(row.worn)}</td>
              <td>{pct(row.extension)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p class="caption">
        在合缝模型上水平截取，回算每片的纸面长度。整圈平均伸长的筛查范围暂设为 5% 至 18%。
      </p>
      {r.customBody && (r.mode === 'balanced' || r.mode === 'local') && (
        <details class="limits">
          <summary>
            缝前放码 · {grades.length} 圈 · 最大偏差{' '}
            {Math.max(...grades.map((q) => Math.abs(q.relaxed - q.target))).toFixed(2)} mm
          </summary>
          <p>
            按初始配准截线比较目标净长和纸样净长。各圈偏差须在 ±{r.thresholds.ringErrorMm} mm
            内。合缝后布料会移动，实际伸长见合缝截线。
          </p>
          <table>
            <thead>
              <tr>
                <th>位置</th>
                <th>目标 mm</th>
                <th>实算 mm</th>
                <th>偏差 mm</th>
              </tr>
            </thead>
            <tbody>
              {grades.map(({ key, side, target, relaxed }) => (
                <tr key={key + side}>
                  <th>
                    {fields[key][0]} {side}
                  </th>
                  <td>{mm(target)}</td>
                  <td>{mm(relaxed)}</td>
                  <td class={Math.abs(relaxed - target) > r.thresholds.ringErrorMm ? 'flag' : ''}>
                    {Math.abs(relaxed - target).toFixed(2)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <p>
            躯干按人台围度变化的 92% 调整净长。
            {r.initialBands.length > 0 &&
              '颈部和四肢沿斜截线保留基准净长与配准长度的比例。L 在图左，R 在图右。'}
          </p>
        </details>
      )}
      <details class="limits">
        <summary>颈部与四肢 · {r.bands.length} 圈</summary>
        <table>
          <thead>
            <tr>
              <th>位置</th>
              <th>人台</th>
              <th>试样</th>
              <th>合缝</th>
              <th>伸长</th>
            </tr>
          </thead>
          <tbody>
            {r.bands.map((row) => (
              <tr key={row.key + row.side}>
                <th>
                  {fields[row.key][0]} {row.side}
                </th>
                <td>{mm(row.body)}</td>
                <td>{mm(row.relaxed)}</td>
                <td>{mm(row.worn)}</td>
                <td class={bandStatus(row.key, row.extension) !== 'normal' ? 'flag' : ''}>
                  {pct(row.extension)}
                  {bandStatus(row.key, row.extension) === 'tightAnkle' && ' *'}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <p>
          沿人台测量环切开布面，按纸样正视图标记左右。L 在图左，R 在图右。单位为毫米。整圈伸长暂按
          3% 至 18% 筛查。仅踝部允许偏紧，超过 18% 标 *。低于 3% 或局部主伸长超过 50%
          仍未通过。压强需要样衣实测。
        </p>
      </details>
      <details
        class="limits"
        onToggle={(e) => {
          const detail = e.currentTarget
          showGauges(detail.open)
          if (!detail.open) return
          expandPanel()
          requestAnimationFrame(() => {
            if (!detail.isConnected || !detail.open) return
            const panel = detail.closest('.panel-scroll')
            if (panel)
              panel.scrollTop +=
                detail.getBoundingClientRect().top - panel.getBoundingClientRect().top
          })
        }}
      >
        <summary>局部松紧 · 30 与 60 mm</summary>
        {gaugesVisible && (
          <SectionGauge
            result={result}
            locate={(i, t) => {
              locate(i, t)
              requestAnimationFrame(() => {
                const title = seamTitle.current
                const panel = title?.closest('.panel-scroll')
                if (title && panel) {
                  title.focus({ preventScroll: true })
                  panel.scrollTop +=
                    title.getBoundingClientRect().top - panel.getBoundingClientRect().top - 8
                }
              })
            }}
          />
        )}
        <table>
          <thead>
            <tr>
              <th>位置</th>
              <th>30 mm</th>
              <th>60 mm</th>
            </tr>
          </thead>
          <tbody>
            {r.rings.map(({ key, local }) => (
              <tr key={key}>
                <th>{fields[key][0]}</th>
                {[local.mm30, local.mm60].map(({ min, max }, i) => (
                  <td key={i}>
                    {pct(min)} 至 {pct(max)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
        <p>
          沿合缝截线连续移动量尺，列出局部伸长的最小值和最大值。负值表示布料局部缩短，可能起皱。此项单列观察，未设舒适度或压强阈值。
        </p>
      </details>
      <details class="limits">
        <summary>原净线等比缩放 · {width.overlap ? '有共同区间' : '无共同区间'}</summary>
        <p>
          固定上表的合缝截线，反推各部位要达到目标伸长时，整张原图需要放到多宽。实际印宽未知，更换图宽后需重新试缝。
        </p>
        <table>
          <thead>
            <tr>
              <th>位置</th>
              <th>最小图宽 cm</th>
              <th>最大图宽 cm</th>
            </tr>
          </thead>
          <tbody>
            {width.ranges.map((q) => (
              <tr key={q.key}>
                <th>{fields[q.key][0]}</th>
                <td>{mm(q.min)}</td>
                <td>{mm(q.max)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p>
          {width.overlap
            ? '共同图宽为 ' + mm(width.lower.min) + ' 至 ' + mm(width.upper.max) + ' cm。'
            : fields[width.lower.key][0] +
              '至少需要 ' +
              mm(width.lower.min) +
              ' cm，' +
              fields[width.upper.key][0] +
              '最多允许 ' +
              mm(width.upper.max) +
              ' cm。'}
        </p>
        {conflict && (
          <p>
            固定这些截线，即使整张原图分别调整横纵比例或斜切，
            {fields[conflict.numerator][0]}与{fields[conflict.denominator][0]}的净长比最多为{' '}
            {conflict.highestProjectionRatio.toFixed(3)}，目标至少为{' '}
            {conflict.lowestTargetRatio.toFixed(3)}。两圈中至少一圈离目标范围还差{' '}
            {Math.floor(conflict.errorLowerMm * 10) / 10} mm，需要分区调整。换版后截线可能移动。
          </p>
        )}
      </details>
      <details class="limits">
        <summary>两阶段检查 · {r.steps.toLocaleString()} 步</summary>
        <table>
          <thead>
            <tr>
              <th>项目</th>
              <th>拉合</th>
              <th>合缝</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th>主伸长 P95</th>
              <td>{pct(r.open.p95)}</td>
              <td>{pct(r.closed.p95)}</td>
            </tr>
            <tr>
              <th>主伸长峰值</th>
              <td>{pct(r.open.peak)}</td>
              <td>{pct(r.closed.peak)}</td>
            </tr>
            <tr>
              <th>超限三角面</th>
              <td>{r.open.overCount}</td>
              <td>{r.closed.overCount}</td>
            </tr>
            <tr>
              <th>翻面 · 面心 / 顶点</th>
              <td>
                {r.open.centreFlips} / {r.open.nodeFlips}
              </td>
              <td>
                {r.closed.centreFlips} / {r.closed.nodeFlips}
              </td>
            </tr>
            <tr>
              <th>相对配准翻面</th>
              <td>{r.open.referenceFlips}</td>
              <td>{r.closed.referenceFlips}</td>
            </tr>
            <tr>
              <th>自交 / 穿过人体</th>
              <td>
                {r.open.self} / {r.open.body}
              </td>
              <td>
                {r.closed.self} / {r.closed.body}
              </td>
            </tr>
            <tr>
              <th>最大位移 · mm</th>
              <td>{r.open.travelMax.toFixed(2)}</td>
              <td>{r.closed.travelMax.toFixed(2)}</td>
            </tr>
            <tr>
              <th>末段位移 P99 · mm</th>
              <td>{r.open.movement99.toFixed(5)}</td>
              <td>{r.closed.movement99.toFixed(5)}</td>
            </tr>
            <tr>
              <th>末段最大位移 · mm</th>
              <td>{r.open.movementMax.toFixed(5)}</td>
              <td>{r.closed.movementMax.toFixed(5)}</td>
            </tr>
            <tr>
              <th>约束面最大误差 · mm</th>
              <td>{r.open.planeError.toFixed(5)}</td>
              <td>{r.closed.planeError.toFixed(5)}</td>
            </tr>
          </tbody>
        </table>
        <p>
          共 {r.topology.joinedEdges} 对边，最大片段缝长差 {pct(r.seams.maxFeed)}。拉合后缝隙 P95 为{' '}
          {r.seams.gap95.toFixed(2)} mm。
          {r.coverage.enclosed ? '闭合外壳包住了人台。' : '未能确认包覆。'}
        </p>
        <p>
          试设最大缝隙 3 mm，主伸长上限 50%，局部缝长差上限 15%。末 64 步每个节点的位移不超过 0.1
          mm，约束面最大误差不超过 0.001 mm。单点离开配准位置达到 15 mm
          时，局部接触模型判为超范围。采用站姿预包覆和单侧接触，弹性定位刚度 {r.backingKPaPerMm}{' '}
          kPa/mm。未模拟穿脱或动态受力。
        </p>
      </details>
      <details class="limits">
        <summary>法向载荷估算 · P95 为 {r.load.p95.toFixed(2)} kPa</summary>
        <p>
          最高点在{r.load.hotspot.zone}。沿布面网格边量取距离，周围 10 mm 内的面积加权均值为{' '}
          {r.load.hotspot.patches[1].meanKPa.toFixed(2)} kPa。单点为 {r.load.peak.toFixed(2)} kPa，
          分摊面积 {r.load.hotspot.areaMm2.toFixed(1)} mm²。
        </p>
        <p>
          载荷由膜力法向分量除以分摊面积估算。加密网格可能使单点峰值大幅上升。 1.5 kPa
          仅作观察线，载荷不计入站姿通过条件。实际压强和舒适度需实物测量。
        </p>
        <table>
          <thead>
            <tr>
              <th>位置</th>
              <th>P95</th>
              <th>峰值</th>
              <th>超过观察线</th>
            </tr>
          </thead>
          <tbody>
            {r.load.zones.map((q) => (
              <tr key={q.name}>
                <th>{q.name}</th>
                <td>{q.p95.toFixed(2)}</td>
                <td>{q.peak.toFixed(2)}</td>
                <td>{pct(q.above1_5)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
      <p class="explain">
        仅用于数字试缝。手掌、指缝、后跟等处的接法含推断。缝份用于外裁线，未参与受力模拟。面料和出血待实测，未应用到印花导出。
      </p>
      <button class="row-btn" onClick={saveModel}>
        <FileDown size={18} />
        下载试缝模型 GLB
      </button>
      <button class="row-btn" onClick={save} disabled={!plan && !allowanceError}>
        <FileDown size={18} />
        导出缝线、纸样与验收数据
      </button>
    </>
  )
}
