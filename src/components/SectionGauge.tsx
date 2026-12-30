import { useMemo, useState } from 'preact/hooks'
import { fields } from '../engine/measurements'
import { sectionGauge } from '../simulation/sewn/rings'
import { seamName } from '../simulation/sewn/labels'
import { xyz } from '../simulation/sewn/surface'
import type { Trial } from '../simulation/sewn/trial'
import { ChevronRight } from 'lucide-preact'

const pct = (x: number) => (100 * x).toFixed(1) + '%'
const mm = (x: number) => x.toFixed(1)
const steps = 240

// Use the same scalar tape as the report. Colour is sampled for display
// only. The low/high buttons use exact breakpoints in the material path.
export default function SectionGauge({
  result,
  locate,
}: {
  result: Trial
  locate: (seam: number, fraction: number) => void
}) {
  const [index, setIndex] = useState(0)
  const [width, setWidth] = useState(30)
  const [cursor, seek] = useState<number | 'low' | 'high'>('high')
  const rows = [...result.report.rings, ...result.report.bands]
  const row = rows[index]
  const label = (item: typeof row) =>
    fields[item.key][0] + ('side' in item && item.side ? ' · ' + item.side : '')
  const name = label(row)
  const gauge = useMemo(
    () =>
      sectionGauge(
        result.block,
        xyz(result.points, 1, 4),
        result.paper,
        row.level,
        width,
        'plane' in row ? row.plane : undefined,
      ),
    [result, row, width],
  )
  const { total, point, sample, crossings } = gauge
  const chart = useMemo(() => {
    const path = Array.from({ length: steps }, (_, k) => sample((total * k) / steps))
    const xs = path.map((a) => a.xyz.x)
    const zs = path.map((a) => a.xyz.z)
    const centerX = (Math.max(...xs) + Math.min(...xs)) * 0.5
    const centerZ = (Math.max(...zs) + Math.min(...zs)) * 0.5
    const scale = Math.min(
      265 / (Math.max(...xs) - Math.min(...xs)),
      136 / (Math.max(...zs) - Math.min(...zs)),
    )
    const project = ({ x, z }: { x: number; z: number }) => [
      150 + (x - centerX) * scale,
      94 + (z - centerZ) * scale,
    ]
    const coords = path.map((a) => project(a.xyz))
    const groups = ['', '', '', '']
    path.forEach(({ extension: r }, i) => {
      const k = r < 0 ? 0 : r < 0.05 ? 1 : r < 0.18 ? 2 : 3
      groups[k] += 'M' + coords[i].join(',') + 'L' + coords[(i + 1) % steps].join(',')
    })
    const outline =
      'skin' in row
        ? row.skin
            .map(
              ([x, z, u, v]) =>
                'M' + project({ x, z }).join(',') + 'L' + project({ x: u, z: v }).join(','),
            )
            .join('')
        : ''
    return { coords, groups, project, outline }
  }, [gauge, row])
  const center = typeof cursor === 'number' ? cursor * total : gauge[cursor]
  const at = sample(center)
  const [x, y] = chart.project(at.xyz)
  const tape = Array.from({ length: 31 }, (_, k) =>
    chart.project(point(center + width * (k / 30 - 0.5)).xyz).join(','),
  ).join(' ')
  const range = width === 30 ? row.local.mm30 : row.local.mm60
  const select = (i: number) => {
    setIndex(i)
    seek('high')
  }
  return (
    <div class="section-gauge">
      <div class="gauge-controls">
        <select
          aria-label="量尺部位"
          value={index}
          onChange={(e) => select(Number(e.currentTarget.value))}
        >
          {rows.map((r, i) => (
            <option key={label(r)} value={i}>
              {label(r)}
            </option>
          ))}
        </select>
        <div class="lab-cuts">
          {[30, 60].map((w) => (
            <button type="button" key={w} aria-pressed={width === w} onClick={() => setWidth(w)}>
              {w} mm
            </button>
          ))}
        </div>
      </div>
      <svg
        viewBox="0 0 300 188"
        role="img"
        aria-label={name + '俯视截线，圆点为量尺中心'}
        onPointerDown={(e) => {
          const t = e.currentTarget.getScreenCTM()
          if (!t) return
          const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(t.inverse())
          let best = Infinity,
            target = 0
          chart.coords.forEach(([a, b], i) => {
            const r = (a - p.x) ** 2 + (b - p.y) ** 2
            if (r < best) {
              best = r
              target = i
            }
          })
          if (best < 24 ** 2) seek(target / steps)
        }}
      >
        <text x={150} y={14}>
          后
        </text>
        <text x={150} y={182}>
          前
        </text>
        {chart.groups.map(
          (d, k) =>
            d && (
              <path
                key={k}
                d={d}
                fill="none"
                stroke={['#8559b7', '#77afda', '#159485', '#dc6b31'][k]}
                stroke-width={7}
                stroke-linecap="round"
              />
            ),
        )}
        {chart.outline && (
          <path d={chart.outline} fill="none" stroke="#263947" stroke-width={1.45} />
        )}
        <polyline
          points={tape}
          fill="none"
          stroke="white"
          stroke-width={11}
          stroke-linecap="round"
        />
        <polyline
          points={tape}
          fill="none"
          stroke="#183858"
          stroke-width={6}
          stroke-linecap="round"
        />
        {crossings.map(({ xyz }, i) => {
          const [a, b] = chart.project(xyz)
          return (
            <circle key={i} cx={a} cy={b} r={4} stroke="white" stroke-width={1.5} fill="#c7540e" />
          )
        })}
        <circle cx={x} cy={y} r={6} stroke="white" stroke-width={2} fill="#183858" />
        <text class="gauge-number" x={150} y={94}>
          {pct(at.extension)}
        </text>
        <text x={150} y={112}>
          {at.panel} · {mm(at.relaxed)} → {width} mm
        </text>
      </svg>
      <input
        type="range"
        aria-label={name + '量尺中心'}
        aria-valuetext={at.panel + '，伸长 ' + pct(at.extension)}
        min={0}
        max={1000}
        step={1}
        value={Math.round((center / total) * 1000)}
        onInput={(e) => seek(Number(e.currentTarget.value) / 1000)}
      />
      <div class="gauge-controls">
        <button type="button" aria-pressed={cursor === 'low'} onClick={() => seek('low')}>
          最低 {pct(range.min)}
        </button>
        <button type="button" aria-pressed={cursor === 'high'} onClick={() => seek('high')}>
          最高 {pct(range.max)}
        </button>
      </div>
      <div class="gauge-position">
        尺中点 · {at.panel} 片　试样坐标 {at.paper.map(mm).join('，')} mm
      </div>
      <p>
        {name}整圈伸长 {pct(row.extension)}，净样 {mm(row.relaxed)} mm，合缝 {mm(row.worn)} mm。
        {'skin' in row && <>深色细线为人台截面，周长 {mm(row.body)} mm。</>}
      </p>
      {crossings.length > 0 && (
        <div class="gauge-jumps" role="group" aria-label={name + '截线与缝线的交点'}>
          <p>橙点为接缝。选择一处查看纸样和 3D 位置。</p>
          {crossings.map((q) => (
            <button
              type="button"
              key={q.run + '-' + q.mm}
              onClick={() => locate(q.run, q.fraction)}
            >
              <span>{seamName(q.key)}</span>
              <span>{mm(q.mm)} mm</span>
              <ChevronRight size={16} />
            </button>
          ))}
        </div>
      )}
      <p>
        沿测量轴查看。点按轮廓或拖动量尺查看伸长。紫色表示缩短，浅蓝为 0 至 5%，绿色为 5 至
        18%，橙色为 18% 以上。分色用于定位。
      </p>
    </div>
  )
}
