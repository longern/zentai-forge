import { useEffect, useMemo, useState } from 'preact/hooks'
import type { ComponentChildren } from 'preact'
import { ChevronDown, FileDown, SlidersHorizontal, X } from 'lucide-preact'
import { download } from '../engine/art'
import type { MeshData } from '../engine/mesh'
import type { Measures } from '../engine/measurements'
import StudioView from './StudioView'
import { pattern, settings, type Conditions, type Cut } from '../simulation/pattern'
import { field, maps, palette, type Mode } from '../simulation/field'
import { experiment, report, type Run } from '../simulation/report'

const titles = { panels: '按片重排', uniform: '均匀缩量', zoned: '分区减压' }
const pct = (x: number, d = 1) => (100 * x).toFixed(d) + '%'
const sliders: [keyof Conditions, string, string, number, number, number][] = [
  ['reduction', '线性缩量', '%', 0, 16, 0.01],
  ['stiffness', '面料拉伸刚度', 'N/m', 50, 600, 25],
  ['pressureLimit', '压强观察线', 'kPa', 0.25, 4, 0.25],
  ['maxStretch', '可用拉伸上限', '%', 10, 100, 5],
  ['gapLimit', '贴近距离', 'mm', 1, 6, 0.5],
]
function Controls({
  value,
  apply,
  close,
}: {
  value: Conditions
  apply: (s: Conditions) => void
  close: () => void
}) {
  const [draft, set] = useState(value)
  return (
    <div class="shade" onClick={close}>
      <div
        class="help conditions"
        role="dialog"
        aria-modal="true"
        aria-label="实验条件"
        onClick={(e) => e.stopPropagation()}
      >
        <header>
          <h1>实验条件</h1>
          <button aria-label="关闭实验条件" onClick={close}>
            <X />
          </button>
        </header>
        {sliders.map(([id, label, unit, min, max, step]) => (
          <label key={id}>
            {label}
            <b>
              {draft[id]} {unit}
            </b>
            <input
              aria-label={label}
              type="range"
              value={draft[id]}
              min={min}
              max={max}
              step={step}
              onInput={(e) => set({ ...draft, [id]: e.currentTarget.valueAsNumber })}
            />
          </label>
        ))}
        <p>
          默认值为试验假设。若 5 cm 宽布条拉长 20% 时需要 2.5 N，等效刚度为 250 N/m。请按实测值调整。
        </p>
        <button class="primary" onClick={() => apply(draft)}>
          应用并模拟
        </button>
        <button class="restore" onClick={() => set(settings)}>
          恢复默认假设
        </button>
      </div>
    </div>
  )
}
type Props = {
  mesh: MeshData
  m: Measures
  expanded: boolean
  expand: () => void
  close: () => void
  grip: ComponentChildren
}
export default function Simulation({ mesh, m, expanded, expand, close, grip }: Props) {
  const p = useMemo(() => pattern(mesh), [mesh])
  const [config, setConfig] = useState(settings)
  const [cut, setCut] = useState<Cut>(() => {
    const value = new URLSearchParams(location.search).get('cut')
    return value === 'uniform' || value === 'zoned' ? value : 'panels'
  })
  const [mode, selectMode] = useState<Mode>(() => {
    const value = new URLSearchParams(location.search).get('map')
    return value === 'raw' || value === 'stretch' || value === 'gap' ? value : 'pressure'
  })
  function setMode(next: Mode) {
    const url = new URL(location.href)
    if (next === 'pressure') url.searchParams.delete('map')
    else url.searchParams.set('map', next)
    history.replaceState(null, '', url)
    selectMode(next)
    document.querySelector('.lab .panel-scroll')?.scrollTo(0, 0)
  }
  const [seams, setSeams] = useState(true)
  const [edit, setEdit] = useState(false)
  const [error, setError] = useState('')
  const [run, setRun] = useState<Run>()
  const [attempt, retry] = useState(0)
  useEffect(() => {
    let stopped = false
    setError('')
    setRun(undefined)
    const timer = window.setTimeout(() => {
      experiment(p, config.reduction, cut)
        .then((value) => {
          if (!stopped) setRun(value)
        })
        .catch((e) => {
          if (!stopped)
            setError(
              e instanceof Error && /[\u4e00-\u9fff]/.test(e.message) ? e.message : '设备未能完成模拟。',
            )
        })
    }, 60)
    return () => {
      stopped = true
      clearTimeout(timer)
    }
  }, [p, cut, config.reduction, attempt])
  useEffect(() => {
    if (!edit) return
    function escape(e: KeyboardEvent) {
      if (e.key === 'Escape') {
        e.stopImmediatePropagation()
        setEdit(false)
      }
    }
    window.addEventListener('keydown', escape, true)
    return () => window.removeEventListener('keydown', escape, true)
  }, [edit])
  const current = run && run.cut === cut && run.reduction === config.reduction ? run : undefined
  const stats = useMemo(() => current && report(p, current, config), [current, p, config])
  const view = useMemo(
    () => current && field(p, current, config, mode, seams),
    [current, p, config, mode, seams],
  )
  const all = stats?.overall,
    raw = mode === 'raw'
  function chooseCut(k: Cut) {
    const url = new URL(location.href)
    if (k === 'panels') url.searchParams.delete('cut')
    else url.searchParams.set('cut', k)
    history.replaceState(null, '', url)
    setCut(k)
    if (raw) setMode('pressure')
  }
  function save() {
    if (!stats) return
    const data = {
      note: '静态估算，强制缝合、无切向滑动。UV 对位单独检验。比例为 0 到 1，伸长为工程应变。压强观察线不代表安全限值。',
      measurementsCm: m,
      ...stats,
    }
    download(
      new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }),
      'Zentai-' + cut + '-' + config.reduction + 'pct.json',
    )
  }
  const factor = (q: number) => (config.reduction * q).toFixed(1) + '%'
  const explanation =
    cut === 'panels'
      ? '保留 11 区各自的 UV 面积，片内均匀分配布料。'
      : cut === 'uniform'
        ? '各处按相同线性比例收缩，作为全身对照。'
        : '按部位平滑过渡，手指约 ' +
          factor(0.23) +
          '，脚踝约 ' +
          factor(0.6) +
          '，胸背 ' +
          factor(1) +
          '。'
  return (
    <>
      <StudioView
        mesh={mesh}
        m={m}
        unit="cm"
        simulation
        field={view}
        expanded={expanded}
        expand={expand}
        onPick={() => {}}
        legend={
          view && (
            <div class="scale glass">
              <span>0</span>
              <i style={{ background: 'linear-gradient(to right,' + palette.join(',') + ')' }} />
              <span>
                ≥ {view.maximum} {view.unit}
              </span>
            </div>
          )
        }
      >
        <div class="heat-modes glass" role="group" aria-label="查看模拟指标">
          {(Object.keys(maps) as Mode[]).map((k) => (
            <button key={k} aria-pressed={mode === k} onClick={() => setMode(k)}>
              {maps[k]}
            </button>
          ))}
        </div>
        {!view && (
          <div class="sim-wait glass" role="status">
            {error ? (
              <>
                {error}
                <button onClick={() => retry(attempt + 1)}>重试</button>
              </>
            ) : (
              <>
                <i class="loader" />
                正在求解缝合后的受力…
              </>
            )}
          </div>
        )}
      </StudioView>
      <aside class="panel">
        {grip}
        <div class="panel-inner lab">
          <header class="panel-title">
            <h1>弹力实验</h1>
            <button class="exit-pattern" aria-label="关闭弹力实验" onClick={close}>
              <X size={19} />
            </button>
          </header>
          <div class="panel-scroll">
            <div class="lab-cuts">
              {(Object.keys(titles) as Cut[]).map((k) => (
                <button key={k} aria-pressed={cut === k} onClick={() => chooseCut(k)}>
                  {titles[k]}
                </button>
              ))}
            </div>
            <button class="adjust" aria-label="实验条件" onClick={() => setEdit(true)}>
              <SlidersHorizontal size={17} />
              实验条件
              <span>
                缩量 {config.reduction}% · {config.stiffness} N/m
              </span>
            </button>
            {stats && all && (
              <>
                {!raw ? (
                  <>
                    <div class="metrics">
                      <div>
                        <strong>{pct(all.near)}</strong>
                        <small>{config.gapLimit} mm 内</small>
                      </div>
                      <div>
                        <strong>{pct(all.loaded)}</strong>
                        <small>承压面积</small>
                      </div>
                      <div>
                        <strong>{pct(all.highPressure, 2)}</strong>
                        <small>超 {config.pressureLimit} kPa</small>
                      </div>
                    </div>
                    <p class="explain">
                      {explanation}理论布面积 {stats.restAreaM2.toFixed(3)} m²。已假定缝边闭合。
                      {cut === 'zoned' && (
                        <>
                          同布量的均匀缩量约为 {pct(1 - Math.sqrt(stats.restAreaM2 / stats.areaM2), 2)}。
                        </>
                      )}
                    </p>
                  </>
                ) : (
                  <div class="raw-warning">
                    <b>{pct(1 - all.withinRawStretch)} 的面积超出拉伸上限</b>
                    <p>
                      按原 UV 直接贴合，局部所需伸长超过 {config.maxStretch}%。约{' '}
                      {pct(stats.shortSeamFraction)} 的推测缝边长度也超限。原 UV 暂不用于推算压强。
                    </p>
                  </div>
                )}
                <button
                  class="row-btn toggle lab-toggle"
                  role="switch"
                  aria-checked={seams}
                  onClick={() => setSeams(!seams)}
                >
                  显示推测缝边
                  <i />
                </button>
                {!raw && (
                  <>
                    <h2>各处受力</h2>
                    <p class="caption">P95 为该部位按面积统计的第 95 百分位。轻点模型查看局部值。</p>
                    <table aria-label="身体分区受力">
                      <thead>
                        <tr>
                          <th>部位</th>
                          <th>贴近</th>
                          <th>拉伸 P95</th>
                          <th>压强 P95</th>
                        </tr>
                      </thead>
                      <tbody>
                        {[all, ...stats.regions].map((r) => (
                          <tr key={r.name}>
                            <th>{r.name}</th>
                            <td>{pct(r.near)}</td>
                            <td>{pct(r.stretchP95)}</td>
                            <td class={r.p95KPa > config.pressureLimit ? 'flag' : ''}>
                              {r.p95KPa.toFixed(2)} kPa
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                    <p class="explain">
                      全身 {pct(all.closeWithinLimit)} 在 {config.gapLimit} mm 内且拉伸不超过{' '}
                      {config.maxStretch}%。约 {pct(all.slack)} 的区域两个主方向都松弛，可能起皱。
                    </p>
                    <button class="audit" onClick={() => setMode('raw')}>
                      检验原 UV 的拉伸需求 <ChevronDown size={17} />
                    </button>
                  </>
                )}
                {raw && (
                  <>
                    <h2>跨片配对边</h2>
                    <p class="caption">
                      {stats.matchedEdges} 对网格边中，{stats.shortEdges} 对至少有一侧拉伸{' '}
                      {config.maxStretch}%
                      仍够不到人形上的配对位置。超限占比按对应缝边在人体表面的长度统计。即使允许同组内重新对位，仍有{' '}
                      {stats.shortGroups} / {stats.seams.length} 组总长度不足。
                    </p>
                    <table aria-label="缝边长度">
                      <thead>
                        <tr>
                          <th>分片</th>
                          <th>需达到</th>
                          <th>短侧可达</th>
                          <th>超限占比</th>
                        </tr>
                      </thead>
                      <tbody>
                        {stats.seams.map((s) => (
                          <tr key={s.pair}>
                            <th>{s.pair}</th>
                            <td>{s.targetCm.toFixed(1)} cm</td>
                            <td class={s.reachCm < s.targetCm ? 'flag' : ''}>
                              {s.reachCm.toFixed(1)} cm
                            </td>
                            <td class={s.shortFraction > 0.0005 ? 'flag' : ''}>
                              {pct(s.shortFraction, 1)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                    <h2>分区超限面积</h2>
                    {stats.regions.map((r) => (
                      <div class="audit-bar" key={r.name}>
                        <span>{r.name}</span>
                        <i>
                          <i style={{ width: pct(1 - r.withinRawStretch) }} />
                        </i>
                        <b>{pct(1 - r.withinRawStretch)}</b>
                      </div>
                    ))}
                  </>
                )}
                <details class="limits">
                  <summary>模型与局限</summary>
                  <p>
                    三组受力解都按身体曲面重新分配布料，未保留原裁片形状，不保证能展开或实际缝合。按身体总表面积估计原图比例为每像素{' '}
                    {stats.mmPerPixel.toFixed(3)} mm，已含缩量。实际比例、缝份和经纬方向未知，UV
                    岛与实物裁片并不完全一致。
                  </p>
                  <p>
                    从已穿好的 A
                    姿开始，强制合并配对缝边，固定切向位置，布面可以沿法线离开身体。每个三角形只抵抗拉伸。用外向射线测量间隙，压强来自接触反力。承压面积按大于
                    0.02 kPa 计。射线未命中区域以灰色标记，占 {pct(all.unresolved, 3)}。
                  </p>
                  <p>
                    {stats.backend} · {stats.steps} 次迭代 · 反力残差 P99 为{' '}
                    {stats.residual99KPa.toFixed(4)} kPa。原 UV 视图只显示拉伸需求，不受重排方式影响。
                  </p>
                  <p>
                    没有模拟穿脱、滑移、弯曲、缝线断裂、软组织或运动。头面和颈部的数值不能用于判断呼吸、血流或穿戴安全，需通过实物测试验证。
                  </p>
                </details>
                <button class="row-btn" onClick={save}>
                  <FileDown size={18} />
                  导出本次实验数据
                </button>
              </>
            )}
          </div>
          <footer class="lab-foot">观察线仅供比较，不能据此判断穿戴安全。</footer>
        </div>
      </aside>
      {edit && (
        <Controls
          value={config}
          close={() => setEdit(false)}
          apply={(s) => {
            setConfig(s)
            setEdit(false)
          }}
        />
      )}
    </>
  )
}
