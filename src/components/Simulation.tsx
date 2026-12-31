import { useEffect, useMemo, useState } from 'preact/hooks'
import type { ComponentChildren } from 'preact'
import { ChevronDown, FileDown, SlidersHorizontal, X } from 'lucide-preact'
import { download } from '../engine/art'
import type { MeshData } from '../engine/mesh'
import type { Measures } from '../engine/measurements'
import StudioView from './StudioView'
import { pattern, settings, type Conditions, type Cut } from '../simulation/pattern'
import type { Fabric } from '../simulation/stitch'
import type { Trial } from '../simulation/sewn/trial'
import { probe } from '../simulation/sewn/probe'
import { atClosure } from '../simulation/sewn/frames'
import { runRevision, runTrial } from '../simulation/sewn/client'
import type { Revision } from '../simulation/sewn/revise'
import { modes, type FitMode } from '../simulation/sewn/fit'
import TrialPanel from './TrialPanel'
import {
  field,
  trialField,
  maps,
  palette,
  type Mode,
  trialViews,
  type TrialView,
} from '../simulation/field'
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
          默认值为试验假设。若 5 cm 宽布条拉长 20% 时需要 2.5 N，等效刚度为 250
          N/m。请按实测值调整。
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
  expandPanel: (full?: boolean) => void
}
export default function Simulation({ mesh, m, expanded, expand, close, grip, expandPanel }: Props) {
  const p = useMemo(() => pattern(mesh), [mesh])
  const [sheetWidth, setSheetWidth] = useState<FitMode>('balanced')
  const [rawWidth, setRawWidth] = useState<FitMode>('reference')
  const [trialView, setTrialView] = useState<TrialView>('pieces')
  const [position, seek] = useState(1)
  const [full, setFull] = useState(
    () => new URLSearchParams(location.search).get('view') === 'sewn',
  )
  function toggle(value: boolean) {
    const url = new URL(location.href)
    url.searchParams.set('view', value ? 'sewn' : 'simulation')
    history.replaceState(history.state, '', url)
    setFull(value)
  }
  const [fabric, chooseFabric] = useState<Fabric>('CL02')
  const [selected, setSeam] = useState(-1)
  const [fraction, setFraction] = useState(0.5)
  const select = (index: number) => {
    setSeam(index)
    setFraction(0.5)
  }
  const [supported, setSupported] = useState<Trial>()
  const [contactOnly, setContactOnly] = useState(false)
  const [retest, setRetest] = useState<Trial>()
  const [recorded, setRecorded] = useState(false)
  const [live, setLive] = useState(false)
  const [retestAttempt, tryAgain] = useState(0)
  const [revising, setRevising] = useState(false)
  const [revision, setRevision] = useState<Revision>()
  const [showRevision, setShowRevision] = useState(true)
  const [revisionError, setRevisionError] = useState('')
  const tuned = showRevision && revision
  const fitted = tuned ? tuned.supported : supported
  const free = tuned ? tuned.contact : retest
  const result = contactOnly ? free : fitted
  const canRevise =
    supported &&
    retest &&
    sheetWidth === 'balanced' &&
    supported.report.customBody &&
    (!supported.report.digitalPass || !retest.report.digitalPass)
  const [steps, progress] = useState('')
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
    history.replaceState(history.state, '', url)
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
    const controller = new AbortController()
    setSupported(undefined)
    setRecorded(false)
    setRetest(undefined)
    setRevising(false)
    setRevision(undefined)
    setRevisionError('')
    setContactOnly(false)
    progress('载入试缝模板')
    const timer = window.setTimeout(() => {
      if (full) {
        const start = async () => {
          if (
            !live &&
            fabric === 'CL02' &&
            (sheetWidth === 'balanced' || typeof sheetWidth === 'number')
          ) {
            const pair = await import('../simulation/sewn/snapshot')
              .then(({ recordedTrials }) => recordedTrials(p, controller.signal, sheetWidth))
              .catch(() => undefined)
            if (stopped) return
            if (pair) {
              setSupported(pair.supported)
              setRetest(pair.contact)
              setRecorded(true)
              return
            }
          }
          const value = await runTrial(p, fabric, sheetWidth, controller.signal, (label, n) => {
            if (!stopped) progress(n ? label + ' · ' + n + ' 步' : label)
          })
          if (!stopped) setSupported(value)
        }
        start().catch((e) => {
          if (!stopped)
            setError(
              e instanceof Error && /[一-龥]/.test(e.message)
                ? e.message
                : '整件试缝未能完成，请检查 WebGPU。',
            )
        })
        return
      }
      experiment(p, config.reduction, cut)
        .then((value) => {
          if (!stopped) setRun(value)
        })
        .catch((e) => {
          if (!stopped)
            setError(
              e instanceof Error && /[\u4e00-\u9fff]/.test(e.message)
                ? e.message
                : '设备未能完成模拟。',
            )
        })
    }, 60)
    return () => {
      stopped = true
      controller.abort()
      clearTimeout(timer)
    }
  }, [p, cut, config.reduction, attempt, full, fabric, sheetWidth, live])
  useEffect(() => {
    if (!full || !supported || !contactOnly || retest) return
    const controller = new AbortController()
    const { signal } = controller
    setError('')
    progress('保留当前纸样，撤去弹性定位')
    runTrial(
      p,
      fabric,
      sheetWidth,
      signal,
      (name, n) => {
        if (!signal.aborted) progress(n ? name + ' · ' + n + ' 步' : name)
      },
      supported.paper,
    )
      .then((value) => {
        if (!signal.aborted) setRetest(value)
      })
      .catch((e) => {
        if (!signal.aborted)
          setError(e instanceof Error && /[一-龥]/.test(e.message) ? e.message : '仅接触复核失败。')
      })
    return () => controller.abort()
  }, [full, supported, contactOnly, retest, retestAttempt, p, fabric, sheetWidth])
  useEffect(() => {
    if (!revising || !full || !canRevise || !retest) return
    const controller = new AbortController()
    const { signal } = controller
    setRevisionError('')
    runRevision(p, fabric, { paper: retest.paper, closed: retest.points }, signal, (stage, n) => {
      if (!signal.aborted) progress(n ? stage + ' · ' + n + ' 步' : stage)
    })
      .then((pair) => {
        if (signal.aborted) return
        setRevision(pair)
        setShowRevision(true)
        setRevising(false)
      })
      .catch((e) => {
        if (signal.aborted) return
        setRevisionError(
          e instanceof Error && /[一-龥]/.test(e.message)
            ? e.message
            : '联合调整未完成，已保留首次结果。',
        )
        setRevising(false)
      })
    return () => controller.abort()
  }, [full, p, fabric, sheetWidth, revising, retest, canRevise])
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
  useEffect(() => seek(1), [result])
  const frame = useMemo(
    () => (full && result && trialView === 'open' ? atClosure(result, position) : undefined),
    [full, result, trialView, position],
  )
  const pin = useMemo(
    () => (full && result ? probe(result, selected, fraction, frame) : undefined),
    [full, result, selected, fraction, frame],
  )
  const view = useMemo(
    () =>
      full
        ? result && trialField(result, selected, trialView, frame)
        : current && field(p, current, config, mode, seams),
    [current, p, config, mode, seams, result, selected, full, trialView, frame],
  )
  const all = stats?.overall,
    raw = mode === 'raw'
  function chooseCut(k: Cut) {
    const url = new URL(location.href)
    if (k === 'panels') url.searchParams.delete('cut')
    else url.searchParams.set('cut', k)
    history.replaceState(history.state, '', url)
    setCut(k)
    if (raw) setMode('pressure')
  }
  function save() {
    if (!stats) return
    const data = {
      note: '静态估算，强制缝合、无切向滑动。UV 对位单独检验。seams 按跨片名称合计，不能当作实际车缝线。比例为 0 到 1，伸长为工程应变。压强观察线不代表安全限值。',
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
        trialPin={pin?.shownCm ?? (trialView === 'open' ? pin?.openCm : pin?.closedCm)}
        expanded={expanded}
        expand={expand}
        onPick={() => {}}
        legend={
          view &&
          (!full || trialView === 'stretch' || trialView === 'load') && (
            <div class="scale glass">
              <span>0</span>
              <i
                style={{
                  background: 'linear-gradient(to right,' + palette.join(',') + ')',
                }}
              />
              <span>
                ≥ {view.maximum} {view.unit}
              </span>
            </div>
          )
        }
      >
        {full ? (
          <div class="heat-modes glass" role="group" aria-label="试缝模型">
            {(Object.keys(trialViews) as TrialView[]).map((k) => (
              <button key={k} aria-pressed={trialView === k} onClick={() => setTrialView(k)}>
                {trialViews[k]}
              </button>
            ))}
          </div>
        ) : (
          <div class="heat-modes glass" role="group" aria-label="查看模拟指标">
            {(Object.keys(maps) as Mode[]).map((k) => (
              <button key={k} aria-pressed={mode === k} onClick={() => setMode(k)}>
                {maps[k]}
              </button>
            ))}
          </div>
        )}
        {!view && (
          <div class="sim-wait glass" role="status">
            {error ? (
              <>
                {error}
                <button
                  onClick={() => (contactOnly ? tryAgain(retestAttempt + 1) : retry(attempt + 1))}
                >
                  重试
                </button>
              </>
            ) : (
              <>
                <i class="loader" />
                {full ? steps : '正在求解缝合后的受力…'}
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
            <div class="lab-cuts lab-switch">
              <button aria-pressed={!full} onClick={() => toggle(false)}>
                受力对照
              </button>
              <button aria-pressed={full} onClick={() => toggle(true)}>
                整件试缝
              </button>
            </div>
            {full ? (
              <>
                <div class="lab-cuts">
                  {(['CL02', 'CL03'] as const).map((f) => (
                    <button key={f} aria-pressed={fabric === f} onClick={() => chooseFabric(f)}>
                      {f} · 氨纶 {f === 'CL02' ? 16 : 15}%
                    </button>
                  ))}
                </div>
                <div class="lab-cuts sew-mode" role="group" aria-label="试缝纸样">
                  {(Object.keys(modes) as (keyof typeof modes)[]).map((k) => (
                    <button
                      key={k}
                      aria-pressed={
                        sheetWidth === k || (k === 'reference' && typeof sheetWidth === 'number')
                      }
                      onClick={() => setSheetWidth(k === 'reference' ? rawWidth : k)}
                    >
                      {modes[k]}
                    </button>
                  ))}
                </div>
                {(sheetWidth === 'reference' || typeof sheetWidth === 'number') && (
                  <label class="sew-width">
                    原图假定宽度
                    <select
                      aria-label="假定图宽"
                      value={String(sheetWidth)}
                      onChange={(e) => {
                        const x = e.currentTarget.value
                        const v = x === 'reference' ? x : Number(x)
                        setRawWidth(v)
                        setSheetWidth(v)
                      }}
                    >
                      <option value="reference">按面积估算</option>
                      {[150, 180, 210, 243].map((w) => (
                        <option value={String(w)} key={w}>
                          {w} cm
                        </option>
                      ))}
                    </select>
                  </label>
                )}
                {supported && (
                  <label class="sew-width">
                    人台约束
                    <select
                      aria-label="人台约束"
                      value={contactOnly ? 'free' : 'supported'}
                      onChange={(e) => setContactOnly(e.currentTarget.value === 'free')}
                    >
                      <option value="supported">弹性定位</option>
                      <option value="free">仅接触</option>
                    </select>
                  </label>
                )}
                {recorded && supported && (
                  <div class="sew-width replay-row">
                    <span>标准人台 · 已计算的试样</span>
                    <button onClick={() => setLive(true)}>重新试缝</button>
                  </div>
                )}
                {canRevise &&
                  (revision ? (
                    <div class="lab-cuts sew-mode" role="group" aria-label="调整前后">
                      <button aria-pressed={!showRevision} onClick={() => setShowRevision(false)}>
                        首次放码
                      </button>
                      <button aria-pressed={showRevision} onClick={() => setShowRevision(true)}>
                        联合调整
                      </button>
                    </div>
                  ) : (
                    <div class="sew-action">
                      {revising ? (
                        <>
                          <span role="status">{steps}</span>
                          <button onClick={() => setRevising(false)}>取消调整</button>
                        </>
                      ) : (
                        <>
                          <span>
                            {revisionError ||
                              '两组结果有未通过项。可重新放码，保留当前结果供对照。'}
                          </span>
                          <button onClick={() => setRevising(true)}>按两种约束调整净样</button>
                        </>
                      )}
                    </div>
                  ))}
                {result ? (
                  <TrialPanel
                    p={p}
                    expandPanel={expandPanel}
                    result={result}
                    selected={selected}
                    select={select}
                    pin={pin}
                    fraction={fraction}
                    scrub={setFraction}
                    locate={(i, t) => {
                      setSeam(i)
                      setFraction(t)
                      setTrialView('pieces')
                      expandPanel(false)
                    }}
                    frame={frame}
                    seek={(value) => {
                      if (!frame) expandPanel(false)
                      setTrialView('open')
                      seek(value)
                    }}
                    compare={contactOnly ? fitted : free}
                  />
                ) : (
                  <p class="explain">
                    {contactOnly
                      ? '沿用同一张净样，撤去弹性定位后重新试缝。切回弹性定位可停止复核。'
                      : '按 11 片净样和 52 段缝线试算。先拉合独立缝边，再检查合缝后的形状。切回受力对照可停止计算。'}
                  </p>
                )}
              </>
            ) : (
              <>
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
                              同布量的均匀缩量约为{' '}
                              {pct(1 - Math.sqrt(stats.restAreaM2 / stats.areaM2), 2)}。
                            </>
                          )}
                        </p>
                      </>
                    ) : (
                      <div class="raw-warning">
                        <b>{pct(1 - all.withinRawStretch)} 的面积超出拉伸上限</b>
                        <p>
                          按原 UV 直接贴合，局部所需伸长超过 {config.maxStretch}
                          %。约 {pct(stats.shortSeamFraction)} 的跨片网格边长度也超限。原 UV
                          暂不用于推算压强。
                        </p>
                      </div>
                    )}
                    <button
                      class="row-btn toggle lab-toggle"
                      role="switch"
                      aria-checked={seams}
                      onClick={() => setSeams(!seams)}
                    >
                      显示跨片网格边
                      <i />
                    </button>
                    {!raw && (
                      <>
                        <h2>各处受力</h2>
                        <p class="caption">
                          P95 为该部位按面积统计的第 95 百分位。轻点模型查看局部值。
                        </p>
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
                          {config.maxStretch}%。约 {pct(all.slack)}{' '}
                          的区域两个主方向都松弛，可能起皱。
                        </p>
                        <button class="audit" onClick={() => setMode('raw')}>
                          检验原 UV 的拉伸需求 <ChevronDown size={17} />
                        </button>
                      </>
                    )}
                    {raw && (
                      <>
                        <h2>按分片汇总</h2>
                        <p class="caption">
                          {stats.matchedEdges} 对网格边中，{stats.shortEdges} 对至少有一侧拉伸{' '}
                          {config.maxStretch}% 仍够不到指定位置。按片名合并后， {stats.shortGroups}{' '}
                          / {stats.seams.length}{' '}
                          组短侧够不到体表折线。这里会合并分离的路径，并遗漏同片回缝。请在「版型对照」逐段检查。
                        </p>
                        <table aria-label="按片汇总的网格边长度">
                          <thead>
                            <tr>
                              <th>分片</th>
                              <th>体表折线</th>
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
                        {stats.residual99KPa.toFixed(4)} kPa。原 UV
                        视图只显示拉伸需求，不受重排方式影响。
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
