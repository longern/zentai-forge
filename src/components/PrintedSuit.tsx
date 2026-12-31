import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'preact/hooks'
import { Box, RotateCw, SlidersHorizontal } from 'lucide-preact'
import { download, type Artwork } from '../engine/art'
import type { MeshData } from '../engine/mesh'
import type { Readback } from '../print/plan'
import { checkPrintScale, sewnField, sewnPrintGLB, type PrintedLayer } from '../print/sewn'
import { locateStretch, stretchDetail, tightestStep, type StretchTarget } from '../print/stretch'
import StretchReview from './StretchReview'
import { pattern } from '../simulation/pattern'
import { type Field } from '../simulation/field'
import { runRevision, runTrial } from '../simulation/sewn/client'
import type { Revision } from '../simulation/sewn/revise'
import { seamName } from '../simulation/sewn/labels'
import { atClosure } from '../simulation/sewn/frames'
import type { Trial } from '../simulation/sewn/trial'
import type { Fabric } from '../simulation/stitch'

export type PrintView = Artwork & { field?: Field }
type Props = {
  mesh: MeshData
  cm: number
  active: boolean
  image: Artwork & { readback: Readback }
  show: (view?: PrintView) => void
  back: () => void
  reveal: () => void
}
type Saved = { trial: Trial; recorded: boolean }
type Comparison = { first: Trial; retest: Trial; adjusted: Revision; enabled: boolean }
const layers = { art: '印花', pieces: '缝片', stretch: '伸长', load: '载荷' } as const

export default function PrintedSuit({ mesh, cm, active, image, show, reveal, back }: Props) {
  const [fabric, setFabric] = useState<Fabric>('CL02')
  const [graded, grade] = useState(false)
  const [free, release] = useState(false)
  const [layer, setLayer] = useState<PrintedLayer>('art')
  const [seam, select] = useState(-2)
  const [target, locate] = useState<StretchTarget>()
  const [stage, seek] = useState(1)
  const [version, rerun] = useState(0)
  const [progress, setProgress] = useState('')
  const [error, fail] = useState('')
  const [saving, save] = useState(false)
  const [problem, setProblem] = useState('')
  const job = useRef<AbortController | undefined>(undefined)
  const tuning = useRef<AbortController | undefined>(undefined)
  const [adjusting, status] = useState('')
  const [comparison, compare] = useState<Comparison>()
  const mode = graded ? 'balanced' : cm
  // Geometry is independent of ink. Refuse reuse across mandrels, grades,
  // materials and support conditions. Never cache a preview texture here.
  const cache = useMemo(() => new Map<string, Saved>(), [mesh])
  const live = useMemo(() => new Set<string>(), [mesh])
  const p = useMemo(() => pattern(mesh), [mesh])
  const key = mode + '-' + fabric
  const id = key + (free ? '-free' : '-supported')
  const [saved, setSaved] = useState<{ id: string; cache: typeof cache; value: Saved }>()
  const current = saved?.cache === cache && saved.id === id ? saved.value : undefined
  const first = cache.get(key + '-supported')?.trial
  const retest = cache.get(key + '-free')?.trial
  const pair =
    comparison && comparison.first === first && comparison.retest === retest
      ? comparison
      : undefined
  const revision = pair?.enabled ? pair.adjusted : undefined
  const supported = revision?.supported ?? first
  const contact = revision?.contact ?? retest
  const trial = current && (free ? contact : supported)
  useEffect(() => {
    if (!active) return
    const controller = new AbortController()
    const { signal } = controller
    const report = (msg: string, n = 0) => {
      if (!signal.aborted) setProgress(n ? msg + ' · ' + n + ' 步' : msg)
    }
    fail('')
    setProgress('读取试缝纸样…')
    const solve = async () => {
      let value = cache.get(id)
      if (!value && fabric === 'CL02' && !live.has(key)) {
        const pair = await import('../simulation/sewn/snapshot')
          .then(({ recordedTrials }) => recordedTrials(p, signal, mode))
          .catch(() => undefined)
        signal.throwIfAborted()
        if (pair) {
          cache.set(key + '-supported', { trial: pair.supported, recorded: true })
          cache.set(key + '-free', { trial: pair.contact, recorded: true })
          value = cache.get(id)
        }
      }
      if (!value) {
        let base = cache.get(key + '-supported')
        if (!base) {
          const trial = await runTrial(p, fabric, mode, signal, report)
          signal.throwIfAborted()
          checkPrintScale(trial, cm)
          base = { trial, recorded: false }
          cache.set(key + '-supported', base)
        }
        value = free
          ? {
              trial: await runTrial(p, fabric, mode, signal, report, base.trial.paper),
              recorded: false,
            }
          : base
      }
      signal.throwIfAborted()
      checkPrintScale(value.trial, cm)
      cache.set(id, value)
      setSaved({ id, cache, value })
    }
    solve().catch((e) => {
      if (!signal.aborted)
        fail(e instanceof Error && /[一-龥]/.test(e.message) ? e.message : '无法完成试缝，请重试。')
    })
    return () => controller.abort()
  }, [active, cache, live, p, mode, cm, key, id, free, fabric, version])

  useEffect(() => {
    job.current?.abort()
    setProblem('')
    seek(1)
    return () => job.current?.abort()
  }, [trial, image.readback, active])

  function stopAdjusting() {
    tuning.current?.abort()
    tuning.current = undefined
    status('')
  }
  useLayoutEffect(() => {
    stopAdjusting()
    return () => tuning.current?.abort()
  }, [cache, id, active, cm, image.readback])

  async function adjust() {
    if (!first || !retest || !graded || tuning.current || saving) return
    const controller = (tuning.current = new AbortController())
    const { signal } = controller
    status('准备调整净样…')
    setProblem('')
    try {
      const adjusted = await runRevision(
        p,
        fabric,
        { paper: retest.paper, closed: retest.points },
        signal,
        (label, n) => {
          if (!signal.aborted) status(n ? label + ' · ' + n + ' 步' : label)
        },
      )
      signal.throwIfAborted()
      const { supported, contact } = adjusted
      for (const item of [supported, contact]) checkPrintScale(item, cm)
      if (
        !supported.report.digitalPass ||
        !contact.report.digitalPass ||
        supported.paper.length !== contact.paper.length ||
        !supported.paper.every((v, i) => v === contact.paper[i])
      )
        throw Error('调整后两次试缝未能通过同一份纸样的复核。')
      compare({ first, retest, adjusted, enabled: true })
      reveal()
    } catch (e) {
      if (!signal.aborted)
        setProblem(
          e instanceof Error && /[一-龥]/.test(e.message)
            ? e.message
            : '调整未完成，已保留首次试缝。',
        )
    } finally {
      if (controller === tuning.current) stopAdjusting()
    }
  }

  const frame = useMemo(() => {
    if (!trial || layer !== 'art' || stage === 1) return
    return atClosure(trial, stage * (trial.waypoint ? 3 : 2))
  }, [trial, layer, stage])
  const detail = useMemo(() => {
    if (active && layer === 'stretch' && trial && target) return stretchDetail(trial, target)
  }, [active, layer, trial, target])
  function review(where?: StretchTarget) {
    setLayer('stretch')
    seek(1)
    locate(where)
    select(-2)
    reveal()
  }
  const preview = useMemo(() => {
    if (!active || !trial) return
    try {
      const field = sewnField(trial, layer, seam !== -2, seam, frame)
      return { field: detail ? locateStretch(trial, field, detail) : field }
    } catch (e) {
      return { error: e instanceof Error ? e.message : '无法匹配印花与缝片。' }
    }
  }, [active, trial, layer, seam, frame, detail])
  useLayoutEffect(() => {
    if (!active) return
    show(preview?.field ? { ...image, field: preview.field } : undefined)
    return () => show()
  }, [active, preview, image, show])

  async function saveModel() {
    if (!trial || saving) return
    const controller = (job.current = new AbortController())
    save(true)
    setProblem('')
    try {
      const bytes = await sewnPrintGLB(trial, image.readback, cm, controller.signal)
      if (!controller.signal.aborted)
        download(
          new Blob([bytes], { type: 'model/gltf-binary' }),
          'Zentai-sewn-' + id + (revision ? '-revised' : '') + '-review.glb',
        )
    } catch (e) {
      if (!controller.signal.aborted)
        setProblem(e instanceof Error ? e.message : '试缝模型导出失败')
    } finally {
      if (job.current === controller) save(false)
    }
  }
  function repeat() {
    const v = cache.get(id)
    if (v?.recorded) live.add(key)
    if (!free || v?.recorded) {
      // A new grade invalidates the result obtained on the old fixed net.
      cache.delete(key + '-free')
      cache.delete(key + '-supported')
    } else cache.delete(id)
    compare(undefined)
    setSaved(undefined)
    rerun(version + 1)
  }
  if (!active) return null
  const r = trial?.report
  const message = error || preview?.error
  const both = supported && contact && supported.report.digitalPass && contact.report.digitalPass
  const otherFailed = (free ? supported : contact)?.report.digitalPass === false
  const actions = (
    <footer class="actions">
      <button
        class="primary"
        disabled={!r || !!message || saving || !!adjusting}
        onClick={saveModel}
      >
        <Box />
        {saving ? '正在打包模型…' : '下载带印花的试缝 GLB'}
      </button>
      <button class="reset" onClick={back}>
        {!r && !message ? '取消试缝' : '返回平面版图'}
      </button>
    </footer>
  )
  return (
    <>
      <div class="panel-scroll import print">
        <section class="printed-suit" aria-label="本次印花的缝合成衣">
          <div class="choices" role="group" aria-label="成衣显示">
            {(Object.keys(layers) as PrintedLayer[]).map((k) => (
              <button
                key={k}
                aria-pressed={layer === k}
                onClick={() => {
                  setLayer(k)
                  locate(undefined)
                  seek(1)
                  reveal()
                }}
              >
                {layers[k]}
              </button>
            ))}
          </div>
          {message ? (
            <div role="alert" class="suit-state warn">
              {message} <button onClick={repeat}>重试</button>
            </div>
          ) : !r ? (
            <div role="status" class="suit-state">
              <i class="loader" />
              {progress || '正在准备试缝…'}
            </div>
          ) : (
            <div
              class={'suit-state ' + (r.digitalPass && !otherFailed ? 'pass' : 'warn')}
              role="status"
            >
              <div class="suit-status-title">
                <b>
                  {!r.digitalPass
                    ? '当前试缝未通过'
                    : both
                      ? '两种约束均通过'
                      : otherFailed
                        ? free
                          ? '仅接触通过，弹性定位未通过'
                          : '弹性定位通过，仅接触未通过'
                        : '当前站姿通过'}
                </b>
                <button aria-pressed={!!detail} onClick={() => review(detail ? undefined : 'peak')}>
                  {detail ? '查看全身' : '定位峰值'}
                </button>
              </div>
              <span>拉合最大缝隙 {r.seams.gapMax.toFixed(2)} mm</span>
              <span>合缝峰值伸长 {(100 * r.closed.peak).toFixed(1)}%</span>
            </div>
          )}
          {detail && !message && <StretchReview detail={detail} change={review} />}
          <div class="suit-options">
            <label>
              纸样
              <select
                aria-label="成衣纸样"
                value={graded ? 'balanced' : 'printed'}
                onChange={(e) => {
                  grade(e.currentTarget.value === 'balanced')
                  reveal()
                }}
              >
                <option value="printed">按印宽 · {cm} cm</option>
                <option value="balanced">平衡放码</option>
              </select>
            </label>
            <label>
              缝线
              <select
                aria-label="成衣缝线"
                value={String(detail?.row?.seam ?? seam)}
                onChange={(e) => {
                  const next = +e.currentTarget.value
                  if (layer === 'stretch' && next >= 0 && trial) {
                    review(tightestStep(trial, next))
                    return
                  }
                  locate(undefined)
                  select(next)
                  reveal()
                }}
              >
                <option value="-2">隐藏</option>
                <option value="-1">全部缝线</option>
                {trial?.block.seams.map(({ key }, i) => (
                  <option key={key} value={String(i)}>
                    {String(i + 1).padStart(2, '0')} · {seamName(key)}
                  </option>
                ))}
              </select>
            </label>
          </div>
          {r && !message && (
            <>
              {layer === 'stretch' || layer === 'load' ? (
                <p class="suit-key">
                  <span>{layer === 'load' ? '估算载荷' : '主伸长'} 0</span>
                  <i />
                  <span>{layer === 'stretch' ? '≥ 50%' : '≥ 3 kPa'}</span>
                </p>
              ) : null}
              {layer === 'stretch' && !detail && seam >= 0 && trial && (
                <button class="row-btn" onClick={() => review(tightestStep(trial, seam))}>
                  定位这条缝线伸长最大的一段
                </button>
              )}
              {r.digitalPass && layer === 'art' && (
                <label class="suit-scrub">
                  <span>{frame?.label ?? '合缝'}</span>
                  <input
                    aria-label="印花合缝进度"
                    type="range"
                    min="0"
                    max="1"
                    step=".005"
                    value={stage}
                    onInput={(e) => seek(+e.currentTarget.value)}
                  />
                  <button onClick={() => seek(stage === 1 ? 0 : 1)}>
                    {stage === 1 ? '分开' : '合缝'}
                  </button>
                </label>
              )}
              <p class="print-origin">
                {image.name} ·{' '}
                {graded ? '图案随纸样放码，当前印花文件未改动。' : '沿原净线取图，按本次印宽试缝。'}
                {current?.recorded ? '使用同条件 WebGPU 试缝存档。' : '本机 WebGPU 试缝。'}
                {r.adjustment && `已联合调整 ${r.adjustment.rounds.length} 轮。`}
              </p>
              {!r.digitalPass && (
                <p class="warn">
                  {[
                    ...new Set([
                      ...r.failures,
                      ...(!r.corePass ? ['躯干缩量超范围'] : []),
                      ...(!r.bandPass ? ['颈部或四肢缩量超范围'] : []),
                    ]),
                  ].join('、')}
                  。{!graded && '可切换到平衡放码对照。'}
                </p>
              )}
            </>
          )}
          <div class="suit-options">
            <label>
              面料
              <select
                aria-label="成衣面料"
                value={fabric}
                onChange={(e) => setFabric(e.currentTarget.value as Fabric)}
              >
                <option value="CL02">CL02 · 氨纶 16%</option>
                <option value="CL03">CL03 · 氨纶 15%</option>
              </select>
            </label>
            <label>
              人台
              <select
                aria-label="成衣人台约束"
                value={free ? 'free' : 'supported'}
                onChange={(e) => release(e.currentTarget.value === 'free')}
              >
                <option value="supported">弹性定位</option>
                <option value="free">仅接触</option>
              </select>
            </label>
          </div>
          {r &&
            !message &&
            graded &&
            r.customBody &&
            (pair ? (
              <div class="choices" role="group" aria-label="比较放码结果">
                <button
                  aria-pressed={!pair.enabled}
                  onClick={() => compare({ ...pair, enabled: false })}
                >
                  首次放码
                </button>
                <button
                  aria-pressed={pair.enabled}
                  onClick={() => compare({ ...pair, enabled: true })}
                >
                  联合调整
                </button>
              </div>
            ) : !retest ? (
              <button class="row-btn" disabled={saving} onClick={() => release(true)}>
                用同一纸样复测仅接触
              </button>
            ) : (
              !both &&
              (adjusting ? (
                <div class="suit-state" role="status">
                  <i class="loader" />
                  {adjusting}
                  <button onClick={stopAdjusting}>取消调整</button>
                </div>
              ) : (
                <button class="row-btn" disabled={saving} onClick={adjust}>
                  <SlidersHorizontal />
                  按两次试缝调整纸样
                </button>
              ))
            ))}
          {r && !message && !adjusting && (
            <button class="row-btn" disabled={saving} onClick={repeat}>
              <RotateCw />
              本机重新试缝
            </button>
          )}
          {problem && (
            <p class="error" role="alert">
              {problem}
            </p>
          )}
          <p>
            印花取自导出文件的缩略图。净线含推断，未计缝份厚度和穿脱结构。合身度与压强须打样确认。
          </p>
        </section>
        {detail && actions}
      </div>
      {!detail && actions}
    </>
  )
}
