import AppHeader from './components/AppHeader'
import SheetGrip from './components/SheetGrip'
import type { Detent } from './components/sheet'
import ArtworkViewer from './components/ArtworkViewer'
import PrintPanel from './components/PrintPanel'
import UploadPanel from './components/UploadPanel'
import type { PrintView } from './components/PrintedSuit'
import type { Controls } from './print/client'
import Simulation from './components/Simulation'
import { PatternGuide, useCutGuide } from './components/PatternGuide'
import usePattern from './components/usePattern'
import { forgetSession } from './components/useFitting'
import useNavigation from './components/useNavigation'
import type { Page } from './components/flow'
import { render } from 'preact'
import { useState, useEffect, useRef } from 'preact/hooks'
import { X } from 'lucide-preact'
import { Inspector } from './components/Inspector'
import StudioView, { type Unit } from './components/StudioView'
import {
  loadMeasures,
  saveMeasures,
  resumeBody,
  restoreMeasurements,
  type Key,
  type Inputs,
  keys,
} from './engine/measurements'
import { createTemplate, type MeshData, type OpeningMap } from './engine/mesh'
import { exportModel, loadFile, exportGuide, type Design, type Artwork } from './engine/art'
import './style.css'
import './components/measurements.css'
import './components/simulation.css'
import './components/flow.css'
import './components/compact.css'
import './components/side.css'

const sideLayout = matchMedia('(max-width: 549px) and (min-height: 555px)')
const mobileLayout = matchMedia('(max-width: 800px), (max-height: 550px)')
const entry = new URLSearchParams(location.search).get('view')

function Details({ close }: { close: () => void }) {
  return (
    <div class="shade" onClick={close}>
      <div
        role="dialog"
        aria-modal="true"
        aria-label="使用指南"
        class="help"
        onClick={(e) => e.stopPropagation()}
      >
        <header>
          <h1>使用指南</h1>
          <button autoFocus aria-label="关闭" onClick={close}>
            <X />
          </button>
        </header>
        <h2>填写身体尺寸</h2>
        <p>
          只填量过的尺寸，带「≈」的数值由模型估算。选中一项，滑动刻度尺或直接输入数值，点「完成」保存。
          手机分栏时，点「量法」查看测量位置，点数值旁的单位切换厘米和英寸。拖动人台可旋转，双击复位。
        </p>
        <p>
          尺寸只保存在本机。下载标准 GLB 后，版型会在本机准备好。再次打开可以继续上传。
          如需删除记录，在「更多」里选择「清空尺寸和版型」。
        </p>
        <h2>给模型上色</h2>
        <p>
          把标准 GLB 和参考图交给设计工具，保留模型的尺寸、站姿和表面。可以重新展开
          UV，给不同部位使用不同尺寸的贴图。模型会体现你的身体尺寸，请留意隐私。
        </p>
        <p>
          上传静态 GLB 时，请把基础色贴图嵌入文件。单独上传图片时，请按原 UV 模板排成 3∶4，也可上传
          11 分区 ZIP。每个设计文件最大 512 MiB，大图请用 8 位 RGB 或 RGBA 非交错
          PNG。透明区域不印色。
        </p>
        <h2>检查缝合效果</h2>
        <p>
          上传后自动展开。先检查平面版图，再切换「原设计」和「缝合后」比较同一部位，尤其是手掌、脚底和接缝。缝合后展示的是从印花文件读回的图案。
        </p>
        <p>
          GLB
          的露肤处显示按尺寸生成的人台。点人形图标可以隐藏人台，再保存试穿模型就只包含衣服。开口只用于预览，打样前需另定裁线和缝份。
        </p>
        <p>
          确认后按原尺寸保存和打样。蓝线用于缝合，粉线用于裁剪，参考线单独保存。面料参数和背面缝法来自估算，实际压力和松紧仍需试穿确认。
        </p>
        <h2>数据与隐私</h2>
        <p>
          版型和尺寸仅保存在这个浏览器。设计文件只在当前页处理，刷新后请重新选择文件。示例使用独立的
          175 cm 人台，不更改你的尺寸。
        </p>
      </div>
    </div>
  )
}
function App({
  makeSuit,
  first,
  initial,
  initialWarning,
}: {
  initialWarning: string
  makeSuit: Awaited<ReturnType<typeof createTemplate>>
  first: MeshData
  initial: Inputs
}) {
  const [inputs, setInputs] = useState(initial),
    [unit, setUnit] = useState<Unit>('cm')
  const [warning, setWarning] = useState(initialWarning)
  const [guide, setGuide] = useState(!initialWarning && entry === 'pattern')
  const [lab, setLab] = useState(!initialWarning && (entry === 'simulation' || entry === 'sewn'))
  const [confirmed, confirm] = useState(
    () => !initialWarning && resumeBody(initial, first.bodyRevision),
  )
  const [example, setExample] = useState<MeshData>()
  const [focus, setFocus] = useState<Key>(),
    [selected, setPinned] = useState<Key>()
  const [phonePortrait, setPhonePortrait] = useState(sideLayout.matches)
  const [drafting, setDrafting] = useState<Key>()
  useEffect(() => {
    const resize = () => {
      // Keep the same editor mounted if a phone is turned during entry.
      if (!sideLayout.matches && drafting) setFocus(drafting)
      setPhonePortrait(sideLayout.matches)
    }
    sideLayout.addEventListener('change', resize)
    return () => sideLayout.removeEventListener('change', resize)
  }, [drafting])
  const [mobile, setMobile] = useState(mobileLayout.matches)
  const [reset, setReset] = useState(false)
  useEffect(() => {
    const resize = () => setMobile(mobileLayout.matches)
    mobileLayout.addEventListener('change', resize)
    return () => mobileLayout.removeEventListener('change', resize)
  }, [])
  const [busy, setBusy] = useState(false),
    [error, setError] = useState(''),
    [notice, setNotice] = useState('')
  const [art, setArt] = useState<Design>(),
    [showBody, setShowBody] = useState(true),
    [help, setHelp] = useState(false),
    [expanded, setExpanded] = useState(false)
  const [sheet, setSheet] = useState<Detent>('medium')
  const [progress, setProgress] = useState(0)
  const current = useRef<AbortController | undefined>(undefined)
  const cancel = () => current.current?.abort()
  const input = useRef<HTMLInputElement>(null),
    alertTimer = useRef<number>(0)
  const [mesh, setMesh] = useState(first),
    [fitting, setFitting] = useState(false)
  const [proofArt, setProofArt] = useState<PrintView>()
  const [visible, onDisplay] = useState<Artwork>()
  const wearer = example ?? mesh
  const project = usePattern(wearer, confirmed || !!example, !!example, art)
  const { transfer } = project
  const { page, previous, push, back, measure } = useNavigation(
    confirmed ? 'upload' : 'body',
    () => [confirmed, !!art && !art.coverage, !!transfer.output],
    leave,
  )
  const measuring = !lab && !guide && page === 'body'
  const split = phonePortrait && measuring && !warning
  const pinned = split ? (selected ?? 'chest') : selected
  const editKey = focus ?? (split ? pinned : undefined)
  const review = page === 'review' && !lab && !guide
  const checkSize = useRef<Key | undefined>(undefined)
  function checkMeasurements(key?: Key) {
    checkSize.current = example ? undefined : key
    measure()
  }
  function leave(next: Page) {
    setExpanded(false)
    setProofArt(undefined)
    onDisplay(undefined)
    setSheet('medium')
    const field = next === 'body' ? checkSize.current : undefined
    checkSize.current = undefined
    setFocus(field)
    if (field) setPinned(field)
    setError('')
    if (next === 'body' || next === 'upload') {
      cancel()
      if (example) {
        setArt(undefined)
        setExample(undefined)
        project.reset()
      }
    }
    setLab(false)
    setGuide(false)
  }
  function tools(dest?: 'simulation' | 'pattern') {
    if (dest && warning && !example) return toast('请先核对已填尺寸')
    setExpanded(false)
    setFocus(undefined)
    setSheet('medium')
    setGuide(dest === 'pattern')
    setLab(dest === 'simulation')
    const url = new URL(location.href)
    url.searchParams.delete('map')
    url.searchParams.delete('cut')
    if (dest || example) url.searchParams.set('view', dest ?? 'husky')
    else url.searchParams.delete('view')
    history.replaceState(history.state, '', url)
  }
  function previousPage() {
    if (busy) cancel()
    if (lab || guide) tools()
    else if (focus) setFocus(undefined)
    else if (page !== 'body') back()
  }
  // A valid draft can be examined on both models, but never reaches storage,
  // simulation or download until the user confirms this measurement.
  const [trial, setTrial] = useState<Inputs>()
  const [preview, setPreview] = useState<{ inputs: Inputs; mesh: MeshData }>()
  useEffect(() => {
    if (!editKey || !trial) {
      setPreview(undefined)
      return
    }
    let current = true
    const timer = window.setTimeout(async () => {
      try {
        const body = await makeSuit(trial)
        if (current && body.residual <= 1) setPreview({ inputs: trial, mesh: body })
      } catch {
        // Keep the saved mesh. Confirmation reports any fit error inline.
      }
    }, 140)
    return () => {
      current = false
      clearTimeout(timer)
    }
  }, [editKey, trial, makeSuit])
  const live = editKey && trial && preview?.inputs === trial ? preview : undefined
  const viewMesh = live?.mesh ?? wearer
  function toast(msg: string) {
    setNotice(msg)
    clearTimeout(alertTimer.current)
    alertTimer.current = window.setTimeout(() => setNotice(''), 2600)
  }
  useEffect(() => {
    if (!initialWarning && first.bodyRevision && resumeBody(initial)) {
      toast('尺寸已保留。模型已更新，请重新下载。')
    }
    return () => clearTimeout(alertTimer.current)
  }, [])
  async function change(next: Inputs) {
    if (fitting) return false
    if (keys.every((k) => next[k] === inputs[k])) return true
    setFitting(true)
    try {
      // When recovering an old draft, allow one correction at a time.
      // During normal edits, keep rejecting a change that cannot fit.
      const recovering = warning && (await restoreMeasurements(next, makeSuit))
      const nextMesh = recovering
        ? recovering.mesh
        : live && keys.every((k) => next[k] === live.inputs[k])
          ? live.mesh
          : await makeSuit(next)
      if (!Number.isFinite(nextMesh.residual) || nextMesh.residual > 1) return false
      if (recovering) setWarning(recovering.warning)
      if (!Object.keys(next).length) setPinned(undefined)
      setInputs(next)
      setMesh(nextMesh)
    } catch {
      return false
    } finally {
      setFitting(false)
    }
    invalidate()
    persist(next, false)
    return true
  }
  function persist(values: Inputs, ready: boolean) {
    try {
      saveMeasures(values, ready, ready ? mesh.bodyRevision : undefined)
    } catch {
      toast('浏览器未允许保存，本次修改仅在当前页生效')
    }
  }
  function invalidate() {
    confirm(false)
    forgetSession(mesh)
    setArt(undefined)
    setProofArt(undefined)
    onDisplay(undefined)
    project.reset()
    void import('./simulation/sewn/savedFit').then((m) => m.forgetFit()).catch(() => {})
  }
  async function clear() {
    if (Object.keys(inputs).length) {
      if (!(await change({}))) return false
    } else {
      invalidate()
      persist({}, false)
    }
    setPinned(undefined)
    return true
  }
  function downloadStandard() {
    if (warning) return
    if (confirmed) {
      push('upload')
      return
    }
    void task(async ({ signal }) => {
      await exportModel(mesh)
      signal.throwIfAborted()
      persist(inputs, true)
      confirm(true)
      push('upload')
    })
  }
  async function task(work: (controls: Controls) => Promise<void>) {
    if (current.current) return
    const controller = new AbortController()
    current.current = controller
    setProgress(0)
    setBusy(true)
    setError('')
    try {
      await work({
        signal: controller.signal,
        progress: (n) => {
          if (!controller.signal.aborted) setProgress(n)
        },
      })
    } catch (e) {
      if (controller.signal.aborted || (e instanceof DOMException && e.name === 'AbortError'))
        return
      const msg =
        e instanceof Error && /[一-龥]/.test(e.message)
          ? e.message
          : '文件处理失败，请检查原模型和贴图格式。'
      if (page === 'body') toast(msg)
      else setError(msg)
    } finally {
      if (current.current === controller) {
        current.current = undefined
        setBusy(false)
      }
    }
  }
  function load(file?: File) {
    if (!file || busy || page !== 'upload' || !confirmed) return
    task(async (controls) => {
      const result = await loadFile(file, mesh, controls)
      controls.signal.throwIfAborted()
      project.reset()
      setShowBody(true)
      setArt(result)
      setSheet('medium')
      if (!result.coverage) push('pattern')
    })
  }
  function showExample() {
    task(async (controls) => {
      const response = await fetch(import.meta.env.BASE_URL + 'examples/husky/Surface.glb', {
        signal: controls.signal,
      })
      if (!response.ok) throw Error('示例下载失败。')
      const file = new File([await response.blob()], 'Husky-Surface.glb', {
        type: 'model/gltf-binary',
      })
      const body = await makeSuit({})
      const result = await loadFile(file, body, controls)
      controls.signal.throwIfAborted()
      project.reset()
      setExample(body)
      setShowBody(true)
      setArt(result)
      push('pattern', true)
    })
  }
  useEffect(() => {
    if (entry === 'husky') showExample()
  }, [])
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return
      if (reset) setReset(false)
      else if (help) setHelp(false)
      else if (expanded) setExpanded(false)
      else if (focus) setFocus(undefined)
      else if (sheet !== 'medium') setSheet('medium')
      else if (busy) cancel()
      else previousPage()
    }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  })
  const grip = <SheetGrip value={sheet} change={setSheet} canPeek={measuring && !warning} />
  const cuts = useCutGuide(guide, wearer, toast)
  const sheetArt = !lab && !guide && page === 'pattern' ? transfer.sheet : undefined
  const drape = review ? proofArt?.field : undefined
  const display = guide || page === 'body' ? undefined : review ? (proofArt ?? art) : art
  return (
    <>
      <div
        class={
          'app flow-' +
          page +
          ' ' +
          (expanded ? 'expanded ' : '') +
          ((!split && sheet === 'full') || focus ? 'pulled ' : '') +
          (measuring && !split && sheet === 'peek' && !focus ? 'peek ' : '') +
          (measuring ? 'measuring ' : '') +
          (split && !focus ? 'split ' : '') +
          (focus ? 'editing ' : '') +
          (guide ? 'show-guide' : lab ? 'show-guide sim-open' : '')
        }
      >
        <AppHeader
          mobile={mobile}
          page={page}
          previous={previous}
          lab={lab}
          guide={guide}
          busy={busy || fitting || !!drafting}
          confirmed={confirmed}
          download={measuring && !warning ? downloadStandard : undefined}
          back={previousPage}
          toggleLab={() => tools('simulation')}
          toggleGuide={() => tools('pattern')}
          help={() => setHelp(true)}
          example={
            !lab && !guide && !art && (page === 'body' || page === 'upload')
              ? showExample
              : undefined
          }
          original={!lab && !guide && art ? () => task(() => exportModel(wearer, art)) : undefined}
          guideFile={
            !lab && !guide && page === 'upload' ? () => task(() => exportGuide(mesh)) : undefined
          }
          reset={
            measuring && (confirmed || Object.keys(inputs).length)
              ? () => setReset(true)
              : undefined
          }
        />
        <main>
          {lab ? (
            <Simulation
              grip={grip}
              expandPanel={(full = true) => mobile && setSheet(full ? 'full' : 'medium')}
              mesh={wearer}
              m={wearer.values}
              expanded={expanded}
              expand={() => setExpanded(!expanded)}
              close={() => tools()}
            />
          ) : (
            <>
              {!sheetArt ? (
                <StudioView
                  m={viewMesh.values}
                  mesh={viewMesh}
                  art={display}
                  showBody={showBody}
                  toggleBody={() => setShowBody(!showBody)}
                  field={drape}
                  detailView={review ? proofArt?.zoom : undefined}
                  simulation={!!drape}
                  simple={!guide && (!measuring || mobile)}
                  split={split && !focus && !expanded}
                  onDisplay={review ? onDisplay : undefined}
                  guide={guide ? cuts.active : undefined}
                  onSurfacePick={(point) => cuts.select(point, true)}
                  unit={unit}
                  focus={
                    measuring ? (focus ?? (expanded && !drafting ? selected : pinned)) : undefined
                  }
                  editing={!!focus || !!drafting}
                  select={setPinned}
                  inputs={measuring ? (live?.inputs ?? (warning ? undefined : inputs)) : undefined}
                  onPick={setFocus}
                  expanded={expanded}
                  expand={() => {
                    // Start in the current measurement, then allow the full
                    // view to explicitly switch back to all four callouts.
                    if (split && !expanded) setPinned(pinned)
                    setExpanded(!expanded)
                  }}
                />
              ) : (
                <ArtworkViewer
                  art={sheetArt}
                  lines={project.lines}
                  expanded={expanded}
                  expand={() => setExpanded(!expanded)}
                />
              )}
              <aside key={measuring ? 'measure' : 'project'} class="panel">
                {!focus && !split && grip}
                <div key={guide ? 'guide' : page} class="panel-inner">
                  {guide ? (
                    <PatternGuide cuts={cuts} mesh={wearer} toast={toast} close={() => tools()} />
                  ) : page === 'body' ? (
                    <Inspector
                      mesh={viewMesh}
                      warning={warning}
                      mobile={mobile}
                      sheet={sheet}
                      setSheet={setSheet}
                      reset={reset}
                      setReset={setReset}
                      clear={clear}
                      preview={setTrial}
                      split={split}
                      drafting={!!drafting}
                      setDrafting={setDrafting}
                      selected={pinned}
                      pin={setPinned}
                      showBody={() => setExpanded(true)}
                      inputs={inputs}
                      change={change}
                      unit={unit}
                      setUnit={setUnit}
                      focus={focus}
                      pick={setFocus}
                      download={downloadStandard}
                      confirmed={confirmed}
                      busy={busy}
                      fitting={fitting}
                    />
                  ) : page === 'upload' ? (
                    <UploadPanel
                      mesh={mesh}
                      art={art}
                      project={project}
                      busy={busy}
                      progress={progress}
                      error={error}
                      cancel={cancel}
                      toast={toast}
                      download={() => task(() => exportModel(mesh))}
                      open={() => input.current?.click()}
                      load={load}
                      next={() => push('pattern')}
                      measure={checkMeasurements}
                    />
                  ) : art ? (
                    <PrintPanel
                      project={project}
                      showBody={showBody}
                      review={review}
                      frame={visible && visible === proofArt ? proofArt : undefined}
                      show={setProofArt}
                      reveal={() => setSheet('medium')}
                      details={() => {
                        if (mobile) setSheet('full')
                      }}
                      art={art}
                      busy={busy}
                      progress={progress}
                      cancel={cancel}
                      saved={() => toast('已写入所选文件')}
                      back={back}
                      measure={checkMeasurements}
                      inspect={() => push('review', !!example)}
                      task={task}
                      error={error}
                    />
                  ) : null}
                </div>
              </aside>
            </>
          )}
        </main>
        <input
          hidden
          type="file"
          ref={input}
          accept=".glb,.png,.jpg,.jpeg,.webp,.zip"
          onChange={(e) => {
            load(e.currentTarget.files?.[0])
            e.currentTarget.value = ''
          }}
        />
      </div>
      {help && <Details close={() => setHelp(false)} />}
      {notice && (
        <div role="status" class="toast">
          {notice}
        </div>
      )}
    </>
  )
}
declare const __ZF_OPENINGS__: OpeningMap
const root = document.getElementById('app')!
fetch('/garment.bin')
  .then((r) => {
    if (!r.ok) throw Error()
    return r.arrayBuffer()
  })
  .then(async (data) => {
    const makeSuit = await createTemplate(data, __ZF_OPENINGS__)
    const initial = loadMeasures()
    const { mesh: first, warning } = await restoreMeasurements(initial, makeSuit)
    root.dataset.fit = first.backend
    render(
      <App first={first} initial={initial} initialWarning={warning} makeSuit={makeSuit} />,
      root,
    )
  })
  .catch(() =>
    render(
      <div class="webglError">
        无法读取衣服模板。
        <button onClick={() => location.reload()}>重新加载</button>
      </div>,
      root,
    ),
  )
