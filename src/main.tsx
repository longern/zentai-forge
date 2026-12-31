import AppHeader from './components/AppHeader'
import SheetGrip from './components/SheetGrip'
import type { Detent } from './components/sheet'
import type { GuideMode } from './print/guides'
import ArtworkViewer from './components/ArtworkViewer'
import PrintPanel from './components/PrintPanel'
import type { PrintView } from './components/PrintedSuit'
import type { Controls } from './print/client'
import Simulation from './components/Simulation'
import { PatternGuide, useCutGuide } from './components/PatternGuide'
import { render } from 'preact'
import { useState, useEffect, useRef } from 'preact/hooks'
import {
  ChevronRight,
  Copy,
  Download,
  FileBox,
  Layers,
  Upload,
  X,
  Box,
  ScanLine,
  ArrowRight,
} from 'lucide-preact'
import { Inspector } from './components/Inspector'
import StudioView, { type Unit } from './components/StudioView'
import { loadMeasures, storageKey, type Key, type Inputs, keys } from './engine/measurements'
import { createTemplate, type MeshData } from './engine/mesh'
import { exportModel, hints, loadFile, exportGuide, type Design } from './engine/art'
import './style.css'
import './components/measurements.css'
import './components/simulation.css'

const mobileLayout = matchMedia('(max-width:800px)')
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
        <h2>1　量体并下载白模</h2>
        <p>
          手机上轻点左上角标题切换设计流程，上下拖动面板可调整高度。先填已知的贴身净尺寸。轻点尺寸查看量法示意，点「全部」可按部位查找{' '}
          {keys.length}{' '}
          项尺寸。「≈」表示自动估算，清空单项可恢复估算。点「完成」或切到相邻尺寸时保存。拖动模型旋转，双指缩放，双击复位。材质颜色只用于预览。白模使用
          GNM Body 拟合。站姿经过骨盆和脊柱调整，用于印花预览。手指和脚趾长度为估算值。
        </p>
        <p>
          尺寸保存在本机浏览器。GLB
          的几何形状会体现你的身体尺寸。把文件交给外部工具前，请确认你认可对方的数据政策。
        </p>
        <h2>2　在自己的 AI 工具里设计</h2>
        <p>
          将 GLB 和角色设计图交给支持保留原网格与 UV 的纹理工具。可在「导入设计」复制提示词并下载 UV
          模板。普通生图工具不一定能输出兼容文件。
        </p>
        <h2>3　导回并核对版图</h2>
        <p>
          使用原尺寸导回单网格 GLB，或导入按模板排布的 3:4 贴图，还可以导回标准白模的 11 分区
          ZIP。保留原尺寸与 UV
          的线性细分可以导入。整面删去头套、手套等部分时，肤色人台会补齐缺口，仅用于预览。3D
          预览会缩小大图，印花导出使用原始素材。双指或滚轮缩放查看原图，轻点「1:1」检查像素细节。所有文件在本机解析。
        </p>
        <p>
          这套 11 区 UV
          以参考图的中央连片和左右五对轮廓为基础。点「版型对照」可以查看各片对应的身体部位和候选缝边。后头、掌片、拇指、鞋底的分区为推测。导出文件为像素图稿，未校准实物比例、缝份或面料缩率，打样前须由版师复核。
        </p>
        <h2>4　查看试穿效果</h2>
        <p>
          进入「展开版图」后，先模拟把空白裁片缝在身上，再按布料伸展后的位置印上图案。点「全身」可以放大手掌、脚底等部位。用「看原设计」和「看试穿」对照同一位置。
        </p>
        <p>
          选「查看最紧处」可在衣服和纸样上找到拉伸最大的位置。展开「试穿详情」能对比布料贴在身上和可以滑动时的结果。两次都通过才会生成印花。模拟只反映静止站姿，实际压力和穿着感受还需打样确认。
        </p>
        <h2>5　保存印花</h2>
        <p>
          在「平面版图」查看裁片，蓝线用于缝合，粉线用于裁剪。选择分辨率和保存格式，生成后会用实际文件核对图案，通过后才能保存。试穿模型使用缩小的图案，仅供预览。
        </p>
        <p>
          按显示的尺寸印制，避免缩放。缝线和裁剪线会单独保存为透明图层。PPI
          表示每英寸的像素数。位图最多按原尺寸输出。模型的顶点色和纯色材质可在选定的分辨率直接绘制。
        </p>
        <h2>哈士奇示例</h2>
        <p>
          示例使用默认 175 cm 标准衣壳和顶点色，头部透明。和其他 GLB
          一样，在本机校验并展开。示例原件重新导入时请使用默认尺寸。
        </p>
        <h2>弹力实验</h2>
        <p>
          手机上从右上角「更多」进入，桌面端点顶部心电波形图标。按当前量体数据试算贴合、压强和拉伸，或对照原
          UV 的缝边差异。实验用的弹性与阈值可自行修改，结果不能用于医疗或穿戴安全判断。
        </p>
      </div>
    </div>
  )
}
function App({
  makeSuit,
  first,
  initial,
}: {
  makeSuit: Awaited<ReturnType<typeof createTemplate>>
  first: MeshData
  initial: Inputs
}) {
  const [inputs, setInputs] = useState(initial),
    [unit, setUnit] = useState<Unit>('cm')
  const [guide, setGuide] = useState(
    () => new URLSearchParams(location.search).get('view') === 'pattern',
  )
  const [lab, setLab] = useState(() =>
    ['simulation', 'sewn'].includes(new URLSearchParams(location.search).get('view') ?? ''),
  )
  function toggleLab(v: boolean) {
    setFocus(undefined)
    setLab(v)
    setSheet('medium')
    setGuide(false)
    setExpanded(false)
    const url = new URL(location.href)
    if (v) url.searchParams.set('view', 'simulation')
    else {
      url.searchParams.delete('view')
      url.searchParams.delete('cut')
      url.searchParams.delete('map')
    }
    history.replaceState(null, '', url)
  }
  const [openSample] = useState(() => new URLSearchParams(location.search).get('view') === 'husky')
  const [step, setStep] = useState(openSample ? 1 : 0),
    [focus, setFocus] = useState<Key>(),
    [pinned, setPinned] = useState<Key | null>()
  const [mobile, setMobile] = useState(mobileLayout.matches)
  const [reset, setReset] = useState(false)
  useEffect(() => {
    const resize = () => setMobile(mobileLayout.matches)
    mobileLayout.addEventListener('change', resize)
    return () => mobileLayout.removeEventListener('change', resize)
  }, [])
  const selected = pinned === undefined && mobile ? 'chest' : (pinned ?? undefined)
  const measuring = !lab && !guide && step === 0
  const [busy, setBusy] = useState(false),
    [error, setError] = useState(''),
    [notice, setNotice] = useState('')
  const [art, setArt] = useState<Design>(),
    [help, setHelp] = useState(false),
    [expanded, setExpanded] = useState(false)
  const [drag, setDrag] = useState(false),
    [sheet, setSheet] = useState<Detent>('medium')
  const [lines, setLines] = useState<GuideMode>('off'),
    [progress, setProgress] = useState(0)
  const current = useRef<AbortController | undefined>(undefined)
  const cancel = () => current.current?.abort()
  const [showPrompt, setPrompt] = useState(false)
  const input = useRef<HTMLInputElement>(null),
    alertTimer = useRef<number>(0)
  const [mesh, setMesh] = useState(first),
    [fitting, setFitting] = useState(false)
  // A valid draft can be examined on both models, but never reaches storage,
  // simulation or download until the user confirms this measurement.
  const [trial, setTrial] = useState<Inputs>()
  const [preview, setPreview] = useState<{ inputs: Inputs; mesh: MeshData }>()
  useEffect(() => {
    if (!focus || !trial) {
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
  }, [focus, trial, makeSuit])
  const live = focus && trial && preview?.inputs === trial ? preview : undefined
  const viewMesh = live?.mesh ?? mesh
  const m = mesh.values
  function toast(msg: string) {
    setNotice(msg)
    clearTimeout(alertTimer.current)
    alertTimer.current = window.setTimeout(() => setNotice(''), 2600)
  }
  async function change(next: Inputs) {
    if (fitting) return false
    if (keys.every((k) => next[k] === inputs[k])) return true
    setFitting(true)
    try {
      const nextMesh =
        live && keys.every((k) => next[k] === live.inputs[k]) ? live.mesh : await makeSuit(next)
      if (!Number.isFinite(nextMesh.residual) || nextMesh.residual > 1) return false
      if (!Object.keys(next).length) setPinned(undefined)
      setInputs(next)
      setMesh(nextMesh)
    } catch {
      return false
    } finally {
      setFitting(false)
    }
    try {
      localStorage.setItem(storageKey, JSON.stringify(next))
      localStorage.removeItem('zf-measures-v1')
    } catch {
      toast('浏览器未允许保存，本次修改仅在当前页生效')
    }
    return true
  }
  function go(next: number) {
    if (busy || fitting) return
    if (next === 2 && art?.coverage) {
      toast('缺片模型仅供试穿，请导入完整模型或原 UV 贴图后展开。')
      return
    }
    setGuide(false)
    if (lab) toggleLab(false)
    setStep(next)
    setError('')
    setSheet('medium')
    setFocus(undefined)
    setPrompt(false)
  }
  async function task(work: (controls: Controls) => Promise<void>) {
    if (busy) return
    const controller = new AbortController()
    current.current = controller
    setProgress(0)
    setBusy(true)
    setError('')
    try {
      await work({ signal: controller.signal, progress: setProgress })
    } catch (e) {
      if (e instanceof DOMException && e.name === 'AbortError') return
      const msg =
        e instanceof Error && /[\u4e00-\u9fff]/.test(e.message)
          ? e.message
          : '文件处理失败，请检查原模型和贴图格式。'
      if (step === 0) toast(msg)
      else setError(msg)
    } finally {
      current.current = undefined
      setBusy(false)
    }
  }
  function load(file?: File) {
    if (!file || busy) return
    task(async (controls) => {
      const result = await loadFile(file, mesh, controls)
      setArt(result)
      setStep(1)
      setSheet('medium')
      setPrompt(false)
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
      setArt(await loadFile(file, await makeSuit({}), controls))
      setPrompt(false)
      setSheet('medium')
    })
  }
  useEffect(() => {
    if (openSample) showExample()
  }, [])
  function openInput() {
    input.current?.click()
  }
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        if (reset) setReset(false)
        else if (help) setHelp(false)
        else if (expanded) setExpanded(false)
        else if (focus) setFocus(undefined)
        else if (guide) setGuide(false)
        else if (selected && !lab && step === 0 && sheet === 'medium') setPinned(null)
        else if (lab && sheet === 'medium') toggleLab(false)
        else setSheet('medium')
      }
    }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  }, [reset, help, expanded, guide, lab, sheet, focus, selected, step])
  const grip = <SheetGrip value={sheet} change={setSheet} canPeek={measuring} />
  const cuts = useCutGuide(guide, mesh, toast)
  const [proofArt, setProofArt] = useState<PrintView>()
  const drape = !guide && step === 2 ? proofArt?.field : undefined
  const display = guide || step === 0 ? undefined : step === 2 ? (proofArt ?? art) : art
  const render3D = guide || step !== 2 || !art || !proofArt?.sheet
  return (
    <>
      <div
        class={
          'app ' +
          (expanded ? 'expanded ' : '') +
          (sheet === 'full' || focus ? 'pulled ' : sheet === 'peek' ? 'peek ' : '') +
          (measuring ? 'measuring ' : '') +
          (focus ? 'editing ' : '') +
          (guide ? 'show-guide' : lab ? 'show-guide sim-open' : '')
        }
      >
        <AppHeader
          mobile={mobile}
          step={step}
          lab={lab}
          guide={guide}
          busy={busy || fitting}
          go={go}
          toggleLab={() => toggleLab(!lab)}
          toggleGuide={() => {
            if (lab) toggleLab(false)
            setFocus(undefined)
            setGuide(!guide)
            setSheet('medium')
          }}
          help={() => setHelp(true)}
          reset={measuring && Object.keys(inputs).length ? () => setReset(true) : undefined}
        />
        <main>
          {lab ? (
            <Simulation
              grip={grip}
              expandPanel={(full = true) => mobile && setSheet(full ? 'full' : 'medium')}
              mesh={mesh}
              m={m}
              expanded={expanded}
              expand={() => setExpanded(!expanded)}
              close={() => toggleLab(false)}
            />
          ) : (
            <>
              {render3D ? (
                <StudioView
                  m={viewMesh.values}
                  mesh={viewMesh}
                  art={display}
                  field={drape}
                  detailView={!guide && step === 2 ? proofArt?.zoom : undefined}
                  simulation={!!drape}
                  guide={guide ? cuts.active : undefined}
                  onSurfacePick={(point) => cuts.select(point, true)}
                  unit={unit}
                  focus={step === 0 && !guide ? (focus ?? selected) : undefined}
                  editing={!!focus}
                  select={(k) => setPinned(k ?? null)}
                  inputs={measuring ? (live?.inputs ?? inputs) : undefined}
                  onPick={setFocus}
                  expanded={expanded}
                  expand={() => setExpanded(!expanded)}
                />
              ) : (
                <ArtworkViewer
                  art={proofArt?.sheet ?? art}
                  lines={lines}
                  expanded={expanded}
                  expand={() => setExpanded(!expanded)}
                />
              )}
              <aside class="panel">
                {!focus && grip}
                <div key={guide ? -1 : step} class="panel-inner">
                  {guide ? (
                    <PatternGuide
                      cuts={cuts}
                      mesh={mesh}
                      toast={toast}
                      close={() => {
                        setSheet('medium')
                        setGuide(false)
                      }}
                    />
                  ) : step === 0 ? (
                    <Inspector
                      mesh={viewMesh}
                      mobile={mobile}
                      full={mobile && sheet === 'full'}
                      reset={reset}
                      setReset={setReset}
                      preview={setTrial}
                      selected={selected}
                      pin={(k) => {
                        setPinned(k)
                        setSheet('medium')
                      }}
                      showBody={() => setExpanded(true)}
                      inputs={inputs}
                      change={change}
                      unit={unit}
                      setUnit={setUnit}
                      focus={focus}
                      pick={setFocus}
                      download={() => task(() => exportModel(mesh))}
                      expand={() => setSheet('full')}
                      busy={busy}
                      fitting={fitting}
                    />
                  ) : step === 1 ? (
                    <>
                      <header class="panel-title">
                        <h1>{mobile ? '设计文件' : '导入设计'}</h1>
                      </header>
                      <div class="panel-scroll import">
                        <button
                          class={'drop ' + (drag ? 'over' : '')}
                          disabled={busy}
                          onClick={openInput}
                          onDragOver={(e) => {
                            e.preventDefault()
                            setDrag(true)
                          }}
                          onDragLeave={() => setDrag(false)}
                          onDrop={(e) => {
                            e.preventDefault()
                            setDrag(false)
                            load(e.dataTransfer?.files[0])
                          }}
                        >
                          {busy ? (
                            <>
                              <span class="loader" />
                              <b>
                                正在读取文件
                                {progress > 0 ? ' ' + progress + '%' : '…'}
                              </b>
                            </>
                          ) : art ? (
                            <>
                              <FileBox />
                              <b>{art.name}</b>
                              <span>
                                {art.source.model
                                  ? '模型材质 · UV 直绘'
                                  : `${art.source.width} × ${art.source.height} px`}
                                　·　轻点替换
                              </span>
                            </>
                          ) : (
                            <>
                              <Upload />
                              <b>选择或拖入设计文件</b>
                              <span>GLB、3:4 贴图或 11 分区 ZIP</span>
                            </>
                          )}
                        </button>
                        {art?.coverage && (
                          <p class="hint">
                            肤色部分是人台，仅供试穿。缺片没有对应的裁剪版型，请导入完整 GLB 或原 UV
                            贴图后展开。
                          </p>
                        )}
                        {art?.blank && !art.coverage && (
                          <p class="hint">当前贴图是纯色。请确认 AI 工具是否已经写入设计。</p>
                        )}
                        {art && !art.original && art.source.width > art.canvas.width && (
                          <p class="hint">
                            3D 预览和预览 GLB 已缩小。展开版图会读取原图，请保留原始设计文件。
                          </p>
                        )}
                        {error && (
                          <p role="alert" class="error">
                            {error}
                          </p>
                        )}
                        <>
                          <h2>交给自己的 AI 工具</h2>
                          <p>
                            推荐使用原 UV 的 3:4 高清 PNG。大图请用 8 位 RGB 或 RGBA
                            非交错格式，最高 18000 × 24000 px。GLB 限 48 MiB，贴图与分区包限 512
                            MiB。
                          </p>
                          <button
                            class="row-btn"
                            onClick={async () => {
                              try {
                                await navigator.clipboard.writeText(hints)
                                toast('已复制设计提示词')
                              } catch {
                                setPrompt(!showPrompt)
                              }
                            }}
                          >
                            <Copy />
                            复制设计提示词
                            <ChevronRight />
                          </button>
                          {showPrompt && (
                            <textarea
                              readOnly
                              onFocus={(e) => e.currentTarget.select()}
                              value={hints}
                            />
                          )}
                          <button
                            class="row-btn"
                            disabled={busy}
                            onClick={() => task(() => exportGuide(mesh))}
                          >
                            <ScanLine />
                            下载 UV 模板
                            <Download />
                          </button>
                        </>
                        {art && (
                          <button
                            class="row-btn"
                            disabled={busy}
                            onClick={() => task(() => exportModel(mesh, art))}
                          >
                            <Box />
                            {art.original
                              ? '下载导入原件'
                              : art.source.width > art.canvas.width
                                ? '下载预览 GLB'
                                : '下载设计 GLB'}
                            <Download />
                          </button>
                        )}
                      </div>
                      <footer class="actions">
                        <button
                          class="primary"
                          disabled={busy}
                          onClick={() => (art && !art.coverage ? go(2) : openInput())}
                        >
                          {art && !art.coverage ? (
                            <>
                              <Layers />
                              展开版图
                            </>
                          ) : (
                            <>
                              <Upload />
                              {art?.coverage ? '替换设计' : '导入设计'}
                            </>
                          )}
                        </button>
                        <button
                          class="reset"
                          onClick={() =>
                            busy
                              ? cancel()
                              : art
                                ? (setArt(undefined), setError(''))
                                : showExample()
                          }
                        >
                          {busy ? '取消处理' : art ? '移除设计' : '试用哈士奇示例'}
                        </button>
                      </footer>
                    </>
                  ) : !art ? (
                    <>
                      <header class="panel-title">
                        <h1>展开版图</h1>
                      </header>
                      <div class="empty">
                        <Layers />
                        <h2>先导入一份设计</h2>
                        {error ? (
                          <p role="alert" class="error">
                            {error}
                          </p>
                        ) : (
                          <p>使用自己的文件，或通过示例查看 11 个印花分区。</p>
                        )}
                      </div>
                      <footer class="actions">
                        <button class="primary" disabled={busy} onClick={() => go(1)}>
                          前往导入设计
                          <ArrowRight />
                        </button>
                        <button class="reset" disabled={busy} onClick={showExample}>
                          {busy ? '正在加载示例…' : '试用哈士奇示例'}
                        </button>
                      </footer>
                    </>
                  ) : (
                    <PrintPanel
                      mesh={mesh}
                      show={setProofArt}
                      reveal={() => setSheet('medium')}
                      art={art}
                      lines={lines}
                      setLines={setLines}
                      busy={busy}
                      progress={progress}
                      cancel={cancel}
                      saved={() => toast('已写入所选文件')}
                      back={() => go(1)}
                      task={task}
                      error={error}
                    />
                  )}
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
const root = document.getElementById('app')!
fetch('/garment.bin')
  .then((r) => {
    if (!r.ok) throw Error()
    return r.arrayBuffer()
  })
  .then(async (data) => {
    const makeSuit = await createTemplate(data)
    let initial = loadMeasures()
    let first = await makeSuit(initial)
    if (!Number.isFinite(first.residual) || first.residual > 1) {
      initial = {}
      first = await makeSuit(initial)
    }
    root.dataset.fit = first.backend
    render(<App first={first} initial={initial} makeSuit={makeSuit} />, root)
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
