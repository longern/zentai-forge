import Simulation from './components/Simulation'
import { panels, PatternGuide, guideTexture } from './components/PatternGuide'
import { render } from 'preact'
import { useState, useEffect, useMemo, useRef } from 'preact/hooks'
import {
  Activity,
  CircleHelp,
  ChevronRight,
  Copy,
  Download,
  FileBox,
  Layers,
  Upload,
  Check,
  X,
  Box,
  FileImage,
  ScanLine,
  PersonStanding,
  Maximize2,
  Minimize2,
  ArrowRight,
} from 'lucide-preact'
import { Inspector } from './components/Inspector'
import StudioView, { type Unit } from './components/StudioView'
import { loadMeasures, storageKey, type Key, type Measures } from './engine/measurements'
import { createTemplate, type MeshData } from './engine/mesh'
import {
  exportLayout,
  exportModel,
  hints,
  loadFile,
  renderLayout,
  exportGuide,
  type Artwork,
} from './engine/art'
import { examplePath, loadHusky } from './engine/husky'
import './style.css'
import './components/simulation.css'

const steps = [
  { name: '量体建模', Icon: PersonStanding },
  { name: '导入设计', Icon: Upload },
  { name: '展开版图', Icon: Layers },
]
const formats = [
  { name: 'PNG', desc: '透明底整张图', id: 'png' },
  { name: 'SVG', desc: '图稿与矢量轮廓', id: 'svg' },
  { name: 'ZIP', desc: '11 张分区图', id: 'zip' },
] as const
function Layout({
  art,
  lines,
  expanded,
  expand,
}: {
  art: Artwork
  lines: boolean
  expanded: boolean
  expand: () => void
}) {
  const holder = useRef<HTMLDivElement>(null)
  const [zoom, setZoom] = useState(1)
  useEffect(() => {
    const c = renderLayout(art, lines, Math.min(2, art.canvas.width / 1200))
    holder.current!.replaceChildren(c)
  }, [art, lines])
  return (
    <section class="studio flat">
      <div class="tools">
        <div class="glass zoom">
          {[1, 1.5, 2].map((z) => (
            <button key={z} aria-pressed={zoom === z} onClick={() => setZoom(z)}>
              {z * 100}%
            </button>
          ))}
        </div>
        <button aria-label={expanded ? '退出全屏' : '全屏预览'} class="circle glass" onClick={expand}>
          {expanded ? <Minimize2 /> : <Maximize2 />}
        </button>
      </div>
      <div class="layout-view">
        <div ref={holder} class="paper" style={{ height: zoom * 100 + '%', width: zoom * 100 + '%' }} />
      </div>
    </section>
  )
}
function SampleDownloads() {
  return (
    <>
      <a class="row-btn" href={examplePath + 'seams.png'} download="Husky-seams.png">
        <ScanLine />
        主体缝线示意图
        <Download />
      </a>
      <a class="row-btn" href={examplePath + 'tail.png'} download="Husky-tail.png">
        <Layers />
        尾巴拼片图
        <Download />
      </a>
    </>
  )
}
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
          填写贴身净尺寸。轻点数值可直接输入，点「更多尺寸」可设置内腿长、颈围等。拖动模型旋转，双指缩放，双击复位。材质颜色只用于预览。采用
          GNM Body 的形状基底拟合 15 项尺寸，保留标准 A
          姿。模型用于印花预览，姿势、手指和脚趾长度为估算值。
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
          使用原尺寸导回单网格 GLB，或导入按模板排布的 3:4
          贴图。直接导入图片时只能检查比例，需要你旋转模型核对图案。所有文件在本机解析。
        </p>
        <p>
          这套 11 区 UV
          以参考图的中央连片和左右五对轮廓为基础。点「版型对照」可以查看各片对应的身体部位和候选缝边。后头、掌片、拇指、鞋底的分区为推测。导出文件为像素图稿，未校准实物比例、缝份或面料缩率，打样前须由版师复核。
        </p>
        <h2>哈士奇示例</h2>
        <p>
          在「导入设计」轻点「试用哈士奇示例」，可旋转查看无头连体衣、背中拉链和卷尾。示例固定使用 175 cm
          人形及配套的 11 片主体图稿，尾巴单独展开。量体、版型对照和弹力实验仍使用标准衣壳。
        </p>
        <h2>弹力实验</h2>
        <p>
          从顶部心电波形图标进入。按当前量体数据试算贴合、压强和拉伸，或对照原 UV
          的缝边差异。实验用的弹性与阈值可自行修改，结果不能用于医疗或穿戴安全判断。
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
  initial: Measures
}) {
  const [m, setM] = useState(initial),
    [unit, setUnit] = useState<Unit>('cm')
  const [guide, setGuide] = useState(() =>
    new URLSearchParams(location.search).get('view') === 'pattern' ? 0 : -1,
  )
  const [lab, setLab] = useState(() => new URLSearchParams(location.search).get('view') === 'simulation')
  function toggleLab(v: boolean) {
    setLab(v)
    setSheet(false)
    setGuide(-1)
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
  const reference = useMemo(() => (guide < 0 ? undefined : guideTexture(guide)), [guide])
  const [openSample] = useState(() => new URLSearchParams(location.search).get('view') === 'husky')
  const [step, setStep] = useState(openSample ? 1 : 0),
    [more, setMore] = useState(false),
    [focus, setFocus] = useState<Key>()
  const [busy, setBusy] = useState(false),
    [error, setError] = useState(''),
    [notice, setNotice] = useState('')
  const [art, setArt] = useState<Artwork>(),
    [help, setHelp] = useState(false),
    [expanded, setExpanded] = useState(false)
  const [drag, setDrag] = useState(false),
    [sheet, setSheet] = useState(false)
  const [lines, setLines] = useState(true),
    [format, setFormat] = useState<(typeof formats)[number]['id']>('png')
  const [showPrompt, setPrompt] = useState(false)
  const input = useRef<HTMLInputElement>(null),
    alertTimer = useRef<number>(0)
  const [mesh, setMesh] = useState(first),
    [fitting, setFitting] = useState(false)
  const version = useRef(0),
    lastFit = useRef(initial)
  const swipe = useRef(0)
  function toast(msg: string) {
    setNotice(msg)
    clearTimeout(alertTimer.current)
    alertTimer.current = window.setTimeout(() => setNotice(''), 2600)
  }
  async function change(next: Measures) {
    if (JSON.stringify(m) === JSON.stringify(next)) return
    setM(next)
    setFitting(true)
    const id = ++version.current
    try {
      const nextMesh = await makeSuit(next)
      if (id !== version.current) return
      if (nextMesh.residual > 1 || !Number.isFinite(nextMesh.residual)) throw Error()
      lastFit.current = next
      setMesh(nextMesh)
    } catch {
      if (id !== version.current) return
      setM(lastFit.current)
      toast('这组尺寸超出模型的拟合范围，请核对后再试')
      return
    } finally {
      if (id === version.current) setFitting(false)
    }
    try {
      localStorage.setItem(storageKey, JSON.stringify(next))
    } catch {
      toast('浏览器未允许保存，本次修改仅在当前页生效')
    }
  }
  function go(next: number) {
    if (busy || fitting) return
    setGuide(-1)
    if (lab) toggleLab(false)
    setStep(next)
    setError('')
    setSheet(false)
    setMore(false)
    setFocus(undefined)
    setPrompt(false)
  }
  async function task(work: () => Promise<void>) {
    if (busy) return
    setBusy(true)
    setError('')
    try {
      await work()
    } catch (e) {
      const msg =
        e instanceof Error && /[\u4e00-\u9fff]/.test(e.message)
          ? e.message
          : '文件处理失败，请检查原模型和贴图格式。'
      if (step === 0) toast(msg)
      else setError(msg)
    } finally {
      setBusy(false)
    }
  }
  function load(file?: File) {
    if (!file || busy) return
    task(async () => {
      const result = await loadFile(file, mesh)
      setArt(result)
      setStep(1)
      setSheet(false)
      setPrompt(false)
    })
  }
  function showExample() {
    task(async () => {
      setArt(await loadHusky())
      setPrompt(false)
      setSheet(false)
    })
  }
  useEffect(() => {
    if (openSample) showExample()
  }, [])
  useEffect(() => {
    const sample = art?.sample
    return () => sample?.dispose()
  }, [art])
  function openInput() {
    input.current?.click()
  }
  function pick(k: Key) {
    setSheet(true)
    setMore(!['height', 'head', 'chest', 'waist', 'hip', 'shoulder', 'arm'].includes(k))
    setTimeout(() => document.getElementById('measure-' + k)?.focus(), 75)
  }
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        if (help) setHelp(false)
        else if (expanded) setExpanded(false)
        else if (guide >= 0) setGuide(-1)
        else if (lab && !sheet) toggleLab(false)
        else setSheet(false)
      }
    }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  }, [help, expanded, guide, lab, sheet])
  const grip = (
    <button
      class="grip"
      aria-label={sheet ? '收起面板' : '展开面板'}
      onPointerDown={(e) => {
        swipe.current = e.clientY
        e.currentTarget.setPointerCapture(e.pointerId)
      }}
      onPointerUp={(e) => {
        const dy = e.clientY - swipe.current
        if (Math.abs(dy) > 15) setSheet(dy < 0)
      }}
      onClick={(e) => {
        if (Math.abs(e.clientY - swipe.current) < 15 || !e.detail) setSheet(!sheet)
      }}
    >
      <i />
    </button>
  )
  const display = reference ?? (step === 0 ? undefined : art)
  const render3D = guide >= 0 || step !== 2 || !art
  return (
    <>
      <div
        class={
          'app ' +
          (expanded ? 'expanded ' : '') +
          (sheet ? 'pulled ' : '') +
          (guide >= 0 ? 'show-guide' : lab ? 'show-guide sim-open' : '')
        }
      >
        <header class="navbar">
          <div class="brand">
            <img width="35" height="35" src="/forge.svg" alt="" />
            Zentai Forge
          </div>
          <nav aria-label="设计流程" style={{ '--step': step }}>
            {steps.map(({ name, Icon }, i) => (
              <button
                key={name}
                disabled={busy || fitting}
                onClick={() => go(i)}
                aria-current={!lab && guide < 0 && step === i ? 'page' : undefined}
              >
                <Icon size={18} />
                {name}
              </button>
            ))}
          </nav>
          <div class="nav-tools">
            <button
              class="support"
              title="弹力实验"
              aria-label="弹力实验"
              aria-pressed={lab}
              disabled={busy || fitting}
              onClick={() => toggleLab(!lab)}
            >
              <Activity size={21} />
              <span>弹力实验</span>
            </button>
            <button
              class="support"
              aria-label="版型对照"
              aria-pressed={guide >= 0}
              disabled={busy || fitting}
              onClick={() => {
                if (lab) toggleLab(false)
                setGuide(guide >= 0 ? -1 : 0)
                setSheet(false)
              }}
            >
              <ScanLine size={21} />
              <span>版型对照</span>
            </button>
            <button class="support" aria-label="使用指南" onClick={() => setHelp(true)}>
              <CircleHelp size={21} />
              <span>使用指南</span>
            </button>
          </div>
        </header>
        <main>
          {lab ? (
            <Simulation
              grip={grip}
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
                  m={m}
                  mesh={mesh}
                  art={display}
                  guideYaw={panels[guide]?.yaw}
                  unit={unit}
                  focus={focus}
                  onPick={pick}
                  expanded={expanded}
                  expand={() => setExpanded(!expanded)}
                />
              ) : (
                <Layout
                  art={art}
                  lines={lines}
                  expanded={expanded}
                  expand={() => setExpanded(!expanded)}
                />
              )}
              <aside class="panel">
                {grip}
                <div key={guide >= 0 ? -1 : step} class="panel-inner">
                  {guide >= 0 ? (
                    <PatternGuide
                      index={guide}
                      choose={setGuide}
                      close={() => {
                        setSheet(false)
                        setGuide(-1)
                      }}
                    />
                  ) : step === 0 ? (
                    <Inspector
                      m={m}
                      change={change}
                      unit={unit}
                      setUnit={setUnit}
                      focus={focus}
                      pick={setFocus}
                      download={() => task(() => exportModel(mesh))}
                      more={more}
                      setMore={(v) => {
                        setMore(v)
                        setSheet(v)
                      }}
                      busy={busy}
                      fitting={fitting}
                    />
                  ) : step === 1 ? (
                    <>
                      <header class="panel-title">
                        <h1>导入设计</h1>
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
                              <b>正在检查模型…</b>
                            </>
                          ) : art ? (
                            <>
                              <FileBox />
                              <b>{art.name}</b>
                              <span>
                                {art.sample
                                  ? '175 cm 固定示例'
                                  : `${art.canvas.width} × ${art.canvas.height} px`}
                                　·　轻点替换
                              </span>
                            </>
                          ) : (
                            <>
                              <Upload />
                              <b>选择或拖入设计文件</b>
                              <span>GLB 或 3:4 的 PNG、JPG、WebP 贴图</span>
                            </>
                          )}
                        </button>
                        {art?.blank && (
                          <p class="hint">当前贴图是纯色。请确认 AI 工具是否已经写入设计。</p>
                        )}
                        {error && (
                          <p role="alert" class="error">
                            {error}
                          </p>
                        )}
                        {art?.sample ? (
                          <>
                            <h2>示例文件</h2>
                            <p>转到背面可查看拉链和卷尾。衣身展开为 11 片，尾巴另分 4 片。</p>
                            <SampleDownloads />
                          </>
                        ) : (
                          <>
                            <h2>交给自己的 AI 工具</h2>
                            <p>
                              把标准 GLB 和设计图一起交给支持保留 UV 的纹理工具。要求它只更改基础色贴图。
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
                        )}
                        {art && (
                          <button
                            class="row-btn"
                            disabled={busy}
                            onClick={() => task(() => exportModel(mesh, art))}
                          >
                            <Box />
                            下载设计 GLB
                            <Download />
                          </button>
                        )}
                      </div>
                      <footer class="actions">
                        <button
                          class="primary"
                          disabled={busy}
                          onClick={() => (art ? go(2) : openInput())}
                        >
                          {art ? (
                            <>
                              <Layers />
                              展开版图
                            </>
                          ) : (
                            <>
                              <Upload />
                              导入设计
                            </>
                          )}
                        </button>
                        <button
                          class="reset"
                          disabled={busy}
                          onClick={() => (art ? (setArt(undefined), setError('')) : showExample())}
                        >
                          {art ? '移除设计' : '试用哈士奇示例'}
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
                    <>
                      <header class="panel-title">
                        <h1>展开版图</h1>
                      </header>
                      <div class="panel-scroll import">
                        <div class="file">
                          <FileImage />
                          <div>
                            <b>{art.name}</b>
                            <small>
                              {art.canvas.width} × {art.canvas.height} px · 11 个分区
                            </small>
                          </div>
                        </div>
                        <button
                          class="row-btn toggle"
                          role="switch"
                          aria-checked={lines}
                          onClick={() => setLines(!lines)}
                        >
                          显示参考轮廓
                          <i />
                        </button>
                        <h2>导出格式</h2>
                        {formats.map((f) => (
                          <button
                            class="row-btn format"
                            key={f.id}
                            aria-pressed={format === f.id}
                            onClick={() => setFormat(f.id)}
                          >
                            <b>{f.name}</b>
                            <span>{f.desc}</span>
                            {format === f.id && <Check />}
                          </button>
                        ))}
                        {art.sample && <SampleDownloads />}
                        <p>
                          {art.sample
                            ? '示例采用预先校正的无头版图，踝部按 8% 缩量试排。缝线为推算结果，未标定实物比例和缝份。'
                            : '这是按 UV 展开的印花图稿，未标定实物比例和缝份。请先由版师确认裁片与拼接方向。'}
                        </p>
                        {error && (
                          <p role="alert" class="error">
                            {error}
                          </p>
                        )}
                      </div>
                      <footer class="actions">
                        <button
                          class="primary"
                          disabled={busy}
                          onClick={() => task(() => exportLayout(art, format))}
                        >
                          <Download />
                          {busy ? '正在导出…' : '导出 ' + format.toUpperCase()}
                        </button>
                        <button class="reset" disabled={busy} onClick={() => go(1)}>
                          返回 3D 预览
                        </button>
                      </footer>
                    </>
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
          accept=".glb,.png,.jpg,.jpeg,.webp"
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
    const initial = loadMeasures()
    const first = await makeSuit(initial)
    root.dataset.fit = first.backend
    render(<App first={first} initial={initial} makeSuit={makeSuit} />, root)
  })
  .catch(() =>
    render(
      <div class="webglError">
        无法读取衣服模板。<button onClick={() => location.reload()}>重新加载</button>
      </div>,
      root,
    ),
  )
