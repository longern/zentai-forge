import { useLayoutEffect, useMemo, useRef, useState } from 'preact/hooks'
import {
  Download,
  FileImage,
  Files,
  Layers,
  ScanLine,
  CircleCheck,
  CircleAlert,
} from 'lucide-preact'
import { download, type Design } from '../engine/art'
import PrintedSuit, { type PrintView } from './PrintedSuit'
import { directInk, presets, plan, type Format } from '../print/plan'
import type { GuideMode } from '../print/guides'
import {
  exportGuides,
  checkPrint,
  saveChecked,
  canSaveDirectly,
  type Controls,
} from '../print/client'
import regions from '../engine/regions.json'

import type { MeshData } from '../engine/mesh'
import { overlay, type Proof } from '../print/proof'

function rejectedAreas(proof: Proof, canIncrease: boolean) {
  if (proof.ok) return
  const invalid = proof.hands.filter((item) => !item.paired)
  if (invalid.length)
    return invalid.map((item) => item.name).join('、') + ' 分片或次序异常，请核对手指的 UV。'
  const failed = [...proof.pieces, ...proof.hands].filter((item) => !item.ok)
  const worst = failed.sort((a, b) => a.rate - b.rate)[0]
  const summary = worst
    ? failed.length +
      ' 个区域未通过。最低为' +
      worst.name +
      '，达标率 ' +
      (100 * worst.rate).toFixed(2) +
      '%。'
    : '整件达标率不足 99%。'
  return (
    summary +
    (proof.overall.lost
      ? '存在图案缺失，请核对透明区域和裁片边缘。'
      : canIncrease
        ? '请提高输出分辨率后复查。'
        : '请检查色差和原始设计。')
  )
}

const views = {
  flat: '版图',
  original: '原模型',
  actual: '回贴',
  errors: '色差',
  distortion: '形变',
}
type Mode = keyof typeof views
type Props = {
  mesh: MeshData
  show: (art?: PrintView) => void
  reveal: () => void
  art: Design
  lines: GuideMode
  setLines: (v: GuideMode) => void
  back: () => void
  busy: boolean
  error: string
  task: (run: (controls: Controls) => Promise<void>) => void
  progress: number
  cancel: () => void
  saved: () => void
}
export default function PrintPanel({
  art,
  mesh,
  show,
  reveal,
  lines,
  setLines,
  back,
  busy,
  error,
  task,
  progress,
  cancel,
  saved,
}: Props) {
  const directModel = directInk(art.source)
  const [scale, setScale] = useState(directModel ? 15 : 0),
    [width, setWidth] = useState('150')
  const [format, setFormat] = useState<Format>('png'),
    [direct, setDirect] = useState(false)
  const cm = Number(width)
  const { size, valid, available, cmHeight, outputPpi, sourcePpi } = plan(art.source, scale, cm)
  const low = outputPpi < 150
  const needed = 3 * Math.ceil((cm * 150) / 2.54 / 3)
  const scroll = useRef<HTMLDivElement>(null)
  // A UI change invalidates the previous file in the same render, even
  // when the worker replies late or the user rapidly toggles a control.
  const job = useMemo(
    () => ({ format, size, cm, source: art.source, outlines: regions }),
    [format, scale, width, art, mesh],
  )
  const [verified, setVerified] = useState<{
    job: typeof job
    result: Awaited<ReturnType<typeof checkPrint>>
  }>()
  const checked = verified?.job === job ? verified.result : undefined
  const [mode, setMode] = useState<Mode>('flat')
  const [wearing, wear] = useState(false)
  const [requested, request] = useState(false)
  const proof = checked?.proof
  const rejection =
    proof &&
    rejectedAreas(
      proof,
      presets.some(({ scale: s }) => {
        const alternative = plan(art.source, s, cm)
        return alternative.available && alternative.size.width > size.width
      }),
    )
  const image = useMemo(
    () =>
      checked?.proof.ok && checked.file
        ? {
            canvas: art.canvas,
            readback: checked.readback,
            name: checked.name,
          }
        : undefined,
    [art, checked],
  )
  useLayoutEffect(() => {
    setVerified(undefined)
    setMode('flat')
    wear(false)
    request(false)
    return () => show()
  }, [job, show])
  function switchView(next: Mode) {
    if (!proof || !checked) return
    setMode(next)
    show(
      next === 'flat'
        ? undefined
        : next === 'original'
          ? art
          : next === 'actual'
            ? {
                canvas: art.canvas,
                readback: checked.readback,
                name: checked.name,
              }
            : { ...art, binding: overlay(proof, next) },
    )
  }
  function switchPage(suit: boolean) {
    if (suit === wearing) return
    reveal()
    setMode('flat')
    show()
    wear(suit)
    scroll.current?.scrollTo(0, 0)
    if (suit) {
      request(true)
      if (!checked && !busy) run()
    }
  }
  const [savingGuides, setSavingGuides] = useState(false)
  const saveGuides = () =>
    task(async (controls) => {
      setSavingGuides(true)
      try {
        const inferred = lines === 'all'
        const file = await exportGuides(size, cm, inferred, controls)
        download(
          file,
          'Zentai-reference-' +
            (inferred ? 'with-estimates' : 'visible') +
            '-' +
            size.width +
            '.png',
        )
      } finally {
        setSavingGuides(false)
      }
    })
  const run = () =>
    task(async (controls) => {
      if (checked?.file && checked.proof.ok) {
        if (direct) {
          await saveChecked(checked.file, checked.name, controls.signal)
          saved()
        } else download(checked.file, checked.name)
        return
      }
      const result = await checkPrint(job, mesh, art.binding, controls)
      setVerified({ job, result })
      if (scroll.current) scroll.current.scrollTop = 0
    })
  return (
    <>
      <header class="panel-title print-title">
        <h1>
          印花<span>设置</span>
        </h1>
        <div class="choices" role="group" aria-label="版图视图">
          <button aria-pressed={!wearing} onClick={() => switchPage(false)}>
            平面版图
          </button>
          <button
            aria-pressed={wearing}
            disabled={!valid || !available || (!wearing && busy)}
            onClick={() => switchPage(true)}
          >
            缝合成衣
          </button>
        </div>
      </header>
      {requested && image && (
        <PrintedSuit
          mesh={mesh}
          cm={cm}
          active={wearing}
          image={image}
          show={show}
          reveal={reveal}
          back={() => switchPage(false)}
        />
      )}
      {!(wearing && image) && (
        <>
          <div ref={scroll} class="panel-scroll import print">
            {wearing && !image && (
              <section class="printed-suit">
                {busy ? (
                  <div role="status" class="suit-state">
                    <i class="loader" />
                    {progress < 64 ? '生成印花版图' : '核对实际印花'} · {progress}%
                  </div>
                ) : (
                  <p role="alert" class="warn">
                    {rejection
                      ? '回贴未通过，已暂停试缝。' + rejection
                      : error || '未取得本次印花，请返回平面版图重试。'}
                  </p>
                )}
                <p>
                  试缝使用本次导出的文件。回贴通过后，沿 11 片净线取图，求解整件布料的拉合和受力。
                </p>
              </section>
            )}
            {!wearing && (
              <>
                {proof && (
                  <section class="proof-result" aria-label="回贴检查">
                    <div class={'proof-title ' + (proof.ok ? 'passed' : 'failed')} role="status">
                      {proof.ok ? <CircleCheck size={19} /> : <CircleAlert size={19} />}
                      <strong>回贴{proof.ok ? '通过' : '未通过'}</strong>
                      <span>{(proof.overall.rate * 100).toFixed(3)}% 达标</span>
                    </div>
                    <div class="choices" role="group" aria-label="回贴对照">
                      {(Object.keys(views) as Mode[]).map((k) => (
                        <button key={k} aria-pressed={mode === k} onClick={() => switchView(k)}>
                          {views[k]}
                        </button>
                      ))}
                    </div>
                    <p>
                      {mode === 'distortion' ? (
                        <>
                          橙红色区域占体表 {(100 * proof.overall.stretched).toFixed(1)}
                          %。这里的小圆展开后长轴超过短轴的两倍。要看布料拉伸，请切到「缝合成衣 →
                          伸长」。
                        </>
                      ) : (
                        <>
                          {mode === 'errors'
                            ? '橙红色面内有超差采样点。'
                            : mode === 'actual'
                              ? '由导出文件缩小回贴，检查读取原始像素。'
                              : ''}
                          {proof.overall.total.toLocaleString('zh-CN')} 点中 {proof.overall.failed}{' '}
                          点超差，
                          {proof.overall.lost} 点丢失。
                          {rejection && '已暂停导出。' + rejection}
                        </>
                      )}
                    </p>
                    <details>
                      <summary>分区与十指 · 回贴和形变</summary>
                      <p>
                        比较预乘色与透明度，任一通道误差大于 8/255 即超差。整件至少 99%
                        达标，各分区和指尖至少
                        98%，不允许不透明点完全丢失。另核对指尖分片和次序。最大偏差 {proof.worst}
                        /255。
                      </p>
                      <p>
                        右列是小圆展开后长轴超过短轴两倍的体表占比。回贴检查只核对颜色，缝合成衣另算受力。
                      </p>
                      <div class="proof-row">
                        <span>分区</span>
                        <span>回贴达标</span>
                        <span>形变超过 2∶1</span>
                      </div>
                      {[...proof.pieces, ...proof.hands].map((r) => (
                        <div class={'proof-row ' + (r.ok ? '' : 'failed')} key={r.name}>
                          <span>{r.name}</span>
                          <span>
                            {'paired' in r && !r.paired
                              ? '分片异常'
                              : r.lost
                                ? r.lost + ' 点丢失'
                                : (100 * r.rate).toFixed(2) + '%'}
                          </span>
                          <span>{(100 * r.stretched).toFixed(1)}%</span>
                        </div>
                      ))}
                      <p>
                        {!art.binding &&
                          (art.source.model
                            ? '材质以裁切前的渲染结果为基准。'
                            : '以输入贴图为基准，原图是否对位需要目检。')}
                        回贴只检验图案，不验证缝合或压强。
                      </p>
                    </details>
                  </section>
                )}
                <div class="file">
                  <FileImage />
                  <div>
                    <b>{art.name}</b>
                    <small>
                      {directModel
                        ? '模型材质 · UV 直绘'
                        : (art.source.model ? '材质贴图上限 ' : '原图 ') +
                          art.source.width +
                          ' × ' +
                          art.source.height +
                          ' px'}{' '}
                      · 11 个分区
                    </small>
                  </div>
                </div>
                <fieldset class="trace-settings" disabled={mode !== 'flat' || busy}>
                  <legend>版图参考线</legend>
                  <div class="choices" role="group" aria-label="参考线图层">
                    {(
                      [
                        ['off', '隐藏'],
                        ['outline', '外轮廓'],
                        ['visible', '原图细线'],
                        ['all', '含推断'],
                      ] as const
                    ).map(([id, label]) => (
                      <button key={id} aria-pressed={lines === id} onClick={() => setLines(id)}>
                        {label}
                      </button>
                    ))}
                  </div>
                  <p>
                    蓝色为手描内线，粉色为指间和指端短记号。橙色虚线为遮挡或不清晰处的推断，不能直接裁剪。
                  </p>
                </fieldset>
                <fieldset disabled={busy}>
                  <legend>输出宽度（像素）</legend>
                  <div class="choices" role="group" aria-label="印花分辨率">
                    {presets.map((item) => (
                      <button
                        key={item.scale}
                        disabled={!plan(art.source, item.scale, cm).available}
                        aria-pressed={scale === item.scale}
                        onClick={() => setScale(item.scale)}
                      >
                        {directModel && item.scale === 0 ? '预览尺寸' : item.label}
                      </button>
                    ))}
                  </div>
                  <div class="physical">
                    <label for="print-width">印刷宽度</label>
                    <input
                      id="print-width"
                      type="number"
                      inputMode="decimal"
                      min="1"
                      max="1000"
                      step="any"
                      value={width}
                      onInput={(e) => setWidth(e.currentTarget.value)}
                      aria-invalid={!valid}
                    />
                    <span>cm</span>
                  </div>
                  <div class="print-spec">
                    <strong>
                      {size.width} × {size.height} px
                    </strong>
                    {valid && (
                      <span>
                        {cm} × {+cmHeight.toFixed(2)} cm
                      </span>
                    )}
                    {valid && (
                      <small>
                        {directModel
                          ? 'WebGPU · 4× 抗锯齿'
                          : (art.source.model ? '贴图上限 ' : '原图 ') +
                            sourcePpi.toFixed(1) +
                            ' PPI'}
                        　·　输出 {outputPpi.toFixed(1)} PPI
                      </small>
                    )}
                  </div>
                  {!valid ? (
                    <p class="error" role="alert">
                      请输入 1 到 1000 cm 的印刷宽度。
                    </p>
                  ) : !available ? (
                    <p class="error" role="alert">
                      输出超过原始贴图尺寸，请选择可用档位。
                    </p>
                  ) : low ? (
                    <p class="quality">
                      低于 150 PPI，建议仅作校样。
                      {!directModel && sourcePpi < 150
                        ? `此宽度需要至少 ${needed} × ${(needed / 3) * 4} px 的原始图案，已停用放大。`
                        : '请提高输出像素或核对印刷宽度。'}
                    </p>
                  ) : null}
                  <button class="row-btn" disabled={!valid || !available} onClick={saveGuides}>
                    <Download />
                    下载透明细线层{lines === 'all' ? '（含推断）' : ''}
                  </button>
                  <h2>导出格式</h2>
                  <div class="choices" role="group" aria-label="导出格式">
                    <button aria-pressed={format === 'png'} onClick={() => setFormat('png')}>
                      <FileImage size={16} />
                      整图 PNG
                    </button>
                    <button aria-pressed={format === 'zip'} onClick={() => setFormat('zip')}>
                      <Files size={16} />
                      分区 ZIP
                    </button>
                  </div>
                  {format === 'zip' && (
                    <p>
                      含 11 张透明 PNG 和像素坐标清单。 保留清单、文件名和尺寸，修改后可重新导入。
                    </p>
                  )}
                  {canSaveDirectly && (
                    <button
                      class="row-btn toggle"
                      role="switch"
                      aria-checked={direct}
                      onClick={() => setDirect(!direct)}
                    >
                      直接写入磁盘
                      <i />
                    </button>
                  )}
                  <p>
                    通过回贴检查后可保存同一份文件。参考线单独下载，与整图同尺寸。印花不含参考线、缝份和放码。
                  </p>
                </fieldset>
              </>
            )}
          </div>
          <footer class="actions">
            {error && !wearing && (
              <p role="alert" class="error">
                {error}
              </p>
            )}
            {busy && <progress aria-label="导出进度" value={progress} max={100} />}
            <button
              class="primary"
              disabled={busy || !valid || !available || proof?.ok === false}
              onClick={run}
            >
              {!busy && (!checked ? <ScanLine /> : format === 'zip' ? <Layers /> : <Download />)}
              {busy
                ? savingGuides
                  ? '正在生成细线层 ' + progress + '%'
                  : checked
                    ? '正在保存…'
                    : (progress < 64 ? '正在生成 ' : '正在回贴 ') + progress + '%'
                : !checked
                  ? '检查回贴'
                  : proof?.ok
                    ? '导出 ' + format.toUpperCase()
                    : '回贴未通过'}
              {!busy && (
                <small class="print-size" aria-hidden="true">
                  {size.width} × {size.height}
                </small>
              )}
            </button>
            <button
              class="reset"
              onClick={busy ? cancel : wearing ? () => switchPage(false) : back}
            >
              {busy ? '取消处理' : wearing ? '返回平面版图' : '返回 3D 预览'}
            </button>
          </footer>
        </>
      )}
    </>
  )
}
