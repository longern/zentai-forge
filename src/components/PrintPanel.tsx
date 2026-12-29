import { useState } from 'preact/hooks'
import { Download, FileImage, Files, Layers } from 'lucide-preact'
import { layoutRegions, download, type Design } from '../engine/art'
import { presets, plan, type Format } from '../print/plan'
import { print, canSaveDirectly, type Controls } from '../print/client'
import type { ComponentChildren } from 'preact'

type Props = {
  art: Design
  lines: boolean
  toggle: () => void
  back: () => void
  busy: boolean
  error: string
  task: (run: (controls: Controls) => Promise<void>) => void
  progress: number
  cancel: () => void
  saved: () => void
  children?: ComponentChildren
}
export default function PrintPanel({
  art,
  lines,
  toggle,
  back,
  busy,
  error,
  task,
  progress,
  cancel,
  saved,
  children,
}: Props) {
  const [scale, setScale] = useState(10),
    [width, setWidth] = useState('150')
  const [format, setFormat] = useState<Format>('png'),
    [direct, setDirect] = useState(false)
  const cm = Number(width)
  const { size, valid, cmHeight, outputPpi, sourcePpi } = plan(art.source, scale, cm)
  const magnified = valid && sourcePpi < outputPpi
  const run = () =>
    task(async (controls) => {
      const result = await print(
        { format, size, cm, source: art.source, outlines: layoutRegions(art), sample: !!art.sample },
        controls,
        direct,
      )
      if (result.file) download(result.file, result.name)
      else saved()
    })
  return (
    <>
      <header class="panel-title">
        <h1>印花设置</h1>
      </header>
      <div class="panel-scroll import print">
        <div class="file">
          <FileImage />
          <div>
            <b>{art.name}</b>
            <small>
              原图 {art.source.width} × {art.source.height} px · 11 个分区
            </small>
          </div>
        </div>
        <button
          class="row-btn toggle reference-toggle"
          role="switch"
          aria-checked={lines}
          onClick={toggle}
        >
          显示参考轮廓
          <i />
        </button>
        <fieldset disabled={busy}>
          <legend>印花分辨率</legend>
          <div class="choices" role="group" aria-label="印花分辨率">
            {presets.map((item) => (
              <button
                key={item.scale}
                aria-pressed={scale === item.scale}
                onClick={() => setScale(item.scale)}
              >
                {item.label}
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
                原图 {Math.round(sourcePpi)} PPI　·　输出 {Math.round(outputPpi)} PPI
              </small>
            )}
          </div>
          {!valid ? (
            <p class="error" role="alert">
              请输入 1 到 1000 cm 的印刷宽度。
            </p>
          ) : (
            (magnified || sourcePpi < 150 || outputPpi < 150) && (
              <p class="quality">
                {magnified ? '输出将放大原图，细节仍受原图限制。' : '当前印刷精度低于 150 PPI。'}
                {sourcePpi < 150
                  ? '建议换用更高清的原图或减小印刷宽度。'
                  : outputPpi < 150
                    ? '建议提高输出分辨率。'
                    : ''}
              </p>
            )
          )}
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
              含 11 张透明 PNG 和像素坐标清单。
              {!art.sample && '保留清单、文件名和尺寸，修改后可重新导入。'}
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
          <p>印刷宽度控制整图的物理尺寸。参考轮廓仅供预览，图稿未含缝份和放码。</p>
          {art.sample && <p>示例使用无头版图，踝部按 8% 缩量试排。尾巴单独展开。</p>}
        </fieldset>

        {children}
      </div>
      <footer class="actions">
        {error && (
          <p role="alert" class="error">
            {error}
          </p>
        )}
        {busy && <progress aria-label="导出进度" value={progress} max={100} />}
        <button class="primary" disabled={busy || !valid} onClick={run}>
          {!busy && (format === 'zip' ? <Layers /> : <Download />)}
          {busy ? '正在导出 ' + progress + '%' : '导出 ' + format.toUpperCase()}
          {!busy && (
            <small class="print-size" aria-hidden="true">
              {size.width} × {size.height}
            </small>
          )}
        </button>
        <button class="reset" onClick={busy ? cancel : back}>
          {busy ? '取消导出' : '返回 3D 预览'}
        </button>
      </footer>
    </>
  )
}
