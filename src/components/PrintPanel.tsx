import { useState } from 'preact/hooks'
import { Download, FileImage, Files, Layers } from 'lucide-preact'
import { download, type Design } from '../engine/art'
import { directInk, presets, plan, type Format } from '../print/plan'
import { print, canSaveDirectly, type Controls } from '../print/client'
import regions from '../engine/regions.json'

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
  const run = () =>
    task(async (controls) => {
      const result = await print(
        { format, size, cm, source: art.source, outlines: regions },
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
                  : (art.source.model ? '贴图上限 ' : '原图 ') + sourcePpi.toFixed(1) + ' PPI'}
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
            <p>含 11 张透明 PNG 和像素坐标清单。 保留清单、文件名和尺寸，修改后可重新导入。</p>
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
        </fieldset>
      </div>
      <footer class="actions">
        {error && (
          <p role="alert" class="error">
            {error}
          </p>
        )}
        {busy && <progress aria-label="导出进度" value={progress} max={100} />}
        <button class="primary" disabled={busy || !valid || !available} onClick={run}>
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
