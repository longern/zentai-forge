import { useState } from 'preact/hooks'
import { ArrowRight, Box, Copy, Download, FileImage, Upload, X } from 'lucide-preact'
import { hints, type Design } from '../engine/art'
import type { MeshData } from '../engine/mesh'
import type { PatternState } from './usePattern'
import { amount } from './StudioView'
import { issue } from './PrintDetails'

interface Props {
  mesh: MeshData
  art?: Design
  project: PatternState
  busy: boolean
  progress: number
  error: string
  cancel: () => void
  toast: (t: string) => void
  download: () => void
  open: () => void
  load: (file?: File) => void
  next: () => void
  back: () => void
}
export default function UploadPanel({
  mesh,
  art,
  project,
  busy,
  progress,
  error,
  cancel,
  toast,
  download,
  open,
  load,
  next,
  back,
}: Props) {
  const [drag, over] = useState(false)
  const [prompt, show] = useState(false)
  const { fit } = project
  const ready = art && !art.coverage
  const problem = error || fit.error
  const pair = fit.selected
  const failed =
    pair && !fit.valid
      ? pair.contact.report.digitalPass
        ? pair.supported
        : pair.contact
      : undefined
  async function copy() {
    try {
      await navigator.clipboard.writeText(hints)
      toast('已复制给 AI 的说明')
    } catch {
      show(!prompt)
    }
  }
  return (
    <>
      <div
        class={'panel-scroll design-file' + (drag ? ' dragging' : '')}
        onDragOver={(e) => {
          e.preventDefault()
          over(true)
        }}
        onDragLeave={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node)) over(false)
        }}
        onDrop={(e) => {
          e.preventDefault()
          over(false)
          load(e.dataTransfer?.files[0])
        }}
      >
        <div class="design-summary">
          <span class="file-symbol">{art ? <FileImage /> : <Box />}</span>
          <div>
            <h2>{art?.name ?? '标准模型'}</h2>
            <p>
              {art
                ? art.coverage
                  ? '仅供预览'
                  : '已选择设计'
                : '身高 ' + amount(mesh.values.height, 'cm') + ' cm　·　GLB'}
            </p>
          </div>
          {art ? (
            <button disabled={busy} onClick={open}>
              替换
            </button>
          ) : (
            <button onClick={download} disabled={busy} aria-label="重新下载标准 GLB">
              <Download size={21} />
            </button>
          )}
        </div>
        {problem ? (
          <p class="error" role="alert">
            {problem}
          </p>
        ) : failed ? (
          <p class="error" role="alert">
            {issue(failed.report)}请核对尺寸，或更换面料重试。
          </p>
        ) : art?.coverage ? (
          <p role="alert" class="error">
            模型缺少部分裁片。请保留完整模型，在不印花的区域使用透明贴图。
          </p>
        ) : (
          !art && (
            <p>
              把标准模型和参考图交给你的设计工具。完成后，上传带图案的 GLB
              或原尺寸贴图，版图会自动展开。
            </p>
          )
        )}
        {!!art?.blank && <p class="warn">当前图案是纯色，请确认设计已写入文件。</p>}
        {!art && (
          <button class="copy-brief" onClick={copy}>
            <Copy size={17} />
            复制给 AI 的说明
          </button>
        )}
        {prompt && (
          <textarea autoFocus readOnly onFocus={(e) => e.currentTarget.select()} value={hints} />
        )}
        {fit.error && (
          <button class="copy-brief" onClick={() => fit.command('reuse')}>
            重新生成版型
          </button>
        )}
        {failed && (
          <button class="copy-brief" onClick={back}>
            检查身体尺寸
          </button>
        )}
        <div class="drop-callout" aria-hidden="true">
          <Upload size={26} />
          {drag ? '松开上传' : '也可以将设计文件拖到这里'}
        </div>
      </div>
      <footer class="actions design-action">
        {busy ? (
          <button class="primary" onClick={cancel}>
            <X size={20} />
            取消处理{progress ? ' · ' + progress + '%' : ''}
          </button>
        ) : (
          <button class="primary" onClick={ready ? next : open}>
            {ready ? (
              <>
                <ArrowRight />
                查看平面版图
              </>
            ) : (
              <>
                <Upload />
                {art ? '替换设计' : '选择设计文件'}
              </>
            )}
          </button>
        )}
        {!busy && (
          <p>
            {fit.running
              ? (fit.caption || '正在准备版型') + '，可以先上传设计'
              : ready
                ? '设计仅在本机处理'
                : 'GLB、贴图或分区 ZIP · 仅在本机处理'}
          </p>
        )}
      </footer>
    </>
  )
}
