import { useState } from 'preact/hooks'
import { ArrowRight, Box, Copy, Download, FileImage, Upload, X } from 'lucide-preact'
import { hints, type Design } from '../engine/art'
import type { MeshData } from '../engine/mesh'
import type { PatternState } from './usePattern'
import { amount } from './StudioView'
import type { Key } from '../engine/measurements'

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
  measure: (key?: Key) => void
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
  measure,
}: Props) {
  const [drag, over] = useState(false)
  const [prompt, show] = useState(false)
  const { fit } = project
  const ready = art && !art.coverage
  const problem = error || fit.error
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
                  : art.source.model?.textures.length
                    ? '已载入 ' + art.source.model.textures.length + ' 张贴图'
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
          <p class="error remedy" role="alert">
            {problem}
            {!error && fit.error && (
              <button disabled={busy} onClick={() => fit.command('reuse')}>
                {fit.retryLabel}
              </button>
            )}
          </p>
        ) : fit.warning ? (
          <p class="error remedy" role="alert">
            {fit.warning.message}
            <button disabled={busy} onClick={() => measure(fit.warning?.key)}>
              {fit.checkLabel}
            </button>
          </p>
        ) : art?.coverage ? (
          <p role="alert" class="error">
            模型缺少部分表面，目前只能预览。要展开印花，请保留完整网格，将露肤处设为透明。
          </p>
        ) : (
          !art && (
            <p>
              上传带图案的 GLB，版图会自动展开。支持重新展开 UV
              和多张内嵌贴图。单独上传图片时，请使用原 UV 模板。
            </p>
          )
        )}
        {!!art?.blank && <p class="warn">当前图案是纯色，请确认设计已写入文件。</p>}
        {art ? (
          <button class="copy-brief" disabled={busy} onClick={download}>
            <Download size={17} />
            重新下载标准 GLB
          </button>
        ) : (
          <button class="copy-brief" onClick={copy}>
            <Copy size={17} />
            复制给 AI 的说明
          </button>
        )}
        {prompt && !art && (
          <textarea autoFocus readOnly onFocus={(e) => e.currentTarget.select()} value={hints} />
        )}
        <button class="drop-callout" disabled={busy} onClick={open}>
          <Upload size={26} />
          {drag ? '松开上传' : '点按或拖入设计文件'}
        </button>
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
