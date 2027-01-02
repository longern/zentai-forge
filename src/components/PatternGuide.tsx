import { ChevronLeft, ChevronRight, Download, Plus, RotateCcw, Upload, X } from 'lucide-preact'
import { useEffect, useMemo, useRef, useState } from 'preact/hooks'
import { download } from '../engine/art'
import type { MeshData } from '../engine/mesh'
import type { Mannequin } from '../engine/mannequin'
import { previewBody } from '../print/client'
import { along, bodyPath, boundaryRuns, type BoundaryRun } from '../cut/seams'
import { decodeCut, encodeCut } from '../cut/file'
import {
  nextCorner,
  sharedEdges,
  uncovered,
  fromSheet,
  onBody,
  onSheet,
  panelCenter,
  type Anchor,
  type Cut,
} from '../cut/mapping'

type Selection = {
  cut: Cut
  point: Anchor
  manual: boolean
  custom: boolean
  run?: BoundaryRun
  percent?: number
}
const reason = (error: unknown) => (error instanceof Error ? error.message : '无法读取剪裁文件')

export function useCutGuide(open: boolean, mesh: MeshData, toast: (message: string) => void) {
  const [active, setActive] = useState<Selection>()
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [skin, show] = useState<{ mesh: MeshData; piece: Cut['piece']; body: Mannequin }>()
  const request = useRef(0)
  async function load(file?: File) {
    const ticket = ++request.current
    setLoading(true)
    setError('')
    try {
      let source: Blob
      if (file) source = file
      else {
        const r = await fetch(import.meta.env.BASE_URL + 'cuts/ZF-Atlas-6.zfcut')
        if (!r.ok) throw Error('无法加载标准剪裁')
        source = await r.blob()
      }
      const cut = await decodeCut(source, mesh)
      if (request.current === ticket)
        setActive({
          cut,
          point: cut.points[0] ?? panelCenter(cut, 0),
          manual: false,
          custom: !!file,
        })
    } catch (error) {
      if (request.current === ticket) setError(reason(error))
    } finally {
      if (request.current === ticket) setLoading(false)
    }
  }
  useEffect(() => {
    if (open && !active && !loading) void load()
  }, [open])
  const piece = active?.cut.piece
  const body = skin?.mesh === mesh && skin.piece === piece ? skin.body : undefined
  useEffect(() => {
    if (!open || body || !piece?.includes(uncovered)) return
    const request = new AbortController()
    previewBody(
      mesh,
      Uint8Array.from(piece, (p) => (p === uncovered ? 2 : 0)),
      request.signal,
    )
      .then((body) => show({ mesh, piece, body }))
      .catch((e) => {
        if (!request.signal.aborted) setError(reason(e))
      })
    return () => request.abort()
  }, [open, mesh, piece, body])
  const runs = useMemo(() => (active ? boundaryRuns(active.cut) : []), [active?.cut])
  function select(point: Anchor, manual = false, run?: BoundaryRun, percent?: number) {
    if (active?.cut.piece[point.face] === uncovered) {
      toast('这份剪裁未覆盖该部位')
      return
    }
    setActive((prev) => prev && { ...prev, point, manual, run, percent })
  }
  function add(label: string) {
    if (!active || !label.trim()) return
    const { cut, point } = active
    let n = cut.points.length + 1
    while (cut.points.some((p) => p.id === 'p.' + n)) n++
    const saved = {
      face: point.face,
      bary: point.bary,
      id: 'p.' + n,
      label: label.trim(),
    }
    setActive({
      cut: { ...cut, points: [...cut.points, saved] },
      point: saved,
      manual: true,
      custom: true,
    })
  }
  const view = useMemo(() => {
    if (!active) return
    const dots = onSheet(active.cut, active.point)
    return {
      ...active,
      body,
      dots,
      edges: active.run?.edges ?? sharedEdges(active.cut, dots),
    }
  }, [active, body])
  return { active: view, load, select, add, error, loading, runs }
}

type Props = {
  cuts: ReturnType<typeof useCutGuide>
  mesh: MeshData
  close: () => void
  toast: (message: string) => void
}
export function PatternGuide({ cuts, mesh, close, toast }: Props) {
  const { active, load, error, loading } = cuts
  const input = useRef<HTMLInputElement>(null)
  async function save() {
    if (!active) return
    try {
      const data = await encodeCut(active.cut, mesh)
      download(new Blob([data], { type: 'application/octet-stream' }), active.cut.name + '.zfcut')
    } catch (e) {
      toast(reason(e))
    }
  }
  return (
    <div class="pattern">
      <header class="panel-title">
        <h1>版型对照</h1>
        <div class="cut-files">
          <input
            ref={input}
            hidden
            type="file"
            accept=".zfcut"
            onChange={(e) => {
              const file = e.currentTarget.files?.[0]
              e.currentTarget.value = ''
              if (file) void load(file)
            }}
          />
          {active?.custom && (
            <button
              onClick={() => load()}
              disabled={loading}
              aria-label="恢复标准剪裁"
              title="恢复标准剪裁"
            >
              <RotateCcw size={18} />
            </button>
          )}
          <button
            onClick={() => input.current?.click()}
            disabled={loading}
            aria-label="导入剪裁"
            title="导入 .zfcut"
          >
            <Upload size={18} />
            导入
          </button>
          <button
            onClick={save}
            disabled={!active || loading}
            aria-label="下载剪裁"
            title="下载 .zfcut"
          >
            <Download size={18} />
            下载
          </button>
          <button class="exit-pattern" onClick={close} aria-label="关闭版型对照">
            <X size={19} />
          </button>
        </div>
      </header>
      {error && (
        <div class="cut-error" role="alert">
          {error} <button onClick={() => load()}>{active ? '恢复标准剪裁' : '重试'}</button>
        </div>
      )}
      {active && <Correspondence active={active} cuts={cuts} mesh={mesh} toast={toast} />}
    </div>
  )
}
function Correspondence({
  active,
  cuts,
  mesh,
  toast,
}: Omit<Props, 'close'> & { active: NonNullable<Props['cuts']['active']> }) {
  const { cut, point } = active
  const { width, height, panels, points } = cut
  const { select, runs } = cuts
  const { run, percent = 50 } = active
  const path = useMemo(() => run && bodyPath(mesh, run), [mesh, run])
  function navigateRun(r: BoundaryRun, t: number, manual = false) {
    select(along(r, path && r === run ? path : bodyPath(mesh, r), t / 100), manual, r, t)
  }
  const chosen = points.find((p) => p === point)
  const i = cut.piece[point.face],
    item = panels[i]
  const { dots, edges } = active
  function coords(corner: number) {
    return cut.uv[corner * 2] * width + ' ' + cut.uv[corner * 2 + 1] * height
  }
  const xyz = onBody(mesh, point)
  const [editing, setEditing] = useState(false)
  const [hits, setHits] = useState<Anchor[]>([])
  const hitIndex = hits.indexOf(point)
  const info = useRef<HTMLDivElement>(null)
  const nameField = useRef<HTMLInputElement>(null)
  useEffect(() => {
    if (editing) nameField.current?.focus()
  }, [editing])
  const scale = Math.min(width / 1200, height / 1600)
  useEffect(() => {
    if (info.current && !run) info.current.scrollTop = 0
    setEditing(false)
  }, [point, cut])
  function choose(panel: number) {
    select(panelCenter(cut, panel))
  }
  function pick(e: MouseEvent, svg: SVGSVGElement, panel?: number) {
    if (!e.detail && panel !== undefined) return choose(panel)
    const inverse = svg.getScreenCTM()?.inverse()
    if (!inverse) return
    const { x, y } = new DOMPoint(e.clientX, e.clientY).matrixTransform(inverse)
    const choices = fromSheet(cut, x, y)
    choices.sort(
      (a, b) => Number(cut.piece[b.face] === panel) - Number(cut.piece[a.face] === panel),
    )
    if (!choices.length) {
      toast('这里没有对应的人体表面，请点裁片内部')
      return
    }
    setHits(choices)
    select(choices[0])
  }
  const number = (n: number) => Number(n.toFixed(1)).toString()
  return (
    <div class="map-inner">
      <svg
        viewBox={'0 0 ' + width + ' ' + height}
        aria-label="点选图中的裁片，查看在身体上的位置"
        class="map"
        onClick={(e) => {
          if (e.target === e.currentTarget) pick(e, e.currentTarget)
        }}
        style={{ '--map-scale': scale }}
      >
        {panels.map(({ id, outline, title, at, traces }, index) => (
          <g
            key={id}
            tabIndex={0}
            role="button"
            aria-label={id + ' ' + title}
            class={dots.some((dot) => dot.panel === index && i !== index) ? 'paired-panel' : ''}
            aria-pressed={i === index}
            onClick={(e) => pick(e, e.currentTarget.ownerSVGElement!, index)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault()
                choose(index)
              }
            }}
          >
            <path d={outline} />
            {traces && (
              <g class="inset-lines">
                {traces.visible && <path d={traces.visible} />}
                {traces.marks && <path d={traces.marks} stroke="#ce2674" stroke-width="4" />}
                {traces.inferred && (
                  <path d={traces.inferred} stroke="#c56800" stroke-dasharray="8 6" />
                )}
              </g>
            )}
            <text x={at[0]} y={at[1]} dy=".35em">
              {id}
            </text>
          </g>
        ))}
        {edges ? (
          <path
            class="pair-lines shared"
            d={edges.map((c) => 'M' + coords(c) + 'L' + coords(nextCorner(c))).join('')}
          />
        ) : (
          item.candidate && <path class="pair-lines" d={item.candidate} />
        )}
        {dots.map(({ x, y, panel, face }) => (
          <circle key={face} class="cut-dot" cx={x} cy={y} r={scale * 24}>
            <title>{panels[panel].id}</title>
          </circle>
        ))}
      </svg>
      <div class="map-detail" ref={info}>
        <header>
          <b>
            {item.id} · {item.title}
          </b>
          <div>
            <button
              aria-label="上一片"
              onClick={() => choose((i + panels.length - 1) % panels.length)}
            >
              <ChevronLeft size={17} />
            </button>
            <button aria-label="下一片" onClick={() => choose((i + 1) % panels.length)}>
              <ChevronRight size={17} />
            </button>
          </div>
        </header>
        {item.traces && (
          <p>内侧实线为手描细线，粉色为短记号，橙色虚线为推断。共边高亮沿模型的 UV 边界。</p>
        )}
        {runs.length > 0 && (
          <>
            <div class="cut-select">
              <select
                aria-label="逐段检查"
                value={run ? String(runs.indexOf(run)) : ''}
                onChange={(e) => {
                  const key = e.currentTarget.value
                  if (!key) choose(i)
                  else navigateRun(runs[Number(key)], 50)
                }}
              >
                <option value="">逐段检查 · {runs.length} 段</option>
                {runs.map((r, k) => (
                  <option key={k} value={String(k)}>
                    {k + 1} · {panels[r.a].id} / {panels[r.b].id}
                    {r.a === r.b ? ' 同片' : ''}
                  </option>
                ))}
              </select>
            </div>
            {run && path && (
              <div class="run-inspect">
                <label>
                  沿 3D 路径 {percent}%
                  <input
                    type="range"
                    min="0"
                    max="100"
                    step="1"
                    value={percent}
                    onInput={(e) => navigateRun(run, Number(e.currentTarget.value), true)}
                  />
                </label>
                <p>
                  两侧弧长 {number(run.lengthA)} / {number(run.lengthB)} px
                  <br />
                  体表折线 {number(path.pathCm)} cm
                  <br />
                  {run.closed ? '闭合环' : '端点直距 ' + number(path.chordCm) + ' cm'}
                </p>
                <small>按两侧版图和人体上的连续性分段。共边与同片开口均需对照净样确认。</small>
              </div>
            )}
          </>
        )}
        {editing ? (
          <form
            class="cut-select"
            onSubmit={(e) => {
              e.preventDefault()
              const label = new FormData(e.currentTarget).get('label')
              if (typeof label === 'string' && label.trim()) {
                cuts.add(label)
                toast('已添加关键点，下载剪裁即可保留')
              }
            }}
          >
            <input
              name="label"
              aria-label="关键点名称"
              placeholder="关键点名称"
              ref={nameField}
              required
              maxLength={48}
            />
            <button>添加</button>
            <button type="button" onClick={() => setEditing(false)} aria-label="取消添加">
              <X size={16} />
            </button>
          </form>
        ) : (
          <div class="cut-select">
            <select
              aria-label="关键点"
              value={chosen?.id ?? ''}
              onChange={(e) => {
                const next = points.find((p) => p.id === e.currentTarget.value)
                if (next) select(next)
              }}
            >
              {!chosen && (
                <option value="" disabled>
                  自由选点
                </option>
              )}
              {points.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.label}
                </option>
              ))}
            </select>
            {!chosen && points.length < 2048 && (
              <button aria-label="添加关键点" title="添加关键点" onClick={() => setEditing(true)}>
                <Plus size={20} />
              </button>
            )}
          </div>
        )}
        {hits.length > 1 && hitIndex >= 0 && (
          <button
            class="cut-alternative"
            onClick={() => select(hits[(hitIndex + 1) % hits.length])}
          >
            重叠面 {hitIndex + 1}/{hits.length} · 切换
          </button>
        )}
        <div class="cut-coordinates" aria-live="polite">
          <div>
            人体 <b>{xyz.map(number).join('  ')} cm</b>
          </div>
          {dots.map(({ panel, x, y }) => (
            <div>
              版图 {panels[panel].id}{' '}
              <b>
                {number(x)}　{number(y)}
              </b>
            </div>
          ))}
        </div>
        <p class="cut-caption">
          {edges ? '青线为网格对应边，橙点为同一位置。' : '轻点人体或版图选点。'}
        </p>
        <small>
          {cut.name} · {panels.length} 片 ·{' '}
          <span>
            {width} × {height}
          </span>
        </small>
        {item.detail && <p>{item.detail}</p>}
        {item.clue && <p>{item.clue}</p>}
        <small>
          {!edges && item.candidate ? '橙线为推测缝边。' : ''}
          版图使用参考坐标，仅供对照，不影响生产导出。
        </small>
      </div>
    </div>
  )
}
