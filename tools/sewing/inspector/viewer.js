'use strict'
// Every chart is queried with barycentric coordinates of a child of the
// same sewn triangle. No raster lookup, nearest-color heuristic or snapping.
const $ = (id) => document.getElementById(id)
const data = JSON.parse($('payload').textContent)
$('payload').remove()
const codes = { A: '#358bd1', B: '#f0a345', C: '#0da98f', D: '#db729a', E: '#8b76d6', M: '#405675' }
const names = {
  A: '肩袖与手背',
  B: '足底与后跟',
  C: '掌心与四指',
  D: '拇指',
  E: '后头与背部',
  M: '前头、躯干与腿足',
}
const color = data.labels.map((t) => codes[t[0]])
const label = data.labels.map((t) => t + ' · ' + names[t[0]])
const decode = (k, T, source = data) => {
  const arr = Uint8Array.from(atob(source[k]), (c) => c.charCodeAt(0))
  delete source[k]
  return new T(arr.buffer)
}
const raw = decode('raw', Float32Array),
  net = decode('net', Float64Array)
const uv = decode('uv', Uint32Array)
const tri = decode('tri', Uint32Array),
  side = decode('side', Int8Array)
const parent = decode('parent', Uint32Array),
  tag = decode('tags', Uint8Array)
const mm = decode('weights', Float64Array)
const poseData = (source) => ({
  xyz: decode('surface', Float64Array, source),
  posed: decode('coords', Float64Array, source),
  colors: decode('render', Uint32Array, source),
  scene: decode('scene', Float32Array, source),
  readings: Object.fromEntries(
    ['marks', 'bounds', 'matches', 'visible', 'median', 'shape'].map((k) => [k, source[k]]),
  ),
})
const states = [poseData(data)]
if (data.table) states.push(poseData(data.table))
let tabletop = false,
  posed,
  colors,
  scene,
  center,
  extents
const N = parent.length
function sheetUV(arr) {
  const pts = new Float64Array(N * 6)
  for (let i = 0; i < N; i++) {
    const j = 3 * parent[i],
      a = 2 * uv[j],
      b = 2 * uv[j + 1],
      c = 2 * uv[j + 2]
    for (let t = 6 * i; t < 6 * i + 6; t += 2) {
      const v = mm[t],
        w = mm[t + 1],
        u = 1 - v - w
      for (let k = 0; k < 2; k++) pts[t + k] = u * arr[a + k] + v * arr[b + k] + w * arr[c + k]
    }
  }
  return pts
}
const onRaw = sheetUV(raw),
  onNet = sheetUV(net)
const field = new Float64Array(N * 6),
  shell = new Float64Array(N * 9)
function geometry(table) {
  tabletop = table
  const state = states[+table]
  Object.assign(data, state.readings)
  const [low, high] = data.bounds
  center = low.map((x, k) => (x + high[k]) / 2)
  extents = low.map((x, k) => (high[k] - x) * 0.55)
  posed = state.posed
  colors = state.colors
  scene = state.scene
  for (let j = 0; j < tri.length; j++) {
    for (let k = 0; k < 2; k++) field[2 * j + k] = posed[2 * tri[j] + k]
    for (let k = 0; k < 3; k++) shell[3 * j + k] = state.xyz[3 * tri[j] + k]
  }
}
geometry(false)
const sample = (arr, i, b, n = 2) =>
  Array.from({ length: n }, (_, k) => {
    const j = 3 * i * n + k
    return arr[j] * b[0] + arr[j + n] * b[1] + arr[j + 2 * n] * b[2]
  })
function address(i, b) {
  const [x, y] = sample(mm, i, b)
  return {
    i,
    b,
    side: side[i],
    piece: tag[i],
    uv: sample(onRaw, i, b),
    net: sample(onNet, i, b),
    flat: sample(field, i, b),
    xyz: sample(shell, i, b, 3),
    weights: [1 - x - y, x, y],
  }
}
function pick(arr, p, layer = 0, depth = null, span = Infinity) {
  let best = null,
    z = -Infinity
  for (let i = 0, j = 0; i < N; i++, j += 6) {
    if (layer && side[i] !== layer) continue
    const x = arr[j],
      y = arr[j + 1],
      bx = arr[j + 2],
      by = arr[j + 3],
      cx = arr[j + 4],
      cy = arr[j + 5]
    if (
      p[0] < Math.min(x, bx, cx) - 1e-8 ||
      p[0] > Math.max(x, bx, cx) + 1e-8 ||
      p[1] < Math.min(y, by, cy) - 1e-8 ||
      p[1] > Math.max(y, by, cy) + 1e-8
    )
      continue
    const dx = p[0] - x,
      dy = p[1] - y
    const det = (bx - x) * (cy - y) - (cx - x) * (by - y)
    if (Math.abs(det) < 1e-11) continue
    const v = (dx * (cy - y) - dy * (cx - x)) / det,
      w = ((bx - x) * dy - (by - y) * dx) / det,
      u = 1 - v - w
    if (Math.min(u, v, w) < -1e-8) continue
    if (!depth) return address(i, [u, v, w])
    const value = depth[3 * i] * u + depth[3 * i + 1] * v + depth[3 * i + 2] * w
    if (value > z && Math.abs(value) <= span / 2) {
      z = value
      best = address(i, [u, v, w])
    }
  }
  return best
}
const rounded = (v, d = 1) => v.map((x) => x.toFixed(d)).join(', ')
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
let netMode = false,
  facing = 1,
  needle = null,
  active,
  other,
  markId = -1,
  magnified = false
const svgSheet = $('sheet'),
  svgFlat = $('flat'),
  svgView = $('overlay')
const path = (pts) => 'M' + pts.map(([x, y]) => x.toFixed(3) + ' ' + y.toFixed(3)).join('L')
const pathGroup = (loops, points, flip = 1, gain = 1) =>
  loops
    .map((all, i) => {
      const d = all
        .map(
          (loop) =>
            path(loop.map((v) => [flip * points[2 * v] * gain, points[2 * v + 1] * gain])) + 'Z',
        )
        .join('')
      return d
        ? '<path data-piece="' +
            i +
            '" d="' +
            d +
            '" stroke-linejoin="round" fill-rule="evenodd" fill="' +
            color[i] +
            '"></path>'
        : ''
    })
    .join('')
function titlePieces(group) {
  for (const el of $(group).children) {
    const title = document.createElementNS('http://www.w3.org/2000/svg', 'title')
    title.textContent = label[+el.dataset.piece]
    el.append(title)
  }
}
function panelLayer() {
  $('panelLayer').innerHTML = pathGroup(
    facing > 0 ? data.forward : data.reverse,
    netMode ? onNet : onRaw,
    1,
    netMode ? 1 / data.scale : 1,
  )
}
function sheetPaths() {
  panelLayer()
  $('paperPaths').innerHTML = pathGroup(
    data.paper,
    netMode ? net : raw,
    1,
    netMode ? 1 / data.scale : 1,
  )
  titlePieces('paperPaths')
  for (const el of $('paperPaths').children) {
    el.setAttribute('stroke', color[+el.dataset.piece])
    el.setAttribute('stroke-width', magnified ? 0.85 : 3)
  }
  for (const k of ['raw', 'net'])
    $(k).setAttribute('aria-pressed', String((k === 'net') === netMode))
}
function flatPaths() {
  panelLayer()
  const front = facing === 1
  $('layerPaths').innerHTML = pathGroup(front ? data.front : data.back, posed, facing)
  titlePieces('layerPaths')
  $('layerPaths').setAttribute('stroke', '#fff')
  $('layerPaths').setAttribute('stroke-width', magnified ? 0.5 : 1.8)
  $('outline').innerHTML = front
    ? data.outline.map((q) => '<path d="' + path(q) + '" fill="none" stroke="#213654"/>').join('')
    : ''
  $('outline').setAttribute('stroke-width', magnified ? 0.7 : 2.5)
  $('outline').setAttribute('stroke-dasharray', magnified ? '2 2' : '7 7')
  for (const k of ['front', 'back'])
    $(k).setAttribute('aria-pressed', String((k === 'front') === front))
}
function pin([x, y], r, reference = false) {
  const pos = ' cx="' + x + '" cy="' + y + '" '
  return (
    '<circle' +
    pos +
    'r="' +
    r * 1.36 +
    '" fill="#fff" stroke="#10274d44" stroke-width="' +
    r * 0.13 +
    '"/><circle' +
    pos +
    'r="' +
    r +
    '" fill="' +
    (reference ? '#fff' : '#ff7415') +
    '" stroke="' +
    (reference ? '#005fdf' : '#e86611') +
    '" stroke-width="' +
    r * (reference ? 0.45 : 0.16) +
    '"/>'
  )
}
function dots(svg, coords, r) {
  const a = coords(active),
    c = other && coords(other)
  let d = ''
  if (a && c)
    d =
      '<path d="' +
      path([a, c]) +
      '" stroke="#fff" stroke-width="' +
      r * 0.53 +
      '"/><path d="' +
      path([a, c]) +
      '" stroke="#dc6411" stroke-width="' +
      r * 0.28 +
      '"/>'
  if (c) d += pin(c, r * 1.2, true)
  if (a) d += pin(a, r)
  svg.querySelector('.pins').innerHTML = d
}
function draw() {
  const i = active.piece
  const mark = data.marks[markId]
  $('pinName').textContent = mark ? '照片反查' : needle ? '当前缝边' : '选中位置'
  $('pinExpected').hidden = !mark && !needle
  $('pinExpected').textContent = needle ? '对侧缝边' : '原图标记'
  for (const el of $('paperPaths').children)
    el.setAttribute('fill-opacity', +el.dataset.piece === i ? 0.2 : 0.07)
  for (const el of $('panelLayer').children)
    el.setAttribute('fill-opacity', +el.dataset.piece === i ? 0.9 : 0.42)
  const share = facing > 0 ? data.forwardArea[i] : 1 - data.forwardArea[i]
  $('sideArea').textContent =
    data.labels[i] +
    ' 按试样面积计，' +
    (100 * share).toFixed(1) +
    '% 在' +
    (facing > 0 ? '前层' : '后层') +
    '。'
  for (const el of $('layerPaths').children)
    el.setAttribute('fill-opacity', +el.dataset.piece === i ? 1 : 0.54)
  const sheetAddress = (t) => (netMode ? t.net.map((x) => x / data.scale) : t.uv)
  const flatAddress = (t) => [facing * t.flat[0], t.flat[1]]
  function framed(svg, to, extent, full, pinRadius) {
    let [x, y] = to(active)
    let w = extent
    if (other) {
      const [a, b] = to(other)
      w = Math.max(w, Math.abs(a - x) * 1.32, Math.abs(b - y) * 1.12)
      x = (x + a) / 2
      y = (y + b) / 2
    }
    svg.setAttribute('viewBox', magnified ? [x - w / 2, y - w * 0.61, w, w * 1.22].join(' ') : full)
    // Small screens need a minimum of about four CSS pixels to tell the
    // filled marker and the ring apart, especially in the finger view.
    const r = magnified ? w / 75 : pinRadius
    const scale = svg.getScreenCTM()?.a || 1
    return Math.max(r, 3.8 / scale)
  }
  dots(svgSheet, sheetAddress, framed(svgSheet, sheetAddress, 160, '0 58 1174 1422', 14))
  dots(
    svgFlat,
    (t) => (t.side === facing ? flatAddress(t) : null),
    framed(svgFlat, flatAddress, 144, (facing > 0 ? -44 : -864) + ' -76 908 1350', 10),
  )
  const visible = facing === active.side
  $('sheetLine').textContent =
    data.labels[i] + '　' + (netMode ? rounded(active.net) + ' mm' : rounded(active.uv) + ' px')
  $('flatLine').textContent = !visible
    ? '选中点在另一层'
    : facing < 0
      ? '后层推断 · 无背面照片'
      : '照片坐标　' + rounded(active.flat) + ' px'
  $('bodyLine').textContent = (tabletop ? '桌面　' : '合缝后　') + rounded(active.xyz) + ' mm'
  $('which').textContent =
    label[i] + (mark ? '　/　' + mark.name.replace('L', ' · 左').replace('R', ' · 右') : '')
  $('source').textContent = rounded(active.uv, 2)
  $('actual').textContent = rounded(active.net, 2)
  $('point').textContent = rounded(active.xyz, 2)
  $('bary').textContent = parent[active.i] + '　' + rounded(active.weights, 4)
  $('number').textContent = mark
    ? mark.error.toFixed(1) + ' px'
    : active.side === 1
      ? '前层'
      : '后层'
  $('status').textContent = mark
    ? (mark.same ? '落在预期裁片' : '未落在预期裁片') +
      '。' +
      (!mark.visible ? '原图中心落在后层，正面只看得到相邻区域。' : '') +
      '右侧为按轮廓对齐后与照片标记的距离。'
    : '橙点为同一个布面位置。' +
      (active.side === 1 ? '平铺位置由正面轮廓推算。' : '后层按缝合关系推算，尚无照片验证。')
  $('marks').value = String(markId)
  routeDraw(sheetAddress, flatAddress)
  redraw()
}
function select(a, b = null, id = -1, align = null) {
  if (!a) {
    $('status').textContent = '此处没有裁片，已保留上一个位置。'
    return
  }
  active = a
  needle = align
  if (!align) $('routes').open = false
  other = b
  markId = id
  if (facing !== a.side) {
    facing = a.side
    flatPaths()
  }
  if (view.close) view.center = active.xyz
  draw()
}
function jump(i) {
  const m = data.marks[i]
  if (!m) return
  const actual = pick(field, m.observed, 1)
  if (!actual) {
    select(address(m.face, m.weights), null, i)
    $('pinName').textContent = '原图标记'
    $('pinExpected').hidden = true
    $('status').textContent = '此照片标记落在模型外，显示原纸样的设计点。'
    return
  }
  if (!view.close) reset(false)
  select(actual, address(m.face, m.weights), i)
}
function locate(svg, e) {
  const q = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.getScreenCTM().inverse())
  return [q.x, q.y]
}
svgSheet.onclick = (e) => {
  const q = locate(svgSheet, e)
  select(
    netMode
      ? pick(
          onNet,
          q.map((x) => x * data.scale),
        )
      : pick(onRaw, q),
  )
}
svgFlat.onclick = (e) => {
  const [x, y] = locate(svgFlat, e)
  select(pick(field, [facing * x, y], facing))
}
$('raw').onclick = $('net').onclick = (e) => {
  netMode = e.currentTarget.id === 'net'
  sheetPaths()
  draw()
}
$('front').onclick = $('back').onclick = (e) => {
  facing = e.currentTarget.id === 'front' ? 1 : -1
  flatPaths()
  draw()
}
$('magnify').onclick = () => {
  magnified = !magnified
  $('magnify').setAttribute('aria-pressed', String(magnified))
  $('magnify').textContent = magnified ? '显示全图' : '放大两张图'
  sheetPaths()
  flatPaths()
  draw()
}
// The folded edge is split at every layer change in every tested pose.
// Child barycentric weights on the two incident faces correspond to the
// very same point along the original 3D weld. No proximity lookup.
const routes = data.routes.seams
const compareRoll = data.routes.rollsDeg.length === 3
const groupColor = ['#196cde', '#7855bd', '#cb8011']
const groupTitle = compareRoll ? ['持续朝前', '持续朝后', '随转腕换面'] : ['前层', '后层', '']
const routeSelector = $('routeList')
const routeSlider = $('routePosition')
const baseRoute = routes.reduce((a, b, i) => (b.groupsMm[2] > routes[a].groupsMm[2] ? i : a), 0)
let swapRoute = false

function onEdge(part, at, lip) {
  const [face, i, j] = part.lipFaces[lip]
  const t = part.local[0] + (part.local[1] - part.local[0]) * at
  const b = [0, 0, 0]
  b[i] = 1 - t
  b[j] = t
  return address(face, b)
}
function routeScale(i) {
  const route = routes[i]
  const pct = (v) => ((v / route.lengthMm) * 100).toFixed(1) + '%'
  const band = $('routeBand')
  band.replaceChildren()
  for (const p of route.parts) {
    const e = document.createElement('i')
    e.style.background = groupColor[p.group]
    e.style.flexGrow = p.toMm - p.fromMm
    band.appendChild(e)
  }
  const legend = $('routeLegend')
  legend.replaceChildren()
  route.groupsMm.forEach((v, k) => {
    if (!groupTitle[k]) return
    const e = document.createElement('b')
    e.style.setProperty('--dot', groupColor[k])
    e.textContent = groupTitle[k] + ' ' + pct(v)
    legend.appendChild(e)
  })
}
function runRoute() {
  if (!$('routes').open) return
  const index = routeSelector.selectedIndex
  const route = routes[index]
  if (needle?.index !== index) routeScale(index)
  const d = (route.lengthMm * Number(routeSlider.value)) / Number(routeSlider.max)
  const part = route.parts.find((p) => d < p.toMm) || route.parts.at(-1)
  const local = Math.min(1, Math.max(0, (d - part.fromMm) / (part.toMm - part.fromMm)))
  const lip = swapRoute ? 1 : 0
  const front = onEdge(part, local, lip)
  const twin = onEdge(part, local, 1 - lip)
  const probe = { index, route, d, lip, part, twin }
  select(front, null, -1, probe)
}
function pickRoute(index) {
  swapRoute = false
  routeSelector.selectedIndex = (index + routes.length) % routes.length
  routeSlider.value = '5000'
  runRoute()
}
function segmentLayer(svg) {
  const line = document.createElementNS('http://www.w3.org/2000/svg', 'g')
  line.setAttribute('pointer-events', 'none')
  svg.insertBefore(line, svg.querySelector('.pins'))
  return line
}
const sheetStrokes = segmentLayer(svgSheet)
const flatStrokes = segmentLayer(svgFlat)
let lastRoute = ''
function routeDraw(sheetAddress, flatAddress) {
  if (!needle) {
    if (lastRoute) {
      sheetStrokes.replaceChildren()
      flatStrokes.replaceChildren()
      lastRoute = ''
    }
    return
  }
  const { index, d, route, lip, part, twin } = needle
  const token = [index, netMode, facing, lip, magnified, tabletop].join('/')
  if (token !== lastRoute) {
    lastRoute = token
    const plot = (group, lines) => {
      group.innerHTML = lines
        .map((v, k) => {
          const d = v.join('')
          return d
            ? '<path d="' +
                d +
                '" fill="none" stroke="' +
                groupColor[k] +
                '" vector-effect="non-scaling-stroke" stroke-linecap="round" stroke-width="2.8"/>'
            : ''
        })
        .join('')
    }
    const sheet = [[], [], []],
      flat = [[], [], []]
    for (const p of route.parts) {
      for (let k = 0; k < 2; k++) {
        const points = [onEdge(p, 0, k), onEdge(p, 1, k)]
        sheet[p.group].push(path(points.map(sheetAddress)))
        if (!k && points[0].side === facing) flat[p.group].push(path(points.map(flatAddress)))
      }
    }
    plot(sheetStrokes, sheet)
    plot(flatStrokes, flat)
  }
  if (!magnified) {
    svgSheet
      .querySelector('.pins')
      .insertAdjacentHTML('afterbegin', pin(sheetAddress(twin), 17, true))
  } else {
    $('pinExpected').hidden = true
  }
  const formatted = d.toFixed(1) + ' / ' + route.lengthMm.toFixed(1) + ' mm'
  $('routeValue').textContent = formatted
  routeSlider.setAttribute('aria-valuetext', formatted)
  $('routeInfo').textContent =
    '第 ' +
    (part.edge + 1) +
    ' / ' +
    route.intervals +
    ' 段　' +
    data.routes.rollsDeg
      .map(
        (angle, k) => (angle > 0 ? '+' : '') + angle + '° ' + (part.sides[k] === 1 ? '前' : '后'),
      )
      .join('　')
  $('which').textContent = route.name + '　' + route.lips.join(' ↔ ')
  $('number').textContent = groupTitle[part.group]
  $('status').textContent =
    '按站姿缝长定位。当前为第 ' +
    (lip + 1) +
    ' 侧，另一侧在 ' +
    data.labels[twin.piece] +
    ' 的原净线 ' +
    rounded(twin.uv, 2) +
    ' px。两侧合缝后位置相同。'
  $('swap').textContent = '切到第 ' + (2 - lip) + ' 侧'
}
routes.forEach((s, i) =>
  routeSelector.add(
    new Option(
      String(i + 1).padStart(2, '0') + '　' + s.name + ' · ' + s.lips.join(' / '),
      String(i),
    ),
  ),
)
$('routeCounts').textContent = routes.length + ' 条缝 · ' + data.routes.intervals + ' 段'
routeSelector.selectedIndex = baseRoute
$('routes').ontoggle = () => {
  if ($('routes').open) runRoute()
  else if (needle) select(active)
}
$('routePrev').onclick = () => pickRoute(routeSelector.selectedIndex - 1)
$('routeNext').onclick = () => pickRoute(routeSelector.selectedIndex + 1)
routeSelector.onchange = () => pickRoute(routeSelector.selectedIndex)
routeSlider.oninput = runRoute
$('swap').onclick = () => {
  swapRoute = !swapRoute
  runRoute()
}

$('marks').add(new Option('自由定位', '-1', false, false))
$('marks').options[0].disabled = true
data.marks.forEach((m, k) =>
  $('marks').add(
    new Option(
      String(k + 1).padStart(2, '0') + '　' + m.name.replace('L', ' · 左').replace('R', ' · 右'),
      String(k),
    ),
  ),
)
$('marks').onchange = () => jump(+$('marks').value)
$('next').onclick = () => jump((markId + 1) % data.marks.length)
$('prev').onclick = () =>
  jump(((markId < 0 ? 0 : markId) - 1 + data.marks.length) % data.marks.length)
$('edition').textContent =
  data.template +
  '　/　' +
  data.fabric +
  ' · ' +
  ({ balanced: '平衡放码', reference: '原净线', local: '小幅放码' }[data.mode] || '试样')
function updateCaption() {
  $('counts').textContent =
    '轮廓配准 · ' +
    data.matches +
    ' / ' +
    data.marks.length +
    ' 个主标记反查到预期裁片，原图中心有 ' +
    data.visible +
    ' 个朝向前层。位置中位偏差 ' +
    data.median.toFixed(1) +
    ' px。'
  $('poseLabel').textContent = tabletop ? '桌面位置 · mm' : '合缝位置 · mm'
  $('standing').setAttribute('aria-pressed', String(!tabletop))
  $('table').setAttribute('aria-pressed', String(tabletop))
  $('poseHint').textContent = tabletop
    ? '重力平铺，第三个数是距桌面高度。折边按几何推定。'
    : '白线标出合缝处。轻点反查两张平面图。'
  $('model').setAttribute(
    'aria-label',
    (tabletop ? '重力平铺' : '合缝人台') + '，拖动旋转，点击定位',
  )
}
updateCaption()

// Orthographic projection and pixel picking share the same frame and clipping.
const canvas = $('model'),
  gpu = $('gpu')
let renderer = null,
  requested = false,
  drag = null
let view
function reset(update = true) {
  view = { yaw: 0, pitch: tabletop ? -0.36 : 0, center, radius: extents[1], close: false }
  if (update) redraw()
}
function setPose(table) {
  if (table === tabletop || !active || states.length !== 2) return
  const wasClose = view.close
  geometry(table)
  reset(false)
  updateCaption()
  flatPaths()
  if (needle) runRoute()
  else if (markId >= 0) jump(markId)
  else select(address(active.i, active.b))
  if (wasClose) $('zoom').click()
}
if (states.length === 2) {
  $('onlyStanding').hidden = true
  $('poseSwitch').hidden = false
  $('standing').onclick = () => setPose(false)
  $('table').onclick = () => setPose(true)
}
// Recompute on pointer release as well as on draw. A tap can arrive after
// a turn, reset or resize but before the next animation frame.
function cameraFrame() {
  const w = gpu.clientWidth,
    h = gpu.clientHeight
  if (!w || !h) return
  const { yaw: y, pitch: p, center, radius } = view
  const u = [Math.cos(y), 0, Math.sin(y)]
  const v = [Math.sin(p) * Math.sin(y), Math.cos(p), -Math.sin(p) * Math.cos(y)]
  const d = [-Math.cos(p) * Math.sin(y), Math.sin(p), Math.cos(p) * Math.cos(y)]
  const k = view.close
    ? Math.min(w, h) / (2 * radius)
    : (Math.min(w / extents[0], h / extents[1]) * extents[1]) / (2 * radius)
  const span = view.close ? Math.max(140, 5.5 * radius) : 4800
  const project = (x) => {
    const rel = x.map((t, j) => t - center[j])
    return [w / 2 + dot(rel, u) * k, h / 2 - dot(rel, v) * k, dot(rel, d)]
  }
  return { project, u, v, d, w, h, center, span, k }
}
function redraw() {
  if (requested) return
  requested = true
  requestAnimationFrame(() => {
    requested = false
    if (!active || !renderer) return
    const frame = cameraFrame()
    if (!frame) return
    const { w, h, project, span } = frame
    renderer(frame)
    svgView.setAttribute('viewBox', '0 0 ' + w + ' ' + h)
    dots(
      svgView,
      (t) => {
        const [x, y, z] = project(t.xyz)
        return Math.abs(z) > span / 2 ? null : [x, y]
      },
      w < 340 ? 4.4 : 5.4,
    )
  })
}
function fromScreen(x, y) {
  const camera = cameraFrame()
  if (!camera) return null
  const { project, span } = camera
  const frame = new Float64Array(N * 6),
    depth = new Float64Array(3 * N)
  for (let k = 0; k < 3 * N; k++) {
    const [u, v, z] = project([shell[k * 3], shell[k * 3 + 1], shell[k * 3 + 2]])
    depth[k] = z
    frame[k * 2] = u
    frame[k * 2 + 1] = v
  }
  return pick(frame, [x, y], 0, depth, span)
}
function fallback() {
  renderer = null
  $('unavailable').hidden = false
  $('unavailable').textContent =
    '此浏览器未启用 WebGPU。可在纸样和平铺图上定位，三维坐标显示在下方。'
  svgView.hidden = true
  canvas.hidden = true
  for (const id of ['turn', 'zoom', 'reset']) $(id).disabled = true
}
async function startGPU() {
  const adapter = await navigator.gpu?.requestAdapter()
  if (!adapter) return fallback()
  const dev = await adapter.requestDevice()
  dev.lost.then(fallback)
  const ctx = canvas.getContext('webgpu'),
    format = navigator.gpu.getPreferredCanvasFormat()
  ctx.configure({ device: dev, format, alphaMode: 'premultiplied' })
  const buffer = (arr) => {
    const b = dev.createBuffer({
      size: arr.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    })
    dev.queue.writeBuffer(b, 0, arr)
    return b
  }
  const uniforms = new Float32Array(20 + 16 * 4)
  color.forEach((c, i) => {
    uniforms.set(
      [1, 3, 5].map((j) => parseInt(c.slice(j, j + 2), 16) / 255),
      20 + 4 * i,
    )
  })
  const ub = dev.createBuffer({
    size: uniforms.byteLength,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  })
  const module = dev.createShaderModule({ code: $('shader').textContent })
  const pipeline = await dev.createRenderPipelineAsync({
    layout: 'auto',
    vertex: { module, entryPoint: 'vs' },
    fragment: { module, entryPoint: 'fs', targets: [{ format }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    multisample: { count: 4 },
  })
  const binds = states.map((state) =>
    dev.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [ub, buffer(state.scene), buffer(state.colors)].map((buffer, binding) => ({
        binding,
        resource: { buffer },
      })),
    }),
  )
  let width = 0,
    height = 0,
    msaa,
    depth
  const texture = (format) =>
    dev.createTexture({
      size: [width, height],
      format,
      sampleCount: 4,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    })
  renderer = ({ u, v, d, w, h, center, span, k }) => {
    const dpi = Math.min(2.5, Math.max(1.4, window.devicePixelRatio))
    if (width !== Math.round(w * dpi) || height !== Math.round(h * dpi)) {
      canvas.width = width = Math.round(w * dpi)
      canvas.height = height = Math.round(h * dpi)
      msaa?.destroy()
      depth?.destroy()
      msaa = texture(format)
      depth = texture('depth24plus')
    }
    uniforms.set([
      ...u,
      (2 * k) / w,
      ...v,
      (2 * k) / h,
      ...d,
      span,
      ...center,
      1,
      dpi * (view.close ? 0.91 : 0.55),
      active.piece,
      needle ? needle.index + 1 : 0,
      0,
    ])
    dev.queue.writeBuffer(ub, 0, uniforms)
    const cmd = dev.createCommandEncoder()
    const pass = cmd.beginRenderPass({
      colorAttachments: [
        {
          view: msaa.createView(),
          resolveTarget: ctx.getCurrentTexture().createView(),
          loadOp: 'clear',
          storeOp: 'discard',
          clearValue: [0, 0, 0, 0],
        },
      ],
      depthStencilAttachment: {
        view: depth.createView(),
        depthClearValue: 1,
        depthLoadOp: 'clear',
        depthStoreOp: 'discard',
      },
    })
    pass.setPipeline(pipeline)
    pass.setBindGroup(0, binds[+tabletop])
    pass.draw((colors.length / 4) * 3)
    pass.end()
    dev.queue.submit([cmd.finish()])
  }
  $('unavailable').hidden = true
  new ResizeObserver(redraw).observe(gpu)
  canvas.onpointerdown = (e) => {
    if (drag || e.button !== 0) return
    canvas.setPointerCapture(e.pointerId)
    drag = {
      id: e.pointerId,
      x: e.clientX,
      y: e.clientY,
      yaw: view.yaw,
      pitch: view.pitch,
      moved: false,
    }
  }
  canvas.onpointermove = (e) => {
    if (e.pointerId !== drag?.id) return
    const dx = e.clientX - drag.x,
      dy = e.clientY - drag.y
    if (!drag.moved && Math.hypot(dx, dy) < 4) return
    drag.moved = true
    view.yaw = drag.yaw + dx * 0.012
    view.pitch = Math.min(1.55, Math.max(-1.55, drag.pitch + dy * 0.012))
    redraw()
  }
  canvas.onpointerup = (e) => {
    if (e.pointerId !== drag?.id) return
    if (!drag.moved) {
      const rect = canvas.getBoundingClientRect()
      select(
        fromScreen(
          ((e.clientX - rect.left) * gpu.clientWidth) / rect.width,
          ((e.clientY - rect.top) * gpu.clientHeight) / rect.height,
        ),
      )
    }
    drag = null
  }
  canvas.onlostpointercapture = canvas.onpointercancel = () => {
    drag = null
  }
  canvas.onkeydown = (e) => {
    if (!['ArrowLeft', 'ArrowRight', 'ArrowDown', 'ArrowUp'].includes(e.key)) return
    e.preventDefault()
    const value = ['ArrowLeft', 'ArrowUp'].includes(e.key) ? -0.13 : 0.13
    if (['ArrowLeft', 'ArrowRight'].includes(e.key)) view.yaw += value
    else view.pitch = Math.min(1.55, Math.max(-1.55, view.pitch + value))
    redraw()
  }
  canvas.addEventListener(
    'wheel',
    (e) => {
      if (!e.ctrlKey && !e.metaKey) return
      e.preventDefault()
      view.radius = Math.max(26, Math.min(1800, view.radius * Math.exp(e.deltaY * 0.006)))
      redraw()
    },
    { passive: false },
  )
  $('turn').onclick = () => {
    view.yaw += Math.PI
    view.pitch *= -1
    redraw()
  }
  $('reset').onclick = () => reset()
  $('zoom').onclick = () => {
    view.close = true
    view.center = active.xyz
    view.radius = ['M', 'A', 'E'].includes(data.labels[active.piece][0]) ? 150 : 91
    const face = tabletop ? active.i : parent[active.i]
    const ids = colors.subarray(4 * face, 4 * face + 3)
    const n = [0, 0, 0]
    for (const i of ids) for (let k = 0; k < 3; k++) n[k] += scene[i * 8 + k + 4]
    view.yaw = Math.atan2(-n[0], n[2])
    view.pitch = Math.atan2(n[1], Math.hypot(n[0], n[2]))
    redraw()
  }
  redraw()
}
sheetPaths()
flatPaths()
reset(false)
jump(0)
if (!active) select(address(0, [1 / 3, 1 / 3, 1 / 3]))
new ResizeObserver(() => draw()).observe(svgSheet.parentElement)
startGPU().catch((err) => {
  console.warn(err)
  fallback()
})
