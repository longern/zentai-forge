import type { inspectRoutes } from './routes.ts'

export const panelNames: Record<string, string> = {
  A: '袖片与手背',
  B: '足底',
  C: '掌心',
  D: '拇指',
  E: '后头与后背',
  M: '前头、躯干与双腿',
}
export const pieceColor: Record<string, string> = {
  A: '#4895ca',
  B: '#f0a345',
  C: '#11b699',
  D: '#db729a',
  E: '#8b76d6',
  M: '#425778',
}
const segments: Record<string, string> = {
  hoodDart: '头侧省道',
  crown: '头顶',
  neck: '颈肩',
  frontArm: '前袖窿',
  backArm: '后袖窿',
  side: '腋下至腰侧',
  waistDart: '腰侧省道',
  yoke: '后腰横缝',
  seat: '后裆',
  spine: '背中',
  sleeve: '袖底',
  cuff: '掌根',
  thumbDorsal: '虎口 · 手背',
  thumbVolar: '虎口 · 掌心',
  thumb: '拇指侧缘',
  inseam: '腿内缝',
  heel: '后跟折返',
  footOuter: '足底外缘',
  footInner: '足底内缘',
}
// The pattern is seen from the front. In a rotating try-on the wearer’s
// anatomical side remains constant even when looking from the back.
const bodyNames: Record<string, string> = {
  frontArm: '肩膀前侧',
  backArm: '肩膀后侧',
  hoodDart: '头套侧面',
  sleeve: '手臂内侧',
  waistDart: '腰侧收紧处',
  neck: '肩颈连接处',
  spine: '后背中线',
  inseam: '腿内侧',
  heel: '脚后跟',
  footOuter: '脚掌外侧',
  footInner: '脚掌内侧',
  cuff: '手掌根部',
}
export function wornSeam(key: string) {
  return seamName(key, true)
}
export function seamName(key: string, worn = false) {
  const [tag, side] = key.split('-')
  const digit = /^finger([0-7])$/.exec(tag)
  let name = (worn ? bodyNames[tag] : undefined) ?? segments[tag] ?? tag
  if (digit) {
    const i = Number(digit[1])
    name =
      ['小指', '无名指', '中指', '食指'][Math.floor(i / 2)] +
      ' · ' +
      (i % 2 ? '指尖回缝' : '至指尖')
  }
  if (!side) return name
  const label = worn ? (side === 'L' ? '右侧' : '左侧') : side === 'L' ? '图左' : '图右'
  return label + ' · ' + name
}

type Placement = ReturnType<typeof inspectRoutes>

const placements: Record<string, string> = {
  headSide: '缝线沿头套同侧走向头顶或脸侧。',
  neckSide: '缝线从头套侧面接到肩头。',
  armhole: '两条袖缝分别经过肩膀前侧和后侧。',
  torsoSide: '缝线沿身体侧面向下延伸。',
  backCentre: '缝线沿后背中线延伸。',
  seatCentre: '缝线从后腰中间延伸至裆部。',
  backWaist: '缝线从腰侧连到后背中间。',
  palmBase: '缝线留在掌根，避开掌心。',
  thumbWeb: '缝线在拇指一侧，避开掌心。',
  thumbTip: '拇指侧缝延伸到指尖附近。',
  fingerSide: '两条指缝分列两侧，在同一指尖汇合。',
  heelBack: '折返缝留在后跟上方。',
}

export function seamPlacement(routes: Placement, index: number) {
  const run = routes.runs[index]
  if (!run) {
    const failed = routes.runs.filter((r) => !r.passed).length
    return failed
      ? failed + ' 条缝线的位置需要复查。'
      : '已核对全部 ' + routes.runs.length + ' 条缝线的位置。'
  }
  if (run.rule === 'junction') return '这条缝线的起点或终点与相邻缝线没有正确连接。'
  if (!run.passed) return '这条缝线的位置需要复查。'
  if (run.rule === 'footSide') {
    const profile = routes.profiles.find((p) => p.key === run.key)!
    const height = Math.min(...profile.sections.map((s) => s.riseMm))
    return `沿脚掌侧面量了 ${profile.sections.length} 处，缝线离脚底最近约 ${height.toFixed(1)} mm。`
  }
  if (run.rule === 'limbInside')
    return run.key.startsWith('sleeve')
      ? '袖缝沿手臂内侧延伸到手腕。'
      : '缝线沿大腿内侧经过膝盖和小腿。'
  return placements[run.rule]
}
