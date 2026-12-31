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
