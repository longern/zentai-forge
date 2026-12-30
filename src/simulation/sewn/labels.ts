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
export function seamName(key: string) {
  const [tag, side] = key.split('-')
  const digit = /^finger([0-7])$/.exec(tag)
  let name = segments[tag] ?? tag
  if (digit) {
    const i = Number(digit[1])
    name =
      ['小指', '无名指', '中指', '食指'][Math.floor(i / 2)] +
      ' · ' +
      (i % 2 ? '指尖回缝' : '至指尖')
  }
  return side ? (side === 'L' ? '图左' : '图右') + ' · ' + name : name
}
