import type { Block } from './template.ts'

// Names describe the construction, independently of node numbering, sizes,
// triangle density, and which hand is on the left of the sheet.
export function junctions(withHeelDart: boolean) {
  const ends: Record<string, [string, string]> = {
    spine: ['backWaist', 'top'],
    seat: ['backWaist', 'crotch'],
  }
  for (const s of ['-L', '-R']) {
    const cheek = 'cheek' + s,
      shoulder = 'shoulder' + s,
      underarm = 'underarm' + s,
      waist = 'waist' + s,
      wrist = 'wrist' + s,
      thumbBase = 'thumbBase' + s,
      web = 'web' + s,
      ankle = 'ankle' + s,
      toe = 'toe' + s
    ends['crown' + s] = ['top', cheek]
    ends['hoodDart' + s] = [cheek, 'dartTip' + s]
    ends['neck' + s] = [cheek, shoulder]
    ends['frontArm' + s] = [shoulder, underarm]
    ends['backArm' + s] = [shoulder, underarm]
    ends['side' + s] = [underarm, waist]
    ends['waistDart' + s] = [waist, 'hipDartTip' + s]
    ends['yoke' + s] = [waist, 'backWaist']
    ends['sleeve' + s] = [underarm, wrist]
    ends['cuff' + s] = [wrist, thumbBase]
    ends['thumbDorsal' + s] = [thumbBase, web]
    ends['thumbVolar' + s] = [web, thumbBase]
    ends['thumb' + s] = [web, 'thumbTip' + s]
    // Eight arcs trace four fingers in order from the little finger to the thumb web.
    let previous = wrist
    for (let i = 0; i < 8; i++) {
      const next = i === 7 ? web : 'fingerJoint' + i + s
      ends['finger' + i + s] = [previous, next]
      previous = next
    }
    ends['inseam' + s] = ['crotch', ankle]
    if (withHeelDart) ends['heel' + s] = [ankle, 'heelDartTip' + s]
    ends['footOuter' + s] = [ankle, toe]
    ends['footInner' + s] = [toe, ankle]
  }
  return ends
}

// A coincident point in space is insufficient. Each meeting point must be
// the same welded vertex and each distinct junction must remain separate.
export function misplacedEnds({ seams, weld }: Pick<Block, 'seams' | 'weld'>) {
  const records = new Map(seams.map(({ key, points }) => [key, points]))
  const ends = junctions(records.has('heel-L') || records.has('heel-R'))
  if (
    records.size !== seams.length ||
    records.size !== Object.keys(ends).length ||
    Object.keys(ends).some((key) => !records.has(key))
  )
    throw Error('缺少对应的缝线，无法检查合缝位置')

  const byName = new Map<string, Set<number>>()
  const byId = new Map<number, Set<string>>()
  const entries: { key: string; name: string; id: number }[] = []
  for (const [key, [a, b]] of Object.entries(ends)) {
    const path = records.get(key)!
    for (const [name, offset] of [
      [a, 0],
      [b, path.length - 2],
    ] as const) {
      const id = weld[path[offset]]
      if (!byName.has(name)) byName.set(name, new Set())
      if (!byId.has(id)) byId.set(id, new Set())
      byName.get(name)!.add(id)
      byId.get(id)!.add(name)
      entries.push({ key, name, id })
    }
  }
  return new Set(
    entries
      .filter(({ name, id }) => byName.get(name)!.size !== 1 || byId.get(id)!.size !== 1)
      .map(({ key }) => key),
  )
}
