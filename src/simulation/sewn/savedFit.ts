import type { Pattern } from '../pattern.ts'
import type { Fabric } from '../stitch.ts'
import type { Trial } from './trial.ts'
import { materialSupport, screens, bendingRigidityMicroNm } from './criteria.ts'
import { digest, trialKey } from './snapshot.ts'
import { loadBlock, type Block } from './template.ts'

export type Pair = { supported: Trial; contact: Trial }
type Stored = Omit<Trial, 'block'>
type Entry = { id: string; contact: Stored; supported: Stored; checksum: string }

const database = 'zentai-local-pattern'
const shelf = 'fit'
const last = 'last'
let generation = 0

// Persist only the last verified blank on this device. Files, colours and
// thumbnails never enter IndexedDB. A denied or full store is a cache miss.
async function store<T>(write: boolean, run: (data: IDBObjectStore) => IDBRequest<T>) {
  if (typeof indexedDB === 'undefined') return
  return new Promise<T | undefined>((resolve) => {
    const open = indexedDB.open(database, 1)
    const timer = setTimeout(() => finish(), 1800)
    let closed = false
    function finish(result?: T) {
      closed = true
      clearTimeout(timer)
      resolve(result)
    }
    open.onupgradeneeded = () => open.result.createObjectStore(shelf)
    open.onerror = open.onblocked = () => finish()
    open.onsuccess = () => {
      const db = open.result
      try {
        if (closed) return
        const tx = db.transaction(shelf, write ? 'readwrite' : 'readonly')
        const op = run(tx.objectStore(shelf))
        tx.oncomplete = () => finish(op.result)
        tx.onabort = tx.onerror = () => finish()
      } catch {
        finish()
      } finally {
        db.close()
      }
    }
  }).catch(() => undefined)
}

export function forgetFit() {
  ++generation
  return store(true, (data) => data.clear())
}

// Invalidate on any change to body, base body, measurements, rest mesh,
// material, solver tolerances or grading recipe. Never reuse a nearby size.
export async function fitId(p: Pattern, b: Block, fabric: Fabric) {
  const { mesh } = p
  const base = mesh.block ?? mesh
  const neutral = await digest(
    new Uint8Array(
      base.positions.buffer,
      base.positions.byteOffset,
      base.positions.byteLength,
    ).slice(),
  )
  const metadata = JSON.stringify([
    1,
    await trialKey(p, b),
    neutral,
    base.values,
    mesh.values,
    'balanced',
    fabric,
  ])
  return digest(new TextEncoder().encode(metadata))
}
export async function fitStorage(p: Pattern, fabric: Fabric, signal: AbortSignal) {
  if (!globalThis.crypto?.subtle || typeof indexedDB === 'undefined') return
  const epoch = generation
  const block = await loadBlock(signal)
  const id = await fitId(p, block, fabric)
  return { block, id, fabric, epoch }
}

function strip({ block, ...rest }: Trial): Stored {
  return rest
}
async function fingerprint(id: string, a: Stored, b: Stored) {
  const parts: Uint8Array[] = [new TextEncoder().encode(id)]
  for (const t of [a, b]) {
    const meta = JSON.stringify(t, (_k, v) => {
      if (!ArrayBuffer.isView(v)) return v
      parts.push(new Uint8Array(v.buffer, v.byteOffset, v.byteLength))
      return [v.constructor.name, v.byteLength]
    })
    parts.push(new TextEncoder().encode(meta))
  }
  const all = new Uint8Array(parts.reduce((n, p) => n + p.byteLength, 0))
  let i = 0
  for (const x of parts) {
    all.set(x, i)
    i += x.byteLength
  }
  return digest(all)
}

export async function packFit(id: string, pair: Pair): Promise<Entry> {
  const supported = strip(pair.supported),
    contact = strip(pair.contact)
  return { id, supported, contact, checksum: await fingerprint(id, supported, contact) }
}

type Storage = NonNullable<Awaited<ReturnType<typeof fitStorage>>>
export async function restoreFit(
  entry: Entry | undefined,
  { id, block, fabric }: Storage,
): Promise<Pair | undefined> {
  if (!entry || entry.id !== id) return
  const { supported, contact } = entry
  const valid = (t: Stored, backing: number) => {
    const r = t.report
    return (
      r.digitalPass &&
      r.routes?.passed &&
      r.mode === 'balanced' &&
      r.template === block.id &&
      r.fabric === fabric &&
      r.backingKPaPerMm === backing &&
      r.lineNPerMPerMm === materialSupport.line &&
      r.bendingRigidityMicroNm === bendingRigidityMicroNm &&
      r.iterations === 1024 &&
      r.productionReady === false &&
      JSON.stringify(r.thresholds) === JSON.stringify(screens) &&
      t.paper instanceof Float64Array &&
      t.paper.length === block.paperNodes * 2 &&
      t.paper.every(Number.isFinite) &&
      t.points instanceof Float32Array &&
      t.points.length === block.sewnNodes * 4 &&
      t.points.every(Number.isFinite) &&
      t.initial.length === block.paperNodes * 4 &&
      t.before.length === block.sewnNodes * 4
    )
  }
  if (
    !valid(supported, materialSupport.backing) ||
    !valid(contact, 0) ||
    !supported.paper.every((v, i) => v === contact.paper[i]) ||
    (await fingerprint(id, supported, contact)) !== entry.checksum
  )
    return
  return { supported: { ...supported, block }, contact: { ...contact, block } }
}

export async function readFit(slot: Storage) {
  const entry = await store<Entry>(false, (data) => data.get(last))
  if (slot.epoch !== generation) return
  return restoreFit(entry, slot)
}

export async function saveFit(slot: Storage, pair: Pair, signal: AbortSignal) {
  if (
    signal.aborted ||
    slot.epoch !== generation ||
    !pair.contact.report.digitalPass ||
    !pair.supported.report.digitalPass
  )
    return
  const entry = await packFit(slot.id, pair)
  if (signal.aborted || slot.epoch !== generation) return
  await store(true, (data) => {
    if (signal.aborted || slot.epoch !== generation) throw Error('已切换尺寸')
    return data.put(entry, last)
  })
}
