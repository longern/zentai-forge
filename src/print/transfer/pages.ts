import { buildPages, pageSize, pageReader, side } from './cache.ts'
import { wrap, repeat, mirror } from '../../engine/texture.ts'
import type { InkMesh } from '../plan.ts'
import { record } from './pigment.ts'

type Draw = { first: number; count: number; texture?: number }
type Batch = { draws: Draw[]; needs: Set<number>; span?: [number, number] }

// Split in painter order. A low resolution preview can span far more
// source pages than the full print does. Never rescale the input to fit.
export function partitionDraws(
  draws: Draw[],
  limit: number,
  required: (draws: Draw[]) => Set<number>,
): Batch[] {
  const needs = required(draws)
  if (needs.size <= limit) return [{ draws, needs }]
  const n = draws.reduce((count, d) => count + d.count, 0) / 3
  if (limit < 1) throw Error('设备无法载入贴图分块。')
  if (n <= 1) {
    // A single face may cover an entire 8K image. Visit consecutive page
    // ranges in separate passes, retaining depth and all four samples per quadrant.
    const ids = Array.from(needs).sort((a, b) => a - b),
      parts: Batch[] = []
    for (let i = 0; i < ids.length; i += limit)
      parts.push({
        draws,
        needs: new Set(ids.slice(i, i + limit)),
        span: [i ? ids[i] : 0, ids[i + limit] ?? 0xffffffff],
      })
    return parts
  }
  const left: Draw[] = [],
    right: Draw[] = []
  let split = Math.floor(n / 2) * 3
  for (const d of draws) {
    if (split === 0) right.push(d)
    else if (split >= d.count) {
      left.push(d)
      split -= d.count
    } else {
      left.push({ ...d, count: split })
      right.push({ ...d, first: d.first + split, count: d.count - split })
      split = 0
    }
  }
  return [...partitionDraws(left, limit, required), ...partitionDraws(right, limit, required)]
}

const capacity = 1024
// Range in source pages touched by a UV interval, including glTF's repeat
// at exactly 1. Include both sides of a wrap without loading the middle.
export function pageSpans(size: number, mode: number, lo: number, hi: number) {
  const margin = 1 / size + Math.max(Math.abs(lo), Math.abs(hi)) * 1e-6
  lo -= margin
  hi += margin
  const end = Math.ceil(size / side) - 1
  const at = (u: number) => Math.max(0, Math.min(end, Math.floor((u * size) / side)))
  const a = at(wrap(lo, mode)),
    b = at(wrap(hi, mode))
  if (mode === repeat) {
    if (hi - lo >= 1) return [0, end]
    if (Math.floor(lo) !== Math.floor(hi)) return [0, b, a, end]
  }
  if (mode === mirror) {
    if (Math.floor(hi) - Math.floor(lo) > 1) return [0, end]
    if (Math.floor(lo) !== Math.floor(hi))
      return Math.floor(hi) % 2 === 0 ? [0, Math.max(a, b)] : [Math.min(a, b), end]
  }
  return [Math.min(a, b), Math.max(a, b)]
}

export async function texturePages(device: GPUDevice, model: InkMesh, indices: Uint32Array) {
  const { parents, offsets, pigments, bitmaps } = model.transfer!
  const images = bitmaps.map((b) => [b.width, b.height, 0])
  const header = 2 + 3 * images.length
  let total = header
  for (const info of images) {
    info[2] = total
    total += Math.ceil(info[0] / side) * Math.ceil(info[1] / side)
  }
  const table = new Uint32Array(total)
  table.set(images.flat(), 2)
  const readers: ReturnType<typeof pageReader>[] = []
  let budget = 32 * 2 ** 20
  for (const source of bitmaps) {
    const store = await buildPages(source)
    const keep = store.file.size <= budget
    if (keep) budget -= store.file.size
    readers.push(pageReader(store, source.alpha === 'uv-coverage', keep))
  }
  const slots = Math.min(
    capacity,
    total - header,
    Math.floor(device.limits.maxStorageBufferBindingSize / pageSize),
  )
  const make = (size: number) =>
    device.createBuffer({
      size: Math.max(4, size),
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.STORAGE,
    })
  const texture = make(slots * pageSize),
    lookup = make(table.byteLength)
  const live = new Map<number, number>()

  function required(draws: Draw[]) {
    const need = new Set<number>()
    const single = draws.length === 1 && draws[0].count === 3
    function add(v: Float32Array, i: number, stride: number, index: number, wrap: number) {
      const [width, height, base] = images[index],
        columns = Math.ceil(width / side)
      const a = v[i],
        b = v[i + stride],
        c = v[i + stride * 2]
      const sx = pageSpans(width, wrap & 3, Math.min(a, b, c), Math.max(a, b, c))
      const d = v[i + 1],
        e = v[i + stride + 1],
        f = v[i + 2 * stride + 1]
      const sy = pageSpans(height, wrap >> 2, Math.min(d, e, f), Math.max(d, e, f))
      for (let k = 0; k < sy.length; k += 2)
        for (let y = sy[k]; y <= sy[k + 1]; y++) {
          const row = base + y * columns
          for (let l = 0; l < sx.length; l += 2)
            for (let x = sx[l]; x <= sx[l + 1]; x++) need.add(row + x)
          if (!single && need.size > slots) return
        }
    }
    for (const { first, count } of draws)
      for (let j = first; j < first + count; j += 3) {
        const a = indices[j],
          parent = parents[a / 3]
        if (offsets.length === 1) add(model.vertices, 6 * a + 4, 6, 0, 0)
        else {
          const from = offsets[parent],
            end = offsets[parent + 1]
          for (let t = from; t < end; t++) {
            const q = t * record,
              texture = pigments[q + 18],
              mode = pigments[q + 19]
            if (!texture) continue
            if (end === from + 1) add(model.vertices, 6 * a + 4, 6, texture - 1, mode)
            else add(pigments, q + 20, 2, texture - 1, mode)
            if (!single && need.size > slots) return need
          }
        }
        if (!single && need.size > slots) return need
      }
    return need
  }

  // Retain small atlases once, avoiding the same page walk per output tile.
  const all =
    total - header <= slots
      ? new Set(Array.from({ length: slots }, (_, i) => header + i))
      : undefined
  const batches = (draws: Draw[]) =>
    all ? [{ draws, needs: all } as Batch] : partitionDraws(draws, slots, required)
  function changes(needs: Set<number>, span?: [number, number]) {
    if (table[0] !== (span?.[0] ?? 0) || table[1] !== (span?.[1] ?? 0xffffffff)) return true
    if (!all) for (const k of needs) if (!live.has(k)) return true
    return false
  }
  async function prepare(needs: Set<number>, span?: [number, number]) {
    const pending: number[][] = []
    table[0] = span?.[0] ?? 0
    table[1] = span?.[1] ?? 0xffffffff
    for (const id of needs) {
      const slot = live.get(id)
      if (slot === undefined) {
        let image = images.length - 1
        while (images[image][2] > id) image--
        ;(pending[image] ??= []).push(id - images[image][2])
      } else {
        live.delete(id)
        live.set(id, slot)
      }
    }
    for (let i = 0; i < pending.length; i++) {
      if (!pending[i]) continue
      await readers[i](pending[i], (k, p) => {
        const id = k + images[i][2]
        let slot = live.size
        if (slot === slots) {
          const front = live.keys().next().value!
          slot = live.get(front)!
          live.delete(front)
          table[front] = 0
        }
        live.set(id, slot)
        table[id] = slot + 1
        device.queue.writeBuffer(texture, slot * pageSize, p.buffer, p.byteOffset, p.byteLength)
      })
    }
    device.queue.writeBuffer(lookup, 0, table)
  }
  return { texture, lookup, prepare, batches, changes }
}

// With one untinted image per face, carry the material index and wrap
// modes as a flat vertex attribute. These graphs need no per-fragment
// child lookup, colour transfer functions, or extra storage buffers.
export function packedMaterial(map: NonNullable<InkMesh['transfer']>, face: number) {
  if (map.offsets.length === 1) return 0
  const parent = map.parents[face]
  if (!map.plain) return parent
  const i = map.offsets[parent] * record
  return (map.pigments[i + 18] - 1) * 16 + map.pigments[i + 19]
}

const texelShader =
  `
@group(0) @binding(1) var<storage,read> texels:array<u32>;
@group(0) @binding(3) var<storage,read> pages:array<u32>;
@group(0) @binding(6) var<storage,read_write> fault:atomic<u32>;
fn address(u:f32,mode:u32)->f32{
  if(mode==1u){return fract(u);}
  if(mode==2u){return 1.-abs(1.-2.*fract(u*.5));}
  return clamp(u,0.,1.);
}
fn texel(k:u32,p:vec2f,mode:u32)->vec4f{
  let uv=vec2f(address(p.x,mode&3u),address(p.y,mode>>2u));
  let info=2u+3u*k;
  let size=vec2u(pages[info],pages[info+1u]);
  let xy=min(vec2u(uv*vec2f(size)),size-vec2u(1));
  let at=pages[info+2u]+(xy.y/` +
  side +
  `u)*((size.x+` +
  (side - 1) +
  `u)/` +
  side +
  `u)+xy.x/` +
  side +
  `u;
  if(at<pages[0]||at>=pages[1]){discard;}
  let page=pages[at];
  if(page==0u){atomicStore(&fault,1u);return vec4f(0.);}
  return unpack4x8unorm(texels[(page-1u)*` +
  side * side +
  `u+(xy.y%` +
  side +
  `u)*` +
  side +
  `u+xy.x%` +
  side +
  `u]);
}
fn determinant2(p:vec2f,q:vec2f)->f32{return p.x*q.y-p.y*q.x;}
`
const unlit = `
fn mapped(attr:vec4f,id:u32)->vec4f{
  let t=texel(id>>4u,attr.zw,id&15u);
  return vec4f(t.rgb*t.a,t.a);
}
`
const tinted =
  `
@group(0) @binding(4) var<storage,read> offsets:array<u32>;
@group(0) @binding(5) var<storage,read> pigment:array<f32>;
fn pair(i:u32)->vec2f{return vec2f(pigment[i],pigment[i+1u]);}
fn rgba(i:u32)->vec4f{return vec4f(pair(i),pair(i+2u));}
fn mapped(attr:vec4f,parent:u32)->vec4f{
  var best=-1e20;
  var weights=vec3f(0.);
  var hit=0u;
  for(var i=offsets[parent];i<offsets[parent+1u];i++){
    let base=i*` +
  record +
  `u;
    let x=pair(base);let dx=pair(base+2u)-x;let dy=pair(base+4u)-x;
    let p=attr.xy-x;
    let d=determinant2(dx,dy);
    let u=determinant2(p,dy)/d;let v=determinant2(dx,p)/d;
    let w=vec3f(1.-u-v,u,v);
    let m=min(w.x,min(w.y,w.z));
    if(m>best){weights=w;best=m;hit=base;}
    if(m>=0.){break;}
  }
  // Tiny raster roundoff at a shared edge must stay in its own parent.
  let positive=max(weights,vec3f(0.));
  let w=positive/(positive.x+positive.y+positive.z);
  let tint=w.x*rgba(hit+6u)+w.y*rgba(hit+10u)+w.z*rgba(hit+14u);
  let imageId=u32(pigment[hit+18u]);
  var t=vec4f(1.);
  if(imageId>0u){
    var uv=attr.zw;
    if(offsets[parent+1u]-offsets[parent]>1u){
      uv=w.x*pair(hit+20u)+w.y*pair(hit+22u)+w.z*pair(hit+24u);
    }
    t=texel(imageId-1u,uv,u32(pigment[hit+19u]));
  }
  let a=tint.a*t.a;
  return vec4f(srgb(tint.rgb*linear(t.rgb))*a,a);
}
`

export function transferShader(simple: boolean) {
  return texelShader + (simple ? unlit : tinted)
}
