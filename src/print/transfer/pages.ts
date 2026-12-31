import { deflateSync, inflateSync } from 'fflate'
import { bands } from '../source.ts'
import type { InkMesh } from '../plan.ts'
import { record } from './pigment.ts'

type Draw = { first: number; count: number; texture?: number }
type Batch = { draws: Draw[]; needs: Set<number> }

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
  if (n <= 1) throw Error('单个三角面覆盖的纹理超出了设备容量，无法按原分辨率转印。')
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
const side = 128
const pageSize = 4 * side * side
const capacity = 1024
type Page = Blob | Uint8Array<ArrayBuffer>

// The two nets have different scanline orders. Decode source images
// once into lossless pages. Keep at most 64 MiB of resident GPU texels.
// Never magnify a preview, ask Canvas to sample, or filter a UV seam.
export async function texturePages(device: GPUDevice, model: InkMesh, indices: Uint32Array) {
  const { parents, offsets, pigments, bitmaps } = model.transfer!
  const images = bitmaps.map((b) => [b.width, b.height, 0])
  let total = 3 * images.length
  for (const info of images) {
    info[2] = total
    total += Math.ceil(info[0] / side) * Math.ceil(info[1] / side)
  }
  const table = new Uint32Array(Math.max(1, total))
  table.set(images.flat())
  const pages: Page[] = []
  for (let k = 0; k < bitmaps.length; k++) {
    const source = bitmaps[k]
    const [width, , base] = images[k]
    const columns = Math.ceil(width / side)
    for await (const { pixels, y, height } of bands(source, side)) {
      for (let col = 0; col < columns; col++) {
        const p = new Uint8Array(pageSize)
        const start = col * side,
          n = Math.min(side, width - start)
        for (let j = 0; j < height; j++) {
          const a = 4 * (j * width + start)
          p.set(pixels.subarray(a, a + 4 * n), 4 * j * side)
        }
        const id = base + (y / side) * columns + col
        pages[id] =
          total <= capacity
            ? p
            : new Blob([deflateSync(p, { level: 1 }) as Uint8Array<ArrayBuffer>])
      }
    }
  }
  const slots = Math.min(
    capacity,
    total - images.length * 3,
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
  // Page residency is resolved from the UV hulls of this tile's actual
  // triangles. Page addresses never depend on the colour of a texel.
  function required(draws: Draw[]) {
    const need = new Set<number>()
    const v = model.vertices
    function add(i: number, index: number) {
      const [width, height, base] = images[index],
        columns = Math.ceil(width / side)
      const x0 = Math.max(0, Math.floor((width * Math.min(v[i], v[i + 6], v[i + 12]) - 1) / side))
      const y0 = Math.max(
        0,
        Math.floor((height * Math.min(v[i + 1], v[i + 7], v[i + 13]) - 1) / side),
      )
      const x1 = Math.min(
        columns - 1,
        Math.floor((width * Math.max(v[i], v[i + 6], v[i + 12]) + 1) / side),
      )
      const y1 = Math.min(
        Math.ceil(height / side) - 1,
        Math.floor((height * Math.max(v[i + 1], v[i + 7], v[i + 13]) + 1) / side),
      )
      for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) need.add(base + y * columns + x)
    }
    for (const { first, count } of draws)
      for (let j = first; j < first + count; j += 3) {
        const a = indices[j],
          parent = parents[a / 3]
        if (offsets.length === 1) add(6 * a + 4, 0)
        else
          for (let t = offsets[parent]; t < offsets[parent + 1]; t++) {
            const texture = pigments[record * t + 18]
            if (texture) add(6 * a + 4, texture - 1)
          }
      }
    return need
  }
  const batches = (draws: Draw[]) => partitionDraws(draws, slots, required)
  async function prepare(needs: Set<number>) {
    const pending: number[] = []
    for (const page of needs) {
      const slot = live.get(page)
      if (slot === undefined) pending.push(page)
      else {
        live.delete(page)
        live.set(page, slot)
      }
    }
    if (!pending.length) return
    for (let i = 0; i < pending.length; i += 32) {
      const batch = pending.slice(i, i + 32)
      const data = await Promise.all(
        batch.map(async (k) => {
          const page = pages[k]
          return page instanceof Blob ? inflateSync(new Uint8Array(await page.arrayBuffer())) : page
        }),
      )
      batch.forEach((k, j) => {
        let slot = live.size
        if (slot === slots) {
          const front = live.keys().next().value!
          slot = live.get(front)!
          live.delete(front)
          table[front] = 0
        }
        live.set(k, slot)
        table[k] = slot + 1
        const p = data[j]
        device.queue.writeBuffer(
          texture,
          slot * pageSize,
          p.buffer as ArrayBuffer,
          p.byteOffset,
          p.byteLength,
        )
      })
    }
    device.queue.writeBuffer(lookup, 0, table)
  }
  return { texture, lookup, prepare, batches }
}

export const transferShader =
  `
@group(0) @binding(1) var<storage,read> texels:array<u32>;
@group(0) @binding(3) var<storage,read> pages:array<u32>;
@group(0) @binding(4) var<storage,read> offsets:array<u32>;
@group(0) @binding(5) var<storage,read> pigment:array<f32>;
@group(0) @binding(6) var<storage,read_write> fault:atomic<u32>;
fn texel(k:u32,uv:vec2f)->vec4f{
  let info=3u*k;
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
fn pair(i:u32)->vec2f{return vec2f(pigment[i],pigment[i+1u]);}
fn rgba(i:u32)->vec4f{return vec4f(pair(i),pair(i+2u));}
fn mapped(attr:vec4f,parent:u32)->vec4f{
  if(arrayLength(&offsets)==1u){
    let t=texel(0u,attr.zw);
    return vec4f(t.rgb*t.a,t.a);
  }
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
  if(imageId>0u){t=texel(imageId-1u,attr.zw);}
  let a=tint.a*t.a;
  return vec4f(srgb(tint.rgb*linear(t.rgb))*a,a);
}
`
