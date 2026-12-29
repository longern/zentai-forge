import type { Job, Rect } from './plan.ts'
import type { Bytes } from './png.ts'

// Sampling always uses full-atlas coordinates. Never restart a filter at a
// crop edge. Minification integrates source pixel areas; magnification uses
// bilinear interpolation. Interpolate premultiplied colours to avoid halos.
export const blockRows = 128
export const inputRows = 192
type Window = { pixels: Bytes; first: number; rect: Rect; mask: Bytes }
type Sampler = { run: (w: Window) => Promise<Bytes>; close: () => void; backend: string }
const shader = `
struct Config { width:u32, height:u32, sourceWidth:u32, sourceHeight:u32, x:u32, y:u32, w:u32, h:u32, first:u32 }
@group(0) @binding(0) var<storage,read> pixels:array<u32>;
@group(0) @binding(1) var<storage,read> mask:array<u32>;
@group(0) @binding(2) var<storage,read_write> outputPixels:array<u32>;
@group(0) @binding(3) var<uniform> c:Config;
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3u){
 if(id.x>=c.w||id.y>=c.h){return;}
 let index=id.y*c.w+id.x;
 let coverage=(mask[index/4u]>>((index%4u)*8u))&255u;
 if(coverage==0u){outputPixels[index]=0u;return;}
 let size=vec2f(f32(c.sourceWidth),f32(c.sourceHeight));
 let ratio=size/vec2f(f32(c.width),f32(c.height));
 let p=vec2f(f32(id.x+c.x),f32(id.y+c.y));
 let halfSpan=max(vec2f(.5),ratio*.5);
 let mid=(p+.5)*ratio;
 let lo=max(vec2f(0.),mid-halfSpan);
 let hi=min(size,mid+halfSpan);
 var sum=vec4f(0.);
 var weight=0.;
 for(var y=u32(lo.y);y<u32(ceil(hi.y));y++){
  let dy=min(hi.y,f32(y+1u))-max(lo.y,f32(y));
  for(var x=u32(lo.x);x<u32(ceil(hi.x));x++){
   let w=dy*(min(hi.x,f32(x+1u))-max(lo.x,f32(x)));
   let v=unpack4x8unorm(pixels[(y-c.first)*c.sourceWidth+x]);
   sum+=vec4f(v.rgb*v.a,v.a)*w;
   weight+=w;
  }
 }
 let alpha=min(f32(coverage)/255.,sum.a/max(weight,.000001));
 outputPixels[index]=pack4x8unorm(vec4f(sum.rgb/max(sum.a,.000001),alpha));
}`

async function webgpu(job: Job): Promise<Sampler | undefined> {
  const adapter = await globalThis.navigator?.gpu?.requestAdapter()
  if (!adapter) return
  const d = await adapter.requestDevice()
  const bytes = job.size.width * blockRows * 4
  const buffer = (size: number, usage: number) => d.createBuffer({ size, usage })
  const inputUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
  const src = buffer(job.source.width * inputRows * 4, inputUsage)
  const clip = buffer(bytes / 4, inputUsage)
  const dst = buffer(bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC)
  const config = buffer(48, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST)
  const stage = buffer(bytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST)
  const pipe = await d.createComputePipelineAsync({
    layout: 'auto',
    compute: { module: d.createShaderModule({ code: shader }), entryPoint: 'main' },
  })
  const group = d.createBindGroup({
    layout: pipe.getBindGroupLayout(0),
    entries: [src, clip, dst, config].map((buffer, binding) => ({ binding, resource: { buffer } })),
  })
  return {
    backend: 'WebGPU',
    close: () => d.destroy(),
    async run({ pixels, first, mask, rect: r }) {
      const bytes = r.width * r.height * 4
      d.queue.writeBuffer(src, 0, pixels)
      d.queue.writeBuffer(clip, 0, mask)
      d.queue.writeBuffer(
        config,
        0,
        new Uint32Array([
          job.size.width,
          job.size.height,
          job.source.width,
          job.source.height,
          r.x,
          r.y,
          r.width,
          r.height,
          first,
        ]),
      )
      const cmd = d.createCommandEncoder(),
        pass = cmd.beginComputePass()
      pass.setPipeline(pipe)
      pass.setBindGroup(0, group)
      pass.dispatchWorkgroups(Math.ceil(r.width / 8), Math.ceil(r.height / 8))
      pass.end()
      cmd.copyBufferToBuffer(dst, 0, stage, 0, bytes)
      d.queue.submit([cmd.finish()])
      await stage.mapAsync(GPUMapMode.READ, 0, bytes)
      const result = new Uint8Array(stage.getMappedRange(0, bytes).slice(0))
      stage.unmap()
      return result
    },
  }
}

export function cpu(job: Job, { pixels, first, rect: r, mask }: Window): Bytes {
  const out = new Uint8Array(r.width * r.height * 4)
  const { width, height } = job.source,
    rx = width / job.size.width,
    ry = height / job.size.height
  const dx = Math.max(0.5, rx / 2),
    dy = Math.max(0.5, ry / 2)
  for (let j = 0, t = 0; j < r.height; j++) {
    const cy = (j + r.y + 0.5) * ry,
      y0 = Math.max(0, cy - dy),
      y1 = Math.min(height, cy + dy)
    for (let i = 0; i < r.width; i++, t++) {
      if (!mask[t]) continue
      const cx = (i + r.x + 0.5) * rx,
        x0 = Math.max(0, cx - dx),
        x1 = Math.min(width, cx + dx)
      let a = 0,
        red = 0,
        green = 0,
        blue = 0
      for (let y = Math.floor(y0); y < y1; y++)
        for (let x = Math.floor(x0); x < x1; x++) {
          const p = ((y - first) * width + x) * 4
          const w =
            (Math.min(x1, x + 1) - Math.max(x0, x)) *
            (Math.min(y1, y + 1) - Math.max(y0, y)) *
            pixels[p + 3]
          a += w
          red += w * pixels[p]
          green += w * pixels[p + 1]
          blue += w * pixels[p + 2]
        }
      if (a) {
        out[4 * t] = Math.round(red / a)
        out[4 * t + 1] = Math.round(green / a)
        out[4 * t + 2] = Math.round(blue / a)
        out[4 * t + 3] = Math.min(mask[t], Math.round(a / ((x1 - x0) * (y1 - y0))))
      }
    }
  }
  return out
}
export async function sampler(job: Job): Promise<Sampler> {
  return (
    (await webgpu(job).catch(() => undefined)) ?? {
      backend: 'CPU',
      close() {},
      run: async (w) => cpu(job, w),
    }
  )
}
