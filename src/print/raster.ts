import type { InkMesh, Size, Rect } from './plan.ts'
import { texturePages, transferShader, packedMaterial } from './transfer/pages.ts'
import type { Bytes } from './png.ts'

// Resolve every tile on the same absolute pixel grid, including ZIP crops.
const W = 2048,
  H = 128
const colors = `
fn linear(c:vec3f)->vec3f {
  return select(pow((c+.055)/1.055,vec3f(2.4)),c/12.92,c<=vec3f(.04045));
}
fn srgb(c:vec3f)->vec3f {
  return select(1.055*pow(max(c,vec3f(0.)),vec3f(1./2.4))-.055,c*12.92,c<=vec3f(.0031308));
}
`
const materialShader = `
fn shade(attr:vec4f)->vec4f{
 return vec4f(srgb(attr.rgb)*attr.a,attr.a);
}`
// Conservative candidate rasterization. Hardware may round an edge by
// a fraction of a pixel and change the owning piece of a thin triangle.
// A centroid dilation moves every edge out by at least eps. Very flat
// primitives use the triangle enclosing the bounding box instead.
// Only the analytical test on the original edges can write a sample.
// Always evaluate a shared edge in the same order on both faces.
const coordinates = `
@group(0) @binding(7) var<storage,read> verts:array<f32>;
@group(0) @binding(8) var<storage,read> borders:array<vec4f>;
struct PrintSample {
  @location(0) color:vec4f,
  @builtin(frag_depth) depth:f32,
}
fn corner(i:u32)->vec2f{return vec2f(verts[i],verts[i+1u]);}
fn attributes(i:u32)->vec4f{return vec4f(corner(i+2u),corner(i+4u));}
fn guardVertex(vid:u32,uv:vec2f)->vec2f {
  let i=vid/3u*18u;
  let a=corner(i)*cfg.size;
  let b=corner(i+6u)*cfg.size;
  let c=corner(i+12u)*cfg.size;
  let u=b-a;let v=c-a;
  let height=abs(determinant2(u,v))/max(1e-9,max(length(u),max(length(v),length(v-u))));
  let eps=.0625;
  if(height<=eps) {
    let lo=min(a,min(b,c))-vec2f(eps);
    let hi=max(a,max(b,c))+vec2f(eps);
    let vertex=vid%3u;
    return lo+vec2f(select(0.,2.,vertex==1u),select(0.,2.,vertex==2u))*(hi-lo);
  }
  let p=uv*cfg.size;
  return p+(p-(a+b+c)/3.)*(3.*eps/height);
}
fn edge(a:vec2f,b:vec2f,x:vec2f)->f32 {
  if(b.x<a.x || (a.x==b.x && b.y<a.y)){return -determinant2(a-b,x-b);}
  return determinant2(b-a,x-a);
}
fn samplePoint(t:u32,xy:vec2f,s:u32,source:u32)->PrintSample{
  let pattern=array<vec2f,4>(vec2f(3,1),vec2f(7,3),vec2f(1,5),vec2f(5,7));
  let base=t*18u;
  let q=corner(base);
  let r=corner(base+6u);
  let p=corner(base+12u);
  let pt=(floor(xy*2.)+pattern[s]*.125)*.5/cfg.size;
  let dir=sign(determinant2(r-q,p-q));
  let b=vec3f(edge(r,p,pt),edge(p,q,pt),edge(q,r,pt))*dir;
  if(min(min(b.x,b.y),b.z)<0. || dir==0. || b.x+b.y+b.z==0.) {discard;}
  let c=b/(b.x+b.y+b.z);
  let attr=attributes(base)*c.x+attributes(base+6u)*c.y+attributes(base+12u)*c.z;
  // The net owns its material. Outside it, two opposing allowances may
  // occupy the same part of a slit. Minimise distance to the generating
  // segment at each subpixel instead of allowing a later draw to win.
  var depth=0.;
  let first=cfg.firstBorder;
  if(t>=first) {
    let ends=borders[t-first];
    let v=(ends.zw-ends.xy)*cfg.size;
    let u=(pt-ends.xy)*cfg.size;
    let k=clamp(dot(u,v)/max(dot(v,v),1e-20),0.,1.);
    let d=length(u-k*v);
    depth=(1.+d)/(65.+d);
  }
  return PrintSample(mapped(attr,source),depth);
}`
const program = (mapped: boolean) => `
struct Config { size:vec2f, origin:vec2u, stride:u32, columns:u32, firstBorder:u32 }
@group(0) @binding(0) var<uniform> cfg:Config;
@group(0) @binding(2) var<storage,read> owners:array<u32>;
struct Output {
 @builtin(position) pos:vec4f,
 @location(0) @interpolate(${mapped ? 'linear,sample' : 'perspective,centroid'}) ink:vec4f,
 @location(1) @interpolate(flat) tile:vec2f,
 @location(2) @interpolate(flat) panel:u32,
 @location(3) @interpolate(flat) triangle:u32,
}
@vertex fn vs(@location(0) uv:vec2f, @location(1) paint:vec4f, @location(2) panel:u32,@builtin(instance_index) id:u32,@builtin(vertex_index) vid:u32)->Output {
 let extent=vec2f(${W}.,${H}.);
 let tile=vec2f(f32(id%cfg.columns),f32(id/cfg.columns))*extent;
 let p=(${mapped ? 'guardVertex(vid,uv)' : 'uv*cfg.size'}-tile)/extent;
 return Output(vec4f(p*vec2f(2.,-2.)+vec2f(-1.,1.),.5,1.),paint,tile,panel,vid/3u);
}
@fragment fn fs(o:Output${mapped ? ',@builtin(sample_index) si:u32' : ''})->${mapped ? 'PrintSample' : '@location(0) vec4f'}{
 let xy=o.pos.xy${mapped ? '*.5' : ''}+o.tile;
 let p=vec2u(xy)-cfg.origin;
 let i=p.y*cfg.stride+p.x;
 let owner=(owners[i/4u]>>((i%4u)*8u))&255u;
 if(owner!=255u && owner!=(o.panel&255u)){discard;}
 return ${mapped ? 'samplePoint(o.triangle,xy,si,o.panel>>8u)' : 'shade(o.ink)'};}
`

// Four rotated samples in each of four quadrants. Keep depth and
// premultiplied ink for the entire tile until all materials have drawn.
// The 16 samples can belong to different triangles, UVs and textures.
// Read individual samples so partial coverage is rounded only once.
async function coveragePass(device: GPUDevice, ink: GPUTexture, format: GPUTextureFormat) {
  const module = device.createShaderModule({
    code: `
@group(0) @binding(0) var ink:texture_multisampled_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i:u32)->@builtin(position) vec4f{
  let p=array<vec2f,3>(vec2f(-1.,-1.),vec2f(3.,-1.),vec2f(-1.,3.));
  return vec4f(p[i],0.,1.);
}
@fragment fn fs(@builtin(position) pos:vec4f)->@location(0) vec4f{
  let p=vec2i(pos.xy)*2;
  var sum=vec4f(0.);
  for(var i=0;i<4;i++){
    sum+=textureLoad(ink,p,i)+textureLoad(ink,p+vec2i(1,0),i)
        +textureLoad(ink,p+vec2i(0,1),i)+textureLoad(ink,p+vec2i(1,1),i);
  }
  return vec4f(sum.rgb/max(sum.a,1e-8),sum.a*(1./16.));
}`,
  })
  const pipe = await device.createRenderPipelineAsync({
    layout: 'auto',
    vertex: { module, entryPoint: 'vs' },
    fragment: { module, entryPoint: 'fs', targets: [{ format }] },
  })
  const group = device.createBindGroup({
    layout: pipe.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: ink.createView() }],
  })
  return (
    cmd: GPUCommandEncoder,
    out: GPUTexture,
    left: number,
    top: number,
    width: number,
    height: number,
  ) => {
    const pass = cmd.beginRenderPass({
      colorAttachments: [
        { view: out.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] },
      ],
    })
    pass.setScissorRect(left, top, width, height)
    pass.setPipeline(pipe)
    pass.setBindGroup(0, group)
    pass.draw(3)
    pass.end()
  }
}

type Draw = { first: number; count: number; texture?: number }
function bins(model: InkMesh, size: Size) {
  const columns = Math.ceil(size.width / W),
    rows = Math.ceil(size.height / H)
  const groups: Draw[][] = Array.from({ length: rows * columns }, () => [])
  const v = model.vertices
  const at = (i: number, k: number) => v[i * 6 + k]
  const indices: number[] = []
  for (const group of model.groups) {
    const tiles = new Map<number, number[]>()
    for (let i = group.start; i < group.start + group.count; i += 3) {
      const x0 = Math.max(
        0,
        Math.floor((Math.min(at(i, 0), at(i + 1, 0), at(i + 2, 0)) * size.width) / W),
      )
      const x1 = Math.min(
        columns - 1,
        Math.floor((Math.max(at(i, 0), at(i + 1, 0), at(i + 2, 0)) * size.width) / W),
      )
      const y0 = Math.max(
        0,
        Math.floor((Math.min(at(i, 1), at(i + 1, 1), at(i + 2, 1)) * size.height) / H),
      )
      const y1 = Math.min(
        rows - 1,
        Math.floor((Math.max(at(i, 1), at(i + 1, 1), at(i + 2, 1)) * size.height) / H),
      )
      for (let y = y0; y <= y1; y++)
        for (let x = x0; x <= x1; x++) {
          const id = y * columns + x
          if (!tiles.has(id)) tiles.set(id, [])
          tiles.get(id)!.push(i, i + 1, i + 2)
        }
    }
    for (const [tile, ids] of tiles) {
      groups[tile].push({ first: indices.length, count: ids.length, texture: group.texture })
      for (const i of ids) indices.push(i)
    }
  }
  return { columns, groups, indices: Uint32Array.from(indices) }
}

export async function rasterize(model: InkMesh, size: Size) {
  const adapter = await globalThis.navigator?.gpu?.requestAdapter()
  if (!adapter) throw Error('模型印花需要 WebGPU。请使用支持 WebGPU 的浏览器。')
  const device = await adapter.requestDevice()
  try {
    const { columns, groups, indices } = bins(model, size)

    const map = model.transfer
    const simple = !!map && (!!map.plain || map.offsets.length === 1)
    const module = device.createShaderModule({
      code: program(!!map) + colors + (map ? coordinates + transferShader(simple) : materialShader),
    })
    const format = 'rgba8unorm'
    const pipe = await device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: {
        module,
        entryPoint: 'vs',
        buffers: [
          {
            arrayStride: 24,
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x2' },
              { shaderLocation: 1, offset: 8, format: 'float32x4' },
            ],
          },
          { arrayStride: 4, attributes: [{ shaderLocation: 2, offset: 0, format: 'uint32' }] },
        ],
      },
      fragment: { module, entryPoint: 'fs', targets: [{ format }] },
      multisample: { count: 4 },
      depthStencil: map
        ? {
            format: 'depth24plus',
            depthWriteEnabled: true,
            depthCompare: 'less-equal',
          }
        : undefined,
    })
    const buffer = (length: number, usage: number) => device.createBuffer({ size: length, usage })
    const upload = (a: Float32Array | Uint32Array, usage: number) => {
      if (
        a.byteLength > device.limits.maxBufferSize ||
        (usage & GPUBufferUsage.STORAGE && a.byteLength > device.limits.maxStorageBufferBindingSize)
      )
        throw Error('模型超出当前设备的显存限制。')
      const b = buffer(a.byteLength, usage | GPUBufferUsage.COPY_DST)
      device.queue.writeBuffer(b, 0, a.buffer as ArrayBuffer, a.byteOffset, a.byteLength)
      return b
    }
    const vertex = upload(
      model.vertices,
      GPUBufferUsage.VERTEX | (map ? GPUBufferUsage.STORAGE : 0),
    )
    const panel = upload(
      Uint32Array.from({ length: model.panels.length * 3 }, (_, i) => {
        const face = Math.floor(i / 3)
        return model.panels[face] + (map ? packedMaterial(map, face) * 256 : 0)
      }),
      GPUBufferUsage.VERTEX,
    )
    const owners = buffer(size.width * H, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST)
    const index = upload(indices, GPUBufferUsage.INDEX)
    const uniform = buffer(32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST)
    const pages = map ? await texturePages(device, model, indices) : undefined
    const faultFlag = buffer(4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC)
    const extra =
      map && pages
        ? [
            pages.lookup,
            simple ? undefined : upload(map.offsets, GPUBufferUsage.STORAGE),
            simple ? undefined : upload(map.pigments, GPUBufferUsage.STORAGE),
            faultFlag,
            vertex,
            upload(map.borders.length ? map.borders : new Float32Array(4), GPUBufferUsage.STORAGE),
          ]
        : []
    const resources = [uniform, pages?.texture, owners, ...extra]
    const bindings = device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: resources.flatMap((b, binding) => (b ? [{ binding, resource: { buffer: b } }] : [])),
    })
    const scale = map ? 2 : 1
    const ms = device.createTexture({
      size: [W * scale, H * scale],
      format,
      sampleCount: 4,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | (map ? GPUTextureUsage.TEXTURE_BINDING : 0),
    })
    const resolve = map && (await coveragePass(device, ms, format))
    const depth =
      map &&
      device
        .createTexture({
          size: [W * scale, H * scale],
          format: 'depth24plus',
          sampleCount: 4,
          usage: GPUTextureUsage.RENDER_ATTACHMENT,
        })
        .createView()
    const out = device.createTexture({
      size: [W, H],
      format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    })
    const stage = buffer(columns * W * H * 4 + 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST)
    const config = new Uint32Array(8)
    new Float32Array(config.buffer).set([size.width, size.height])
    if (map) config[6] = map.parents.length - map.borders.length / 4
    let fault = false
    device.addEventListener('uncapturederror', () => {
      fault = true
    })
    return {
      backend: 'WebGPU UV',
      close: () => device.destroy(),
      async run(rect: Rect, mask: Bytes, owner: Bytes) {
        const { x, y, width, height } = rect
        if (height > H || Math.floor(y / H) !== Math.floor((y + height - 1) / H))
          throw Error('印花分块坐标无效。')
        config.set([x, y, width, columns], 2)
        device.queue.writeBuffer(uniform, 0, config)
        device.queue.writeBuffer(owners, 0, owner)
        let cmd = device.createCommandEncoder()
        const first = Math.floor(x / W),
          end = Math.ceil((x + width) / W)
        for (let col = first; col < end; col++) {
          const tile = Math.floor(y / H) * columns + col
          const left = Math.max(0, x - col * W),
            right = Math.min(W, x + width - col * W)
          const batches =
            pages && map?.bitmaps.length
              ? pages.batches(groups[tile])
              : [{ draws: groups[tile], needs: undefined, span: undefined }]
          for (let bi = 0; bi < batches.length; bi++) {
            const { draws, needs, span } = batches[bi]
            const last = bi === batches.length - 1
            if (needs && pages && pages.changes(needs, span)) {
              // Queue the current pass before overwriting any resident page.
              // Keep all coverage samples alive until the final resolve.
              if (col > first || bi > 0) {
                device.queue.submit([cmd.finish()])
                cmd = device.createCommandEncoder()
              }
              await pages.prepare(needs, span)
            }
            const pass = cmd.beginRenderPass({
              depthStencilAttachment: depth && {
                view: depth,
                depthClearValue: 1,
                depthLoadOp: bi === 0 ? 'clear' : 'load',
                depthStoreOp: last ? 'discard' : 'store',
              },
              colorAttachments: [
                {
                  view: ms.createView(),
                  resolveTarget: last && !resolve ? out.createView() : undefined,
                  loadOp: bi === 0 ? 'clear' : 'load',
                  storeOp: last && !resolve ? 'discard' : 'store',
                  clearValue: [0, 0, 0, 0],
                },
              ],
            })
            pass.setScissorRect(
              left * scale,
              (y % H) * scale,
              (right - left) * scale,
              height * scale,
            )
            pass.setPipeline(pipe)
            pass.setVertexBuffer(0, vertex)
            pass.setVertexBuffer(1, panel)
            pass.setIndexBuffer(index, 'uint32')
            pass.setBindGroup(0, bindings)
            for (const draw of draws) {
              pass.drawIndexed(draw.count, 1, draw.first, 0, tile)
            }
            pass.end()
          }
          resolve?.(cmd, out, left, y % H, right - left, height)
          cmd.copyTextureToBuffer(
            { texture: out, origin: [0, y % H] },
            { buffer: stage, offset: (col - first) * W * 4, bytesPerRow: columns * W * 4 },
            [W, height],
          )
        }
        const bytes = columns * W * height * 4
        if (map) cmd.copyBufferToBuffer(faultFlag, 0, stage, bytes, 4)
        device.queue.submit([cmd.finish()])
        await stage.mapAsync(GPUMapMode.READ, 0, bytes + (map ? 4 : 0))
        try {
          if (fault) throw Error('WebGPU 印花渲染出错，已停止导出。')
          const src = new Uint32Array(stage.getMappedRange(0, bytes + (map ? 4 : 0)))
          if (map && src[bytes / 4]) throw Error('原始纹理未完整载入，已停止转印。')
          const result = new Uint32Array(width * height)
          for (let j = 0; j < height; j++) {
            const begin = j * columns * W + (x % W)
            result.set(src.subarray(begin, begin + width), j * width)
          }
          // The transfer pass unpremultiplies before rounding to RGBA8.
          // Only the basic viewer path still uses a hardware resolve.
          const rgba = new Uint8Array(result.buffer)
          for (let i = 0; i < result.length; i++) {
            const a = result[i] >>> 24
            if (!a || (mask && !mask[i])) {
              result[i] = 0
              continue
            }
            if (!resolve && a !== 255)
              for (let k = 4 * i; k < 4 * i + 3; k++)
                rgba[k] = Math.min(255, Math.round((rgba[k] * 255) / a))
            if (mask) rgba[i * 4 + 3] = Math.min(a, mask[i])
          }
          return rgba
        } finally {
          stage.unmap()
        }
      },
    }
  } catch (err) {
    device.destroy()
    throw err
  }
}
