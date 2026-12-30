import type { InkMesh, Size, Rect } from './plan.ts'
import type { Bytes } from './png.ts'

// Resolve every tile on the same absolute pixel grid, including ZIP crops.
const W = 2048,
  H = 128
const materialShader = `
@group(0) @binding(1) var<storage,read> image:array<u32>;
fn linear(c:vec3f)->vec3f {
  return select(pow((c+.055)/1.055,vec3f(2.4)),c/12.92,c<=vec3f(.04045));
}
fn srgb(c:vec3f)->vec3f {
  return select(1.055*pow(max(c,vec3f(0.)),vec3f(1./2.4))-.055,c*12.92,c<=vec3f(.0031308));
}
fn shade(attr:vec4f,xy:vec2f)->vec4f{
 var texel=vec4f(1.);
 if(arrayLength(&image)>1u){
   let pixel=vec2u(xy)-cfg.origin;
   texel=unpack4x8unorm(image[pixel.y*cfg.stride+pixel.x]);
 }
 let a=attr.a*texel.a;
 return vec4f(srgb(attr.rgb*linear(texel.rgb))*a,a);
}`
const program = `
struct Config { size:vec2f, origin:vec2u, stride:u32, columns:u32 }
@group(0) @binding(0) var<uniform> cfg:Config;
@group(0) @binding(2) var<storage,read> owners:array<u32>;
struct Output {
 @builtin(position) pos:vec4f,
 @location(0) @interpolate(perspective,centroid) ink:vec4f,
 @location(1) @interpolate(flat) tile:vec2f,
 @location(2) @interpolate(flat) panel:u32,
}
@vertex fn vs(@location(0) uv:vec2f, @location(1) paint:vec4f, @location(2) panel:u32,@builtin(instance_index) id:u32)->Output {
 let extent=vec2f(${W}.,${H}.);
 let tile=vec2f(f32(id%cfg.columns),f32(id/cfg.columns))*extent;
 let p=(uv*cfg.size-tile)/extent;
 return Output(vec4f(p*vec2f(2.,-2.)+vec2f(-1.,1.),.5,1.),paint,tile,panel);
}
@fragment fn fs(o:Output)->@location(0) vec4f{
 let xy=o.pos.xy+o.tile;
 let p=vec2u(xy)-cfg.origin;
 let i=p.y*cfg.stride+p.x;
 let owner=(owners[i/4u]>>((i%4u)*8u))&255u;
 if(owner!=255u && owner!=o.panel){discard;}
 return shade(o.ink,xy);}
`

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

    const module = device.createShaderModule({ code: program + materialShader })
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
    })
    const buffer = (length: number, usage: number) => device.createBuffer({ size: length, usage })
    const upload = (a: Float32Array | Uint32Array, usage: number) => {
      const b = buffer(a.byteLength, usage | GPUBufferUsage.COPY_DST)
      device.queue.writeBuffer(b, 0, a.buffer as ArrayBuffer, a.byteOffset, a.byteLength)
      return b
    }
    const vertex = upload(model.vertices, GPUBufferUsage.VERTEX)
    const panel = upload(
      Uint32Array.from({ length: model.panels.length * 3 }, (_, i) => model.panels[Math.floor(i / 3)]),
      GPUBufferUsage.VERTEX,
    )
    const owners = buffer(size.width * H, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST)
    const index = upload(indices, GPUBufferUsage.INDEX)
    const uniform = buffer(32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST)
    const images = model.textures.map(() =>
      buffer(size.width * H * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST),
    )
    const white = buffer(4, GPUBufferUsage.STORAGE)
    const bindings = [white, ...images].map((img) =>
      device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [uniform, img, owners].map((buffer, binding) => ({ binding, resource: { buffer } })),
      }),
    )
    const ms = device.createTexture({
      size: [W, H],
      format,
      sampleCount: 4,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    })
    const out = device.createTexture({
      size: [W, H],
      format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    })
    const stage = buffer(columns * W * H * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST)
    const config = new Uint32Array(8)
    new Float32Array(config.buffer).set([size.width, size.height])
    let fault = false
    device.addEventListener('uncapturederror', () => {
      fault = true
    })
    return {
      backend: 'WebGPU UV',
      close: () => device.destroy(),
      async run(rect: Rect, layers: Bytes[], mask: Bytes, owner: Bytes) {
        const { x, y, width, height } = rect
        if (
          height > H ||
          Math.floor(y / H) !== Math.floor((y + height - 1) / H) ||
          layers.length !== images.length
        )
          throw Error('印花分块坐标无效。')
        config.set([x, y, width, columns], 2)
        device.queue.writeBuffer(uniform, 0, config)
        device.queue.writeBuffer(owners, 0, owner)
        layers.forEach((layer, i) => device.queue.writeBuffer(images[i], 0, layer))
        const cmd = device.createCommandEncoder()
        const first = Math.floor(x / W),
          end = Math.ceil((x + width) / W)
        for (let col = first; col < end; col++) {
          const tile = Math.floor(y / H) * columns + col
          const left = Math.max(0, x - col * W),
            right = Math.min(W, x + width - col * W)
          const pass = cmd.beginRenderPass({
            colorAttachments: [
              {
                view: ms.createView(),
                resolveTarget: out.createView(),
                loadOp: 'clear',
                storeOp: 'discard',
                clearValue: [0, 0, 0, 0],
              },
            ],
          })
          pass.setScissorRect(left, y % H, right - left, height)
          pass.setPipeline(pipe)
          pass.setVertexBuffer(0, vertex)
          pass.setVertexBuffer(1, panel)
          pass.setIndexBuffer(index, 'uint32')
          for (const draw of groups[tile]) {
            pass.setBindGroup(0, bindings[draw.texture === undefined ? 0 : draw.texture + 1])
            pass.drawIndexed(draw.count, 1, draw.first, 0, tile)
          }
          pass.end()
          cmd.copyTextureToBuffer(
            { texture: out, origin: [0, y % H] },
            { buffer: stage, offset: (col - first) * W * 4, bytesPerRow: columns * W * 4 },
            [W, height],
          )
        }
        device.queue.submit([cmd.finish()])
        await stage.mapAsync(GPUMapMode.READ, 0, columns * W * height * 4)
        try {
          if (fault) throw Error('WebGPU 印花渲染出错，已停止导出。')
          const src = new Uint32Array(stage.getMappedRange(0, columns * W * height * 4))
          const result = new Uint32Array(width * height)
          for (let j = 0; j < height; j++) {
            const begin = j * columns * W + (x % W)
            result.set(src.subarray(begin, begin + width), j * width)
          }
          // Resolve returns premultiplied colour. Apply the independent
          // analytic panel coverage after restoring straight PNG alpha.
          const rgba = new Uint8Array(result.buffer)
          for (let i = 0; i < result.length; i++) {
            const a = result[i] >>> 24
            if (!a || (mask && !mask[i])) {
              result[i] = 0
              continue
            }
            if (a !== 255)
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
