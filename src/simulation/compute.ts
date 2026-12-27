import { device } from '../engine/gpu.ts'
import { solveReference, type System, type Solution } from './membrane.ts'

// One invocation per element computes three normal derivatives. A second
// pass gathers incident corners at each stitch, without floating atomics.
const code = `
struct Node { p:vec4f, normal:vec4f }
@group(0) @binding(0) var<storage,read> nodes:array<Node>;
@group(0) @binding(1) var<storage,read> faces:array<u32>;
@group(0) @binding(2) var<storage,read> metric:array<vec4f>;
@group(0) @binding(3) var<storage,read> offsets:array<u32>;
@group(0) @binding(4) var<storage,read_write> state:array<vec4f>;
@group(0) @binding(5) var<storage,read_write> result:array<vec4f>;

fn point(i:u32)->vec3f{
 return nodes[i].p.xyz+nodes[i].normal.xyz*state[i].y;
}
@compute @workgroup_size(128)
fn evaluate(@builtin(global_invocation_id) id:vec3u){
 let f=id.x;
 if(f>=arrayLength(&metric)){return;}
 let a=faces[f*3u]; let b=faces[f*3u+1u]; let c=faces[f*3u+2u];
 let inv=metric[f];
 let base=point(a); let e=point(b)-base;
 let u=e*inv.x; let v=e*inv.y+(point(c)-base)*inv.z;
 let m=dot(u,u); let l=dot(u,v); let k=dot(v,v);
 let mid=.5*(m+k); let d=.5*(m-k); let rad=sqrt(d*d+l*l);
 let sig=sqrt(max(vec2f(0),mid+vec2f(rad,-rad)));
 let s=vec2f(1)-vec2f(1)/max(sig,vec2f(1));
 let mean=.5*(s.x+s.y); let delta=.5*(s.x-s.y)/max(rad,1e-8);
 let P=(u*(mean+d*delta)+v*l*delta)*inv.w;
 let Q=(v*(mean-d*delta)+u*l*delta)*inv.w;
 let gb=P*inv.x+Q*inv.y; let gc=Q*inv.z;
 result[f]=vec4f(dot(-gb-gc,nodes[a].normal.xyz),dot(gb,nodes[b].normal.xyz),dot(gc,nodes[c].normal.xyz),sig.x);
}

@compute @workgroup_size(128)
fn project(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;
 if(i>=arrayLength(&nodes)){return;}
 var gradient=0.0;
 for(var j=offsets[i];j<offsets[i+1];j++){
    let idx=offsets[j];gradient+=result[idx/3u][idx%3u];
 }
 let prev=state[i];
 let next=max(0.0,prev.y-.5*gradient/nodes[i].p.w);
 state[i]=vec4f(next,max(0.,next+.85*(next-prev.x)),prev.y,gradient);
}
`
async function pipelines(gpu: GPUDevice) {
  const module = gpu.createShaderModule({ label: 'Membrane contact', code })
  const layout = gpu.createBindGroupLayout({
    entries: Array.from({ length: 6 }, (_, binding) => ({
      binding,
      visibility: GPUShaderStage.COMPUTE,
      buffer: { type: binding < 4 ? ('read-only-storage' as const) : ('storage' as const) },
    })),
  })
  const options = gpu.createPipelineLayout({ bindGroupLayouts: [layout] })
  const [evaluate, project] = await Promise.all(
    ['evaluate', 'project'].map((entryPoint) =>
      gpu.createComputePipelineAsync({ layout: options, compute: { module, entryPoint } }),
    ),
  )
  return { evaluate, project, layout }
}
let compiled: ReturnType<typeof pipelines> | undefined
export async function solve(s: System, steps = 144): Promise<Solution> {
  const gpu = device
  if (!gpu) return solveReference(s, steps)
  const { evaluate, project, layout } = await (compiled ??= pipelines(gpu))
  const n = s.nodes.length / 8,
    count = s.faces.length / 3
  const buffers: GPUBuffer[] = []
  function allocate(size: number, usage: number) {
    const b = gpu!.createBuffer({ size, usage })
    buffers.push(b)
    return b
  }
  try {
    const inputs = [s.nodes, s.faces, s.rest, s.offsets].map((data) => {
      const b = allocate(data.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST)
      gpu.queue.writeBuffer(b, 0, data)
      return b
    })
    const state = allocate(n * 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC)
    const result = allocate(count * 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC)
    const read = allocate((n + count) * 16, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ)
    const group = gpu.createBindGroup({
      layout,
      entries: [...inputs, state, result].map((buffer, binding) => ({ binding, resource: { buffer } })),
    })
    const cmd = gpu.createCommandEncoder(),
      pass = cmd.beginComputePass()
    pass.setBindGroup(0, group)
    for (let i = 0; i < steps; i++) {
      pass.setPipeline(evaluate)
      pass.dispatchWorkgroups(Math.ceil(count / 128))
      pass.setPipeline(project)
      pass.dispatchWorkgroups(Math.ceil(n / 128))
    }
    pass.end()
    cmd.copyBufferToBuffer(state, 0, read, 0, n * 16)
    cmd.copyBufferToBuffer(result, 0, read, n * 16, count * 16)
    gpu.queue.submit([cmd.finish()])
    await read.mapAsync(GPUMapMode.READ)
    const raw = new Float32Array(read.getMappedRange())
    const column = (size: number, col: number) =>
      Float32Array.from({ length: size }, (_, i) => raw[4 * i + col])
    return {
      gap: column(n, 2),
      gradient: column(n, 3),
      stretch: column(count, 4 * n + 3),
      steps,
      backend: 'WebGPU',
    }
  } finally {
    for (const b of buffers) b.destroy()
  }
}
