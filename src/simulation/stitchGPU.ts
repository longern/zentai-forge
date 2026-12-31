import { device } from '../engine/gpu.ts'
export type Stepper = {
  cells: Float32Array<ArrayBuffer>
  nodes: Float32Array<ArrayBuffer>
  links: Uint32Array<ArrayBuffer>
  start: Float32Array<ArrayBuffer>
  kx: number
  ky: number
  // Optional contact planes and membrane regularisation for the separate
  // sewing mesh. The old two-plate benchmark continues to use its own law.
  support?: Float32Array<ArrayBuffer>
  dualNormals?: boolean
  backing?: number
}

// Pack the adjacency once per phase. Each row holds corner indices,
// then pairs of vertex indices and float32 spring constants. Only the
// spring slots are floats, so gathering a corner never casts f32 to u32.
export function packLinks(nodes: Uint32Array, entries: number[]) {
  const data = new Uint32Array(entries)
  const weights = new Float32Array(data.buffer)
  for (let i = 0; i < nodes.length; i += 12) {
    for (let j = nodes[i + 9] + 1; j < nodes[i + 10]; j += 2) weights[j] = entries[j]
  }
  return data
}

// Paper directions are columns of the deformation gradient. Axial
// tension-only fibres plus two weak bias fibres; no compressive pressure
// inferred from slack. Gather incident gradients to avoid floating atomics.
const code = `
struct Cell {ids:vec3u, area:f32, grad:vec4f}
struct Node {body:vec3f, step:f32, normal:vec3f, pad:f32, links:vec4u}
@group(0) @binding(0) var<storage,read> cells:array<Cell>;
@group(0) @binding(1) var<storage,read> nodes:array<Node>;
@group(0) @binding(2) var<storage,read> links:array<u32>;
@group(0) @binding(3) var<storage,read_write> cur:array<vec4f>;
@group(0) @binding(4) var<storage,read_write> old:array<vec4f>;
@group(0) @binding(5) var<storage,read_write> forces:array<vec4f>;
@group(0) @binding(6) var<storage,read> support:array<vec4f>;
@group(0) @binding(7) var<storage,read_write> axes:array<vec4f>;
override lanes:u32;
override fitted:bool;
override dualNormals:bool;
override backing:f32;
override flat:bool;
override kx:f32;
override ky:f32;
fn tension(d:vec3f,k:f32)->vec3f{
 let l=max(length(d),0.0001);
 // Weak compression regularisation is separate from the tension
 // used to estimate the reported normal loads.
 let slack=select(select(0.,0.035,fitted),0.15,flat);
 return k*max(l-1.,slack*(l-1.))*d/l;
}
// Restart every contact pass with all forces invalid, including after
// changing secondary normals. The w lane of a fitted point is a dirty
// bit, independent of position, velocity, support and measured travel.
@compute @workgroup_size(lanes)
fn orientations(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;
 if(i<arrayLength(&cur)){cur[i].w=1.;}
 if(i>=arrayLength(&cells)){return;}
 let cell=cells[i];
 axes[i]=vec4f(normalize(nodes[cell.ids.x].normal+nodes[cell.ids.y].normal+nodes[cell.ids.z].normal),0.);
}
@compute @workgroup_size(lanes)
fn element(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;
 if(i>=arrayLength(&cells)){return;}
 let cell=cells[i];let g=cell.grad;
 let a0=cur[cell.ids.x];let a1=cur[cell.ids.y];let a2=cur[cell.ids.z];
 // An element is a pure function of its three current positions within
 // this pass. Reuse only for EXACTLY stationary endpoints. Neighbouring
 // forces, momentum and contact projection are still evaluated each step.
 if(fitted && !flat && max(a0.w,max(a1.w,a2.w))==0.){return;}
 let d=a1.xyz-a0.xyz;
 let e=a2.xyz-a0.xyz;
 let u=d*g.x+e*g.z;let v=d*g.y+e*g.w;
 let bias=0.08*min(kx,ky);
 let r=0.70710678;
 let plus=r*tension(r*(u+v),bias);
 let minus=r*tension(r*(u-v),bias);
 var P=cell.area*(tension(u,kx)+plus+minus);
 var Q=cell.area*(tension(v,ky)+plus-minus);
 if(fitted){
   // Sheet y is up. Weak shear coupling plus a smooth penalty against
   // inverted area. There is no clamp or projection on tensile strain.
   let n=axes[i].xyz;
   let shear=cell.area*(25./290.)*ky*dot(u,v);
   let barrier=cell.area*750.*min(0.,dot(cross(u,v),n)-.28);
   P+=shear*v+barrier*cross(v,n);
   Q+=shear*u+barrier*cross(n,u);
   if(dualNormals){
     // Near the medial axis of a concavity, the body normals of the
     // corners and of the centre can disagree. Treat the second sample
     // as a joint area energy on this triangle, not three independent
     // vertex planes, which can compete with neighbouring faces.
     let h=support[i];
     if(h.w>0.){
       let j=cell.area*750.*min(0.,dot(cross(u,v),h.xyz)-.28);
       P+=j*cross(v,h.xyz);
       Q+=j*cross(h.xyz,u);
     }
   }
 }
 let b=P*g.x+Q*g.y; let c=P*g.z+Q*g.w;
 forces[i*3]=vec4f(-b-c,0.);forces[i*3+1]=vec4f(b,0.);forces[i*3+2]=vec4f(c,0.);
}
// Restrict the original proposal to a plane, a line and an interval
// whenever the next halfspace excludes the previous closest point.
// The tangent is logically the first plane. The start-1 slot is
// reserved by packPlanes and may contain face data, never read it.
fn planeAt(i:u32,start:u32,tangent:vec3f)->vec4f {
 if(i==start){return vec4f(tangent,0.);}
 return support[i];
}
fn feasibleStep(d:vec3f,first:vec3f,n:Node,stop:u32)->vec3f{
 let start=n.links.w-1u;
 var q=first;
 for(var a=n.links.w;a<stop;a++){
   let h=support[a];
   if(dot(h.xyz,q)>=h.w-1.e-6){continue;}
   let p=d+h.xyz*((h.w-dot(h.xyz,d))/dot(h.xyz,h.xyz));
   q=p;
   for(var b=start;b<a;b++){
     let g=planeAt(b,start,n.normal);
     if(dot(g.xyz,q)>=g.w-1.e-6){continue;}
     let v=cross(h.xyz,g.xyz);
     let den=dot(v,v);
     if(den<1.e-12){continue;}
     let anchor=p+cross(v,h.xyz)*((g.w-dot(g.xyz,p))/den);
     var lo=-1.e25;
     var hi=1.e25;
     for(var c=start;c<b;c++){
       let f=planeAt(c,start,n.normal);
       let rate=dot(v,f.xyz);
       let diff=f.w-dot(anchor,f.xyz);
       if(rate>1.e-9){lo=max(lo,diff/rate);}
       if(rate< -1.e-9){hi=min(hi,diff/rate);}
     }
     q=anchor+v*max(lo,min(0.,hi));
   }
 }
 return q;
}
@compute @workgroup_size(lanes)
fn seam(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;
 if(i>=arrayLength(&nodes)){return;}
 let n=nodes[i];let x=cur[i].xyz;
 var g=select(x-n.body,vec3f(0.),flat);
 if(fitted){g=backing*n.pad*(x-n.body);}
 for(var j=n.links.x;j<n.links.y;j++){g+=forces[links[j]].xyz;}
 for(var j=n.links.y;j<n.links.z;j+=2u){g+=bitcast<f32>(links[j+1u])*(x-cur[links[j]].xyz);}
 let delta=select(0.88,0.97,flat)*(x-old[i].xyz)-n.step*g;
 if(flat){
   // No body tether or target photograph in this solve.
   let next=x+delta;
   old[i]=vec4f(next.xy,clamp(next.z,-3.,3.),0.);
   return;
 }
 let d=x+delta-n.body;
 // Unilateral local tangent-plane contact. The neighbourhood restriction
 // limits invalid extrapolation at sharp curvature; monitor saturation.
 var q=d-min(dot(d,n.normal),0.)*n.normal;
 if(fitted){
   var stop=arrayLength(&support);
   if(i+1u<arrayLength(&nodes)){stop=nodes[i+1u].links.w;}
   if(n.links.w<stop){q=feasibleStep(d,q,n,stop);}
   // Refreshing a contact frame can move the proposal by centimetres
   // on a single pass. Limit the integration increment, never the total
   // displacement, stress or extension. A phase must subsequently satisfy
   // all planes and the movement screen to pass.
   let next=n.body+q;
   let step=next-x;
   let travel=length(step);
   var point=next;
   if(travel>0.22){point=x+step*(.22/travel);}
   old[i]=vec4f(point,select(0.,1.,any(point!=x)));
   return;
 }
 old[i]=vec4f(n.body+q*min(1.,15./max(length(q),.0001)),length(q));
}`

// Compile each specialization once per device. Keep the layout common so
// the same resident geometry also works when secondary normals activate.
function kernels(gpu: GPUDevice) {
  const module = gpu.createShaderModule({ code })
  const layout = gpu.createBindGroupLayout({
    entries: Array.from({ length: 8 }, (_, binding) => ({
      binding,
      visibility: GPUShaderStage.COMPUTE,
      buffer: {
        type: binding < 3 || binding === 6 ? ('read-only-storage' as const) : ('storage' as const),
      },
    })),
  })
  const pipeLayout = gpu.createPipelineLayout({ bindGroupLayouts: [layout] })
  const pipelines = new Map<string, Promise<GPUComputePipeline>>()
  function pipeline(entryPoint: string, constants: Record<string, number> = {}) {
    const key = entryPoint + JSON.stringify(constants)
    if (!pipelines.has(key)) {
      const result = gpu.createComputePipelineAsync({
        layout: pipeLayout,
        compute: { module, entryPoint, constants: { lanes, ...constants } },
      })
      pipelines.set(key, result)
      result.catch(() => pipelines.delete(key))
    }
    return pipelines.get(key)!
  }
  return { layout, pipeline }
}
const cache = new WeakMap<GPUDevice, ReturnType<typeof kernels>>()

const lanes = 128
const windowSteps = 64

function solverDevice() {
  if (!device) throw Error('整件试缝需要支持 WebGPU 的设备。')
  return device
}

// One workspace per open/closed phase. Positions, topology, CSR force
// indices, paper gradients and reference normals stay on the GPU between
// contact iterations. Only the packed constraints and node steps may change.
// Never share this state with another trial or reuse it across welding.
export function clothSolver(cloth: Stepper, flat = false) {
  const gpu = solverDevice()
  if (!cache.has(gpu)) cache.set(gpu, kernels(gpu))
  const { layout, pipeline } = cache.get(gpu)!
  const { cells, nodes, links, kx, ky } = cloth
  const size = cloth.start.byteLength
  const groups = Math.ceil(cells.length / (8 * lanes)),
    vertices = Math.ceil(nodes.length / (12 * lanes))
  const buffers: GPUBuffer[] = []
  const dummy = new Float32Array(4)
  let read: GPUBuffer | undefined
  let resident: Float32Array | undefined
  const release = () => {
    for (const b of buffers) b?.destroy()
    read?.destroy()
  }
  function allocate(bytes: number) {
    return gpu.createBuffer({
      size: bytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    })
  }
  async function advance(steps: number, progress: (steps: number) => void, signal: AbortSignal) {
    signal.throwIfAborted()
    if (steps < 2 * windowSteps || steps % windowSteps || !Number.isSafeInteger(steps))
      throw Error('步数需为 64 的倍数且不少于 128。')
    const { start, support, dualNormals, backing } = cloth
    const fitted = Number(!!support)
    const [element, seam, orientations] = await Promise.all([
      pipeline('element', {
        kx,
        ky,
        flat: Number(flat),
        fitted,
        dualNormals: Number(!!dualNormals),
      }),
      pipeline('seam', { flat: Number(flat), fitted, backing: backing ?? 1 }),
      fitted ? pipeline('orientations') : undefined,
    ])
    signal.throwIfAborted()
    const planes = support ?? dummy
    if (!read) {
      const faces = cells.length / 8
      for (const bytes of [
        cells.byteLength,
        nodes.byteLength,
        links.byteLength,
        size,
        size,
        faces * 48,
        planes.byteLength,
        fitted ? faces * 16 : 16,
      ])
        buffers.push(allocate(bytes))
      read = gpu.createBuffer({
        size: 2 * size,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      })
      gpu.queue.writeBuffer(buffers[0], 0, cells)
      gpu.queue.writeBuffer(buffers[2], 0, links)
    }
    if (planes.byteLength > buffers[6].size) {
      buffers[6].destroy()
      buffers[6] = allocate(planes.byteLength)
    }
    // The last vertex uses arrayLength(support) as its stop offset. Bind
    // the live byte range even if the new active set is smaller.
    const both = [0, 1].map((t) =>
      gpu.createBindGroup({
        layout,
        entries: buffers.map((_, i) => ({
          binding: i,
          resource: {
            buffer: buffers[t && (i === 3 || i === 4) ? 7 - i : i],
            size: i === 6 ? planes.byteLength : undefined,
          },
        })),
      }),
    )
    gpu.queue.writeBuffer(buffers[1], 0, nodes)
    gpu.queue.writeBuffer(buffers[6], 0, planes)
    if (start !== resident) gpu.queue.writeBuffer(buffers[3], 0, start)
    resident = undefined

    // Keep two batches in flight so a queue fence never starves the
    // compute unit. Bound outstanding work for cancellation. Read once,
    // retaining the exact last 64-step window for convergence checks.
    let fence: Promise<void> | undefined
    const chunk = 2 * windowSteps
    for (let s = 0; s < steps; s += chunk) {
      signal.throwIfAborted()
      const cmd = gpu.createCommandEncoder()
      if (!s) {
        // Restart with zero velocity, exactly as in the independent solve.
        cmd.copyBufferToBuffer(buffers[3], 0, buffers[4], 0, size)
        if (orientations) {
          const pass = cmd.beginComputePass()
          pass.setPipeline(orientations)
          pass.setBindGroup(0, both[0])
          pass.dispatchWorkgroups(Math.max(groups, vertices))
          pass.end()
        }
      }
      const end = Math.min(steps, s + chunk)
      for (let from = s; from < end; from += windowSteps) {
        const pass = cmd.beginComputePass()
        for (let i = 0; i < windowSteps; i++) {
          pass.setBindGroup(0, both[i % 2])
          pass.setPipeline(element)
          pass.dispatchWorkgroups(groups)
          pass.setPipeline(seam)
          pass.dispatchWorkgroups(vertices)
        }
        pass.end()
        const done = from + windowSteps
        if (done >= steps - windowSteps)
          cmd.copyBufferToBuffer(buffers[3], 0, read, done === steps ? 0 : size, size)
      }
      gpu.queue.submit([cmd.finish()])
      // mapAsync on the readback buffer also fences the final dispatch.
      const next = end < steps ? gpu.queue.onSubmittedWorkDone() : undefined
      if (fence) {
        await fence
        progress(s)
      }
      fence = next
    }
    await read.mapAsync(GPUMapMode.READ)
    try {
      signal.throwIfAborted()
      const data = new Float32Array(read.getMappedRange())
      const points = data.slice(0, start.length)
      const prev = data.slice(start.length)
      resident = points
      progress(steps)
      return { points, prev }
    } finally {
      read.unmap()
    }
  }
  return { advance, release }
}

export async function relaxCloth(
  cloth: Stepper,
  steps: number,
  progress: (steps: number) => void,
  signal: AbortSignal,
  flat = false,
) {
  const solver = clothSolver(cloth, flat)
  try {
    return await solver.advance(steps, progress, signal)
  } finally {
    solver.release()
  }
}
