import { device } from '../engine/gpu.ts'
export type Stepper = {
  cells: Float32Array<ArrayBuffer>
  nodes: Float32Array<ArrayBuffer>
  links: Float32Array<ArrayBuffer>
  start: Float32Array<ArrayBuffer>
  kx: number
  ky: number
  // Optional contact planes and membrane regularisation for the separate
  // sewing mesh. The old two-plate benchmark continues to use its own law.
  support?: Float32Array<ArrayBuffer>
  dualNormals?: boolean
  backing?: number
}

// Paper directions are columns of the deformation gradient. Axial
// tension-only fibres plus two weak bias fibres; no compressive pressure
// inferred from slack. Gather incident gradients to avoid floating atomics.
const code = `
struct Cell {ids:vec3u, area:f32, grad:vec4f}
struct Node {body:vec3f, step:f32, normal:vec3f, pad:f32, links:vec4u}
@group(0) @binding(0) var<storage,read> cells:array<Cell>;
@group(0) @binding(1) var<storage,read> nodes:array<Node>;
@group(0) @binding(2) var<storage,read> links:array<f32>;
@group(0) @binding(3) var<storage,read_write> cur:array<vec4f>;
@group(0) @binding(4) var<storage,read_write> old:array<vec4f>;
@group(0) @binding(5) var<storage,read_write> forces:array<vec4f>;
@group(0) @binding(6) var<storage,read> support:array<vec4f>;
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
@compute @workgroup_size(64)
fn element(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;
 if(i>=arrayLength(&cells)){return;}
 let cell=cells[i];let g=cell.grad;
 let d=cur[cell.ids.y].xyz-cur[cell.ids.x].xyz;
 let e=cur[cell.ids.z].xyz-cur[cell.ids.x].xyz;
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
   let n=normalize(nodes[cell.ids.x].normal+nodes[cell.ids.y].normal+nodes[cell.ids.z].normal);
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
@compute @workgroup_size(64)
fn seam(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;
 if(i>=arrayLength(&nodes)){return;}
 let n=nodes[i];let x=cur[i].xyz;
 var g=select(x-n.body,vec3f(0.),flat);
 if(fitted){g=backing*n.pad*(x-n.body);}
 for(var j=n.links.x;j<n.links.y;j++){g+=forces[u32(links[j])].xyz;}
 for(var j=n.links.y;j<n.links.z;j+=2u){g+=links[j+1u]*(x-cur[u32(links[j])].xyz);}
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
   if(travel>0.22){old[i]=vec4f(x+step*(.22/travel),length(q));}
   else {old[i]=vec4f(next,length(q));}
   return;
 }
 old[i]=vec4f(n.body+q*min(1.,15./max(length(q),.0001)),length(q));
}`

export async function relaxCloth(
  cloth: Stepper,
  steps: number,
  progress: (steps: number) => void,
  signal: AbortSignal,
  flat = false,
) {
  signal.throwIfAborted()
  const gpu = device
  if (!gpu) throw Error('整件试缝需要支持 WebGPU 的设备。')
  const batch = 64
  if (steps < 2 * batch || steps % batch) throw Error('步数需为 64 的倍数且不少于 128。')
  const { cells, nodes, links, start, kx, ky } = cloth
  const module = gpu.createShaderModule({ code })
  const layout = gpu.createBindGroupLayout({
    entries: Array.from({ length: 7 }, (_, binding) => ({
      binding,
      visibility: GPUShaderStage.COMPUTE,
      buffer: {
        type: binding < 3 || binding === 6 ? ('read-only-storage' as const) : ('storage' as const),
      },
    })),
  })
  const pipeLayout = gpu.createPipelineLayout({ bindGroupLayouts: [layout] })
  const [element, seam] = await Promise.all(
    ['element', 'seam'].map((entryPoint) =>
      gpu.createComputePipelineAsync({
        layout: pipeLayout,
        compute: {
          module,
          entryPoint,
          constants:
            entryPoint === 'element'
              ? {
                  kx,
                  ky,
                  flat: Number(flat),
                  fitted: Number(!!cloth.support),
                  dualNormals: Number(!!cloth.dualNormals),
                }
              : {
                  flat: Number(flat),
                  fitted: Number(!!cloth.support),
                  backing: cloth.backing ?? 1,
                },
        },
      }),
    ),
  )
  const buffers: GPUBuffer[] = []
  try {
    for (const data of [
      cells,
      nodes,
      links,
      start,
      start,
      new Float32Array((cells.length / 8) * 12),
      cloth.support ?? new Float32Array(4),
    ]) {
      const buffer = gpu.createBuffer({
        size: data.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      })
      buffers.push(buffer)
      gpu.queue.writeBuffer(buffer, 0, data)
    }
    const both = [0, 1].map((t) =>
      gpu.createBindGroup({
        layout,
        entries: buffers.map((_, i) => ({
          binding: i,
          resource: { buffer: buffers[t && (i === 3 || i === 4) ? 7 - i : i] },
        })),
      }),
    )
    const size = start.byteLength
    const read = gpu.createBuffer({
      size: 2 * size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    })
    buffers.push(read)
    for (let s = batch; s <= steps; s += batch) {
      signal.throwIfAborted()
      const cmd = gpu.createCommandEncoder()
      const pass = cmd.beginComputePass()
      for (let i = 0; i < batch; i++) {
        pass.setBindGroup(0, both[i % 2])
        pass.setPipeline(element)
        pass.dispatchWorkgroups(Math.ceil(cells.length / 512))
        pass.setPipeline(seam)
        pass.dispatchWorkgroups(Math.ceil(nodes.length / (12 * 64)))
      }
      pass.end()
      if (s >= steps - batch)
        cmd.copyBufferToBuffer(buffers[3], 0, read, s === steps ? 0 : size, size)
      gpu.queue.submit([cmd.finish()])
      await gpu.queue.onSubmittedWorkDone()
      progress(s)
    }
    await read.mapAsync(GPUMapMode.READ)
    const data = new Float32Array(read.getMappedRange())
    return {
      points: data.slice(0, start.length),
      prev: data.slice(start.length),
    }
  } finally {
    for (const b of buffers) b.destroy()
  }
}
