// Each vertex component has preprojected GNM identity displacements.
// Use fixed-point multiplication for identical GLB geometry on different GPUs.
const shader = `
@group(0) @binding(0) var<storage, read> packed: array<u32>;
@group(0) @binding(1) var<storage, read> weights: array<i32>;
@group(0) @binding(2) var<storage, read_write> result: array<i32>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let count = arrayLength(&result);
  if (id.x >= count) {return;}
  var sum = 0i;
  for(var mode = 0u; mode < arrayLength(&weights); mode++) {
    let i = mode * count + id.x;
    let val = packed[i / 2u] >> ((i % 2u)*16u);
    let delta = bitcast<i32>(val << 16u) >> 16u;
    sum += weights[mode] * delta;
  }
  result[id.x] = sum;
}`

export type Blend = (weights: Int32Array<ArrayBuffer>) => Promise<Int32Array>
export let device: GPUDevice | undefined

// An idle worker can outlive the adapter (e.g. a phone backgrounding
// the page). Never give the next trial a lost device or its kernel cache.
function remember(gpu: GPUDevice) {
  device = gpu
  void gpu.lost.then(() => {
    if (device === gpu) device = undefined
  })
  return gpu
}

export async function gpuBlend(
  modes: Int16Array<ArrayBuffer>,
  length: number,
): Promise<Blend | undefined> {
  const gpu = await trialDevice()
  if (!gpu) return
  const input = gpu.createBuffer({
    size: modes.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  })
  const coefficients = gpu.createBuffer({
    size: (4 * modes.length) / length,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  })
  const output = gpu.createBuffer({
    size: length * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  })
  gpu.queue.writeBuffer(input, 0, modes)
  const pipe = await gpu.createComputePipelineAsync({
    layout: 'auto',
    compute: { module: gpu.createShaderModule({ code: shader }), entryPoint: 'main' },
  })
  const group = gpu.createBindGroup({
    layout: pipe.getBindGroupLayout(0),
    entries: [input, coefficients, output].map((buffer, binding) => ({
      binding,
      resource: { buffer },
    })),
  })
  return async (weights) => {
    const read = gpu.createBuffer({
      size: length * 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    })
    try {
      const cmd = gpu.createCommandEncoder()
      const pass = cmd.beginComputePass()
      pass.setPipeline(pipe)
      pass.setBindGroup(0, group)
      pass.dispatchWorkgroups(Math.ceil(length / 128))
      pass.end()
      cmd.copyBufferToBuffer(output, 0, read, 0, length * 4)
      gpu.queue.writeBuffer(coefficients, 0, weights)
      gpu.queue.submit([cmd.finish()])
      await read.mapAsync(GPUMapMode.READ)
      return new Int32Array(read.getMappedRange().slice(0))
    } finally {
      read.destroy()
    }
  }
}

// Both GNM surfaces use the same fixed-point blend, including on devices
// without a GPU and after a lost compute device.
export async function shapeBlend(modes: Int16Array<ArrayBuffer>, length: number) {
  let accelerated = await gpuBlend(modes, length).catch(() => undefined)
  return {
    get backend() {
      return accelerated ? 'WebGPU' : 'CPU'
    },
    async evaluate(weights: Int32Array<ArrayBuffer>) {
      if (modes.length !== length * weights.length) throw Error('量体参数与模型不匹配。')
      if (accelerated) {
        try {
          return await accelerated(weights)
        } catch {
          accelerated = undefined
        }
      }
      const deltas = new Int32Array(length)
      weights.forEach((weight, key) => {
        if (!weight) return
        const offset = key * length
        for (let j = 0; j < length; j++) deltas[j] += modes[offset + j] * weight
      })
      return deltas
    },
  }
}

// A dedicated trial worker has its own navigator and device. Do not
// create another device when the page already owns one.
export async function trialDevice() {
  if (device) return device
  const adapter = await globalThis.navigator?.gpu?.requestAdapter()
  if (!adapter) return
  return remember(await adapter.requestDevice())
}
