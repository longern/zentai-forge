// glTF defaults to repeating in both directions. Mode 0 is clamp, also
// used by our independent 3:4 atlas imports. These IDs are shared with WGSL.
export const clamp = 0,
  repeat = 1,
  mirror = 2
function axis(value = 10497) {
  if (value === 33071) return clamp
  if (value === 10497) return repeat
  if (value === 33648) return mirror
  throw Error('GLB 贴图的平铺方式无效。')
}
export function samplerMode(sampler?: { wrapS?: number; wrapT?: number }) {
  return axis(sampler?.wrapS) + 4 * axis(sampler?.wrapT)
}

export function wrap(value: number, mode: number) {
  if (mode === repeat) return value - Math.floor(value)
  if (mode === mirror) return 1 - Math.abs(1 - (value - 2 * Math.floor(value / 2)))
  return Math.max(0, Math.min(1, value))
}

type Transform = { offset?: number[]; rotation?: number; scale?: number[]; texCoord?: number }
type TextureInfo = { texCoord?: number; extensions?: { KHR_texture_transform?: Transform } }
export function textureSet(tex: TextureInfo) {
  const set = tex.extensions?.KHR_texture_transform?.texCoord ?? tex.texCoord ?? 0
  if (!Number.isSafeInteger(set) || set < 0) throw Error('基础色贴图指定了无效的 UV 通道。')
  return 'TEXCOORD_' + set
}

// glTF uses the top left of the image as the origin. Apply the affine
// transform before interpolation, but address repeated tiles after it.
export function textureTransform(tex: TextureInfo) {
  const {
    offset = [0, 0],
    scale = [1, 1],
    rotation = 0,
  } = tex.extensions?.KHR_texture_transform ?? {}
  if (
    ![offset, scale].every((v) => Array.isArray(v) && v.length === 2 && v.every(Number.isFinite)) ||
    !Number.isFinite(rotation)
  )
    throw Error('GLB 的贴图变换无效。')
  const c = Math.cos(rotation),
    s = Math.sin(rotation)
  return [c * scale[0], -s * scale[1], offset[0], s * scale[0], c * scale[1], offset[1]]
}
