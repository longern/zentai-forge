import type { Group, Mesh, MeshStandardMaterial } from 'three/webgpu'
import type { Artwork } from './art.ts'

export const examplePath = (import.meta.env?.BASE_URL ?? '/') + 'examples/husky/'
export type Example = {
  scene: Group
  height: number
  file: Blob
  outlines: Record<string, string>
  dispose: () => void
}

// Only an unchanged copy of the bundled example may use its precomputed layout.
// All other uploads must still go through the standard mesh and UV checks.
export async function isHusky(data: ArrayBuffer) {
  if (data.byteLength !== 8201008 || !globalThis.crypto?.subtle) return false
  const bytes = new Uint8Array(await crypto.subtle.digest('SHA-256', data))
  return (
    Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('') ===
    '5277448c52d346eab4add8c4f856523e33d29f9059c2fe6537558460670043ae'
  )
}

async function asset(name: string) {
  const response = await fetch(examplePath + name)
  if (!response.ok) throw Error()
  return response.arrayBuffer()
}

async function pattern() {
  const img = new Image()
  img.src = examplePath + 'pattern.png'
  await img.decode()
  if (img.naturalWidth !== 3000 || img.naturalHeight !== 4000) throw Error()
  const canvas = document.createElement('canvas')
  canvas.width = img.naturalWidth
  canvas.height = img.naturalHeight
  canvas.getContext('2d')!.drawImage(img, 0, 0)
  return canvas
}

export async function loadHusky(copy?: ArrayBuffer): Promise<Artwork> {
  try {
    const [data, canvas, { GLTFLoader }, { default: outlines }] = await Promise.all([
      copy ?? asset('Husky.glb'),
      pattern(),
      import('three/addons/loaders/GLTFLoader.js'),
      import('./husky-outlines.json'),
    ])
    const { scene } = await new GLTFLoader().parseAsync(data, '')
    const height = 1.516 // metres from the floor to the open neckline
    scene.position.y = -height / 2
    return {
      name: '哈士奇 · 无头连体衣',
      canvas,
      sample: {
        scene,
        height,
        file: new Blob([data], { type: 'model/gltf-binary' }),
        outlines,
        dispose() {
          scene.traverse((object) => {
            const part = object as Mesh
            if (!part.isMesh) return
            part.geometry.dispose()
            const material = part.material as MeshStandardMaterial
            material.map?.dispose()
            const bitmap = material.map?.image
            if (typeof ImageBitmap !== 'undefined' && bitmap instanceof ImageBitmap) bitmap.close()
            material.dispose()
          })
        },
      },
    }
  } catch {
    throw Error('哈士奇示例加载失败，请检查网络后重试。')
  }
}
