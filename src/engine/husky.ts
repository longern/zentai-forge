import { type Group, Mesh, MeshStandardMaterial, BufferGeometry, BufferAttribute } from 'three/webgpu'
import { prepare, type Controls } from '../print/client.ts'
import type { Design } from './art.ts'

const examplePath = (import.meta.env?.BASE_URL ?? '/') + 'examples/husky/'
export const mannequinColor = '#d9a583'
export type Example = {
  mannequin: Mesh
  scene: Group
  height: number
  file: Blob
  artworkPath: string
  outlines: Record<string, string>
  dispose: () => void
}

// Older S18 downloads use the current art but the pre-standing-v1 collar.
// The first edition uses both the old artwork and the old mannequin.
const current = {
  folder: '',
  mannequin: 'mannequin.bin',
  digest: 'fd693529502ad44cb0259c8d06d43c9decbd3d83876fdbb8f3544123c009e38c',
}
const originalHead = 'original/mannequin.bin'
const editions = new Map([
  [9707892, current],
  [
    9707848,
    {
      mannequin: originalHead,
      folder: '',
      digest: 'e3c356fc73a30f81d3d2267d87e930847b01c01fe809b93b011371c86d892dc4',
    },
  ],
  [
    8201008,
    {
      mannequin: originalHead,
      folder: 'original/',
      digest: '5277448c52d346eab4add8c4f856523e33d29f9059c2fe6537558460670043ae',
    },
  ],
])
// Only an unchanged copy of a bundled example may use its precomputed layout.
// All other uploads must still go through the standard mesh and UV checks.
export async function isHusky(data: ArrayBuffer) {
  const edition = editions.get(data.byteLength)
  if (!edition || !globalThis.crypto?.subtle) return false
  const bytes = new Uint8Array(await crypto.subtle.digest('SHA-256', data))
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('') === edition.digest
}

async function asset(name: string) {
  const response = await fetch(examplePath + name)
  if (!response.ok) throw Error()
  return response.arrayBuffer()
}

export async function loadHusky(copy?: ArrayBuffer, controls?: Controls): Promise<Design> {
  try {
    // loadFile has verified the exact digest of any uploaded copy.
    const edition = copy ? editions.get(copy.byteLength) : current
    if (!edition) throw Error()
    const { folder } = edition
    const [data, art, { GLTFLoader }, { default: outlines }, head] = await Promise.all([
      copy ?? asset('Husky.glb'),
      asset(folder + 'pattern.png').then((buf) =>
        prepare(new Blob([buf], { type: 'image/png' }), false, controls),
      ),
      import('three/addons/loaders/GLTFLoader.js'),
      import('./husky-outlines.json'),
      asset(edition.mannequin),
    ])
    if (art.source.width !== 3000 || art.source.height !== 4000) throw Error()
    const { scene } = await new GLTFLoader().parseAsync(data, '')
    // Only the uncovered portion of the original fixed mannequin. Do not
    // use the visitor's fitted mesh or write this geometry to the sample GLB.
    const count = new DataView(head).getUint32(0, true)
    const geometry = new BufferGeometry()
    geometry.setAttribute('position', new BufferAttribute(new Float32Array(head, 4, count * 3), 3))
    geometry.setIndex(new BufferAttribute(new Uint16Array(head, 4 + count * 12), 1))
    geometry.computeVertexNormals()
    const mannequin = new Mesh(
      geometry,
      new MeshStandardMaterial({ color: mannequinColor, roughness: 0.8 }),
    )
    scene.add(mannequin)
    const height = 1.75
    scene.position.y = -height / 2
    return {
      name: '哈士奇 · 无头连体衣',
      ...art,
      sample: {
        mannequin,
        artworkPath: examplePath + folder,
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
  } catch (e) {
    if (controls?.signal.aborted) throw e
    throw Error('哈士奇示例加载失败，请检查网络后重试。')
  }
}
