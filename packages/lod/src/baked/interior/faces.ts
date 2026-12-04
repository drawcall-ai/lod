import {
  AmbientLight,
  Box3,
  DataArrayTexture,
  DataUtils,
  HalfFloatType,
  LinearFilter,
  LinearMipmapLinearFilter,
  MathUtils,
  NoColorSpace,
  PerspectiveCamera,
  SRGBColorSpace,
  Scene,
  RenderTarget,
  Vector3,
  type Renderer,
} from "three/webgpu";
import { bakeCopy, readFloats, type BakeCopy } from "../../bake.js";
import { showDetail } from "../../source/detail.js";
import { nextTask } from "../../task.js";
import { linearToSrgb } from "../../mips.js";
import type { Room } from "./rooms.js";

/**
 * The six faces of a room's cube, in layer order: the direction each looks and its up.
 * Its right is forward × up. The baked material's shader (material.ts) reads this table.
 */
export const FACES: ReadonlyArray<readonly [forward: Vector3, up: Vector3]> = [
  [new Vector3(1, 0, 0), new Vector3(0, 1, 0)],
  [new Vector3(-1, 0, 0), new Vector3(0, 1, 0)],
  [new Vector3(0, 1, 0), new Vector3(0, 0, -1)],
  [new Vector3(0, -1, 0), new Vector3(0, 0, 1)],
  [new Vector3(0, 0, 1), new Vector3(0, 1, 0)],
  [new Vector3(0, 0, -1), new Vector3(0, 1, 0)],
];

/** What each room shows, per cube face: see `renderFaces`. */
export interface Faces {
  /** the light each room reflects under white ambient light of irradiance π: its colours, in 8-bit sRGB */
  response: DataArrayTexture;
  /**
   * the light each room gives off itself (emissive and unlit materials, and light baked into its materials, such as a
   * light map), in linear half floats, so that the faint glow of rooms lit in physical light units keeps its value; null
   * when none does
   */
  glow: DataArrayTexture | null;
  /** how far each face's view reaches past its edges: tan of half its field of view */
  span: number;
}

/**
 * Render each of `rooms`, placed in the source's space, from its box's centre, six square
 * `size`-pixel images, with the exterior hidden and the other rooms shown, seen through doorways: once in white ambient light and once in none. The difference is how the room
 * responds to light, which the baked material scales by the ambient and probe light at its windows plus the
 * environment at each wall;
 * what shows without light is the room's glow. Layer room × 6 + face of each result,
 * rows bottom-up: (u, v) = (0.5, 0.5) + 0.5 × (x, y) / (z × span), with x, y and z
 * along the face's right, up and forward. Each image reaches a texel past its edges, so
 * filtering at a face's border reads the neighbouring face's content. `renderer` is set
 * up for bakes (see `checkBakeRenderer`).
 */
export async function renderFaces(rooms: readonly Room[], boxes: readonly Box3[], size: number, renderer: Renderer): Promise<Faces> {
  // At π, three's Lambert (albedo / π) shows a surface in its own colour.
  const ambient = new AmbientLight(0xffffff, Math.PI);
  const scene = new Scene().add(ambient);
  const copies: BakeCopy[] = [];
  try {
    for (const { object, placement } of rooms) {
      const baked = await bakeCopy(object);
      copies.push(baked);
      const copy = baked.root;
      copy.matrixAutoUpdate = false;
      copy.matrix.copy(placement);
      // Shown: the rooms are hidden while the source bakes.
      copy.visible = true;
      showDetail(copy);
      scene.add(copy);
    }
    return await renderRooms(scene, ambient, boxes, size, renderer);
  } finally {
    for (const baked of copies) baked.dispose();
  }
}

/** `renderFaces` of the rooms in `scene`, which `ambient` lights. */
async function renderRooms(scene: Scene, ambient: AmbientLight, boxes: readonly Box3[], size: number, renderer: Renderer): Promise<Faces> {
  scene.updateMatrixWorld(true);
  const span = 1 + 2 / size;
  const camera = new PerspectiveCamera(MathUtils.radToDeg(2 * Math.atan(span)), 1);
  camera.matrixAutoUpdate = false;
  camera.layers.enableAll();
  // Every image side by side, read back at once: a row of six faces lit, then a row of them in no light, per room.
  const target = new RenderTarget(size * 6, size * 2 * boxes.length, { type: HalfFloatType, depthBuffer: true });
  const right = new Vector3();
  const back = new Vector3();
  const centre = new Vector3();
  const extent = new Vector3();
  /** Render the image of face `f` in row `row`, counted from the bottom; the images' squares and depths never meet. */
  const shoot = (f: number, row: number) => {
    // WebGPU counts viewport rows from the top.
    target.viewport.set(f * size, target.height - (row + 1) * size, size, size);
    renderer.render(scene, camera);
  };
  // Far enough to see through doorways into any other room.
  const reach =
    boxes
      .reduce((all, box) => all.union(box), new Box3())
      .getSize(extent)
      .length() * 2;
  const previous = renderer.getRenderTarget();
  let read: Float32Array;
  try {
    renderer.setRenderTarget(target);
    renderer.clear(true, true, true);
    // Every image lit, then every one in no light: switching the light changes the scene's lights, which costs every
    // material drawn after the switch a rebuild of its lighting.
    for (const lit of [true, false]) {
      ambient.visible = lit;
      for (const [i, box] of boxes.entries()) {
        camera.near = box.getSize(extent).length() * 1e-3;
        camera.far = reach;
        camera.updateProjectionMatrix();
        box.getCenter(centre);
        for (const [f, [forward, up]] of FACES.entries()) {
          camera.matrix.makeBasis(right.crossVectors(forward, up), up, back.copy(forward).negate()).setPosition(centre);
          camera.updateMatrixWorld(true);
          shoot(f, i * 2 + (lit ? 0 : 1));
        }
        // Yield to the page between rooms, so that a long bake does not freeze it.
        await nextTask();
      }
    }
    read = await readFloats(renderer, target, 0);
  } finally {
    renderer.setRenderTarget(previous);
    target.dispose();
  }
  // Each image as a layer of its own, rows bottom first, as `read` is.
  const face = size * size * 4;
  const lit = new Float32Array(face * 6 * boxes.length);
  const glow = new Float32Array(face * 6 * boxes.length);
  const row = size * 6 * 4;
  for (let i = 0; i < boxes.length; i++)
    for (let f = 0; f < 6; f++)
      for (let y = 0; y < size; y++)
        for (const [into, image] of [
          [lit, i * 2],
          [glow, i * 2 + 1],
        ] as const) {
          const from = (image * size + y) * row + f * size * 4;
          into.set(read.subarray(from, from + size * 4), (i * 6 + f) * face + y * size * 4);
        }
  // No light below 0 or NaN, and light past a half float's range, which reads back as Infinity, held at its maximum.
  for (const values of [lit, glow])
    for (let i = 0; i < values.length; i++) {
      const value = values[i] ?? 0;
      values[i] = value >= 0 ? Math.min(value, HALF_MAX) : 0;
    }
  // Light adds up: response = lit - glow, a colour, which 8 bits in sRGB hold; its alpha is opaque.
  const response = Uint8Array.from(lit, (value, i) => (i % 4 === 3 ? 255 : linearToSrgb(Math.max(0, value - (glow[i] ?? 0))) * 255 + 0.5));
  const glowing = glow.some((v, i) => i % 4 !== 3 && v > 0);
  return {
    response: layers(response, size, boxes.length),
    glow: glowing ? layers(Uint16Array.from(glow, DataUtils.toHalfFloat), size, boxes.length) : null,
    span,
  };
}

const HALF_MAX = 65504;

/** `data` as layers: bytes in sRGB, or linear half floats. */
function layers(data: Uint8Array | Uint16Array, size: number, rooms: number): DataArrayTexture {
  const texture = new DataArrayTexture(data, size, size, rooms * 6);
  const half = data instanceof Uint16Array;
  if (half) texture.type = HalfFloatType;
  texture.colorSpace = half ? NoColorSpace : SRGBColorSpace;
  texture.minFilter = LinearMipmapLinearFilter;
  texture.magFilter = LinearFilter;
  texture.generateMipmaps = true;
  texture.needsUpdate = true;
  return texture;
}
