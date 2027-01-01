import type { Object3D, Renderer, Texture } from "three/webgpu";
import { isTexture } from "../three.js";
import { textureSlots } from "../textures.js";

/** Per renderer, what uploaded since its last frame, and the last upload: uploads run in turn. */
const queues = new WeakMap<Renderer, { uploaded: number; last: Promise<void> }>();

/** Upload the textures of `object`'s materials, paced: r187 uploads a texture whole as a render first needs it. */
export async function uploadTextures(renderer: Renderer, object: Object3D): Promise<void> {
  const queue = queues.get(renderer) ?? { uploaded: 0, last: Promise.resolve() };
  queues.set(renderer, queue);
  for (const texture of new Set(textureSlots(object).map(({ texture }) => texture))) {
    const run = queue.last.then(async () => {
      if (queue.uploaded >= FRAME_UPLOAD) await nextFrame();
      const { memory } = renderer.info;
      const known = memory.textures;
      // Measured before it uploads: a texture may drop its bytes once uploaded (see encodeMaps).
      const bytes = bytesOf(texture);
      renderer.initTexture(texture);
      if (memory.textures === known) return;
      // The next frame empties the budget, whether or not an upload waits for it.
      if (queue.uploaded === 0) void nextFrame().then(() => void (queue.uploaded = 0));
      queue.uploaded += bytes;
    });
    queue.last = run.catch(() => {});
    await run;
  }
}

/** A frame's time later: a Quest's browser runs no window frames while a session presents. */
const nextFrame = () => new Promise<void>((resolve) => void setTimeout(resolve, 16));

/**
 * What texture uploads may add in one frame, in bytes: a 2048² RGBA texture. Uploads run on the GPU's queue before the
 * frame that follows them, which waits for them all. A draw's geometry is not paced: its buffers copy in far less time
 * than a texture of the same size and its mipmaps.
 */
const FRAME_UPLOAD = 16 * 2 ** 20;

const sum = (values: number[]) => values.reduce((total, value) => total + value, 0);

/**
 * The bytes `texture` uploads, as three 0.187.0 uploads it: its mip levels', or its image's and the mipmaps three
 * generates from it. An uncompressed cube's image is its six faces, and its mip levels are those after the first, with
 * six images each; a compressed cube's faces carry their own mip levels, unless it has some.
 */
function bytesOf(texture: Texture): number {
  const levels: unknown[] = texture.mipmaps ?? [];
  const cube = Array.isArray(texture.image);
  if (levels.length > 0 && (!cube || Reflect.get(texture, "isCompressedTexture") === true)) return bytesIn(levels);
  const bytes = bytesIn(texture.image) + bytesIn(levels);
  return texture.generateMipmaps && levels.length === 0 ? Math.ceil((bytes * 4) / 3) : bytes;
}

/** The bytes of an image, a mip level, a cube's face or a list of them: its data's, or four per texel. */
function bytesIn(image: unknown): number {
  if (Array.isArray(image)) return sum(image.map(bytesIn));
  if (typeof image !== "object" || image === null) return 0;
  if (isTexture(image)) return bytesIn(image.mipmaps?.length ? image.mipmaps : image.image);
  const images: unknown = Reflect.get(image, "images");
  if (Array.isArray(images)) return bytesIn(images);
  const data: unknown = Reflect.get(image, "data");
  if (ArrayBuffer.isView(data)) return data.byteLength;
  const dimension = (name: string) => {
    const value: unknown = Reflect.get(image, name);
    return typeof value === "number" ? value : 1;
  };
  return dimension("width") * dimension("height") * dimension("depth") * 4;
}
