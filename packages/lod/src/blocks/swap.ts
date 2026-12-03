import { CompressedTexture, Texture, UnsignedByteType, type Object3D, type Renderer } from "three/webgpu";
import { sampleLike } from "../codec/sampling.js";
import { textureSlots } from "../textures.js";
import { deviceOf, encodeImages } from "./encode.js";
import { formatOf, threeFormat } from "./index.js";

// The maps of a decoded level, a mesh's or an impostor's: images until a Lod draws them, then GPU blocks encoded on its
// renderer's device, a quarter of the memory of their RGBA8 texels.

/**
 * Each decoded map, and the blocks made of one, with the renderer that encodes it and its blocks: the blocks drop their
 * bytes once uploaded, so they draw on that renderer alone.
 */
const swaps = new WeakMap<Texture, { renderer?: Renderer; blocks?: Promise<Texture> }>();

/** A map of `mips`, a decoded mip chain, each half its predecessor's size, that `encodeMaps` replaces with blocks. */
export function decodedMap(mips: readonly ImageBitmap[]): Texture {
  const [base] = mips;
  if (!base) throw new Error("@drawcall/lod: a decoded map has no mips");
  mips.forEach((mip, m) => {
    if (mip.width !== Math.max(1, base.width >> m) || mip.height !== Math.max(1, base.height >> m))
      throw new Error(`@drawcall/lod: mip ${m} of a decoded map is not half the size of the mip before it`);
  });
  const map = new Texture(base);
  // three's types leave out mips as image bitmaps, which its WebGPU backend uploads as it does images.
  Reflect.set(map, "mipmaps", [...mips]);
  map.generateMipmaps = false;
  map.flipY = false;
  map.needsUpdate = true;
  swaps.set(map, {});
  return map;
}

/**
 * Replace every decoded map the materials of `object` bind, their nodes included (see `textureSlots`), with blocks of
 * its mips encoded on `renderer`'s device: BC7 where it samples BC, else ASTC 4x4. A map whose sides are not multiples
 * of the 4-texel block stays as it is. A map another renderer encoded fails: each renderer needs levels of its own.
 */
export async function encodeMaps(object: Object3D, renderer: Renderer): Promise<void> {
  const replaced = textureSlots(object).flatMap(({ holder, key, texture }) => {
    const entry = swaps.get(texture);
    if (!entry) return [];
    if (entry.renderer && entry.renderer !== renderer)
      throw new Error(`@drawcall/lod: the stored map "${texture.name}" belongs to another renderer; each renderer needs levels of its own, loaded again`);
    entry.renderer = renderer;
    entry.blocks ??= encode(texture, renderer);
    return [entry.blocks.then((blocks) => void Reflect.set(holder, key, blocks))];
  });
  await Promise.all(replaced);
}

/**
 * Close the images of the decoded maps the materials of `object` still bind, those no encode replaced (encoding closes
 * its own): for an object whose maps nothing else holds and none is encoding, such as a loader's level as it unloads.
 */
export function closeDecoded(object: Object3D): void {
  for (const { texture } of textureSlots(object)) {
    const mips: unknown[] = swaps.has(texture) ? texture.mipmaps : [];
    for (const mip of mips) if (mip instanceof ImageBitmap) mip.close();
  }
}

async function encode(map: Texture, renderer: Renderer): Promise<Texture> {
  const mips: unknown[] = map.mipmaps;
  const images = mips.map((image) => (image instanceof ImageBitmap && image.width > 0 ? image : fail(map)));
  const [base] = images;
  if (!base) return fail(map);
  const { width, height } = base;
  if (width % 4 || height % 4) return map;
  const device = deviceOf(renderer);
  const format = formatOf(device);
  const bytes = await encodeImages(device, format, images);
  const levels = bytes.map((data, m) => ({ data, width: Math.max(1, width >> m), height: Math.max(1, height >> m) }));
  const blocks = new CompressedTexture(levels, width, height, threeFormat(format), UnsignedByteType);
  sampleLike(blocks, map);
  blocks.needsUpdate = true;
  // three reads a texture's levels again only once it is marked for update.
  blocks.onUpdate = () => (blocks.mipmaps = blocks.mipmaps.map(({ width, height }) => ({ data: EMPTY, width, height })));
  swaps.set(blocks, { renderer, blocks: Promise.resolve(blocks) });
  map.dispose();
  return blocks;
}

const EMPTY = new Uint8Array(0);

function fail(map: Texture): never {
  throw new Error(
    `@drawcall/lod: the decoded map "${map.name}" holds no open image bitmaps; encoding another map of them closes them, so draw copies as clones of one mesh`,
  );
}
