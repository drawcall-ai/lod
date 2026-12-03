import { CompressedTexture, Texture, UnsignedByteType, type Object3D, type Renderer } from "three/webgpu";
import { sampleLike } from "../codec/sampling.js";
import { decodeWebPs, webpSize } from "../codec/webp.js";
import { sizeOf, textureSlots } from "../textures.js";
import { deviceOf, encodeInTurn } from "./encode.js";
import { formatOf, threeFormat } from "./index.js";

// The maps of a decoded level, a mesh's or an impostor's: WebP images until a renderer encodes them, then GPU blocks
// encoded on its device, a quarter of the memory of their RGBA8 texels.

interface Swap {
  /** A stored map's WebP images, its mips from the finest. */
  webp?: readonly Uint8Array[];
  renderer?: Renderer;
  blocks?: Promise<Texture>;
}

/**
 * Each stored map, and the blocks made of one, with the renderer that encodes it and its blocks: the blocks drop their
 * bytes once uploaded, so they draw on that renderer alone.
 */
const swaps = new WeakMap<Texture, Swap>();

/** Stored maps disposed, such as those of a level unloaded while they waited their turn to encode, which they skip. */
const disposed = new WeakSet<Texture>();

/**
 * A map of `webp`, a stored mip chain, each mip half its predecessor's size, as its headers say. Its image is only the
 * size of its finest: it draws once `encodeMapsAsync` replaces it with blocks.
 */
export function storedMap(webp: readonly Uint8Array[]): Texture {
  const sizes = webp.map((bytes, m) => webpSize(bytes) ?? fail(`mip ${m} of a stored map is not a WebP image`));
  const [base] = sizes;
  if (!base) fail("a stored map has no mips");
  sizes.forEach(({ width, height }, m) => {
    if (width !== Math.max(1, base.width >> m) || height !== Math.max(1, base.height >> m))
      fail(`mip ${m} of a stored map is not half the size of the mip before it`);
  });
  const map = new Texture({ width: base.width, height: base.height });
  map.generateMipmaps = false;
  map.flipY = false;
  swaps.set(map, { webp });
  map.addEventListener("dispose", () => disposed.add(map));
  return map;
}

/**
 * A stored map's WebP images, its mips from the finest; undefined for any other texture. A material binding a stored map
 * has no texels for it: encoding replaces it with blocks.
 */
export const storedWebP = (texture: Texture): readonly Uint8Array[] | undefined => swaps.get(texture)?.webp;

/**
 * Replace every stored map the materials of `object` bind, their nodes included (see `textureSlots`), with blocks of
 * its mips encoded on `renderer`'s device: BC7 where it samples BC, else ASTC 4x4. A stored map draws only once
 * encoded: call this before `renderer` draws a decoded level outside a Lod, which encodes the levels it loads as they
 * arrive. A map whose sides are not multiples of the 4-texel block becomes a texture of its images instead. A map
 * another renderer encoded fails: each renderer needs levels of its own, loaded again.
 */
export async function encodeMapsAsync(object: Object3D, renderer: Renderer): Promise<void> {
  const replaced = textureSlots(object).flatMap(({ holder, key, texture }) => {
    const entry = swaps.get(texture);
    if (!entry) return [];
    if (entry.renderer && entry.renderer !== renderer)
      throw new Error(`@drawcall/lod: the stored map "${texture.name}" belongs to another renderer; each renderer needs levels of its own, loaded again`);
    const { webp } = entry;
    entry.renderer = renderer;
    if (webp) entry.blocks ??= encode(texture, webp, renderer);
    return entry.blocks ? [entry.blocks.then((blocks) => void Reflect.set(holder, key, blocks))] : [];
  });
  await Promise.all(replaced);
}

/** `map`'s blocks: its images decoded in its turn to encode, so only one map's texels are decoded at once. */
function encode(map: Texture, webp: readonly Uint8Array[], renderer: Renderer): Promise<Texture> {
  const device = deviceOf(renderer);
  const format = formatOf(device);
  return encodeInTurn(device, format, async (encodeChain) => {
    if (disposed.has(map)) return map;
    const mips = await decodeWebPs(webp);
    let drawn: Texture;
    try {
      const { width, height } = sizeOf(map);
      if (width % 4 || height % 4) drawn = imageTexture(mips);
      else {
        const levels = (await encodeChain(mips)).map((data, m) => ({ data, width: Math.max(1, width >> m), height: Math.max(1, height >> m) }));
        drawn = new CompressedTexture(levels, width, height, threeFormat(format), UnsignedByteType);
        // three reads a texture's levels again only once it is marked for update.
        drawn.onUpdate = () => (drawn.mipmaps = drawn.mipmaps.map(({ width, height }) => ({ data: EMPTY, width, height })));
        for (const mip of mips) mip.close();
      }
    } catch (error) {
      for (const mip of mips) mip.close();
      throw error;
    }
    sampleLike(drawn, map);
    drawn.needsUpdate = true;
    swaps.set(drawn, { renderer, blocks: Promise.resolve(drawn) });
    map.dispose();
    return drawn;
  });
}

const EMPTY = new Uint8Array(0);

/** A texture of `mips`, which it alone holds: disposing it closes them. */
function imageTexture(mips: readonly ImageBitmap[]): Texture {
  const texture = new Texture(mips[0]);
  // three's types leave out mips as image bitmaps, which its WebGPU backend uploads as it does images.
  Reflect.set(texture, "mipmaps", [...mips]);
  texture.generateMipmaps = false;
  texture.flipY = false;
  texture.addEventListener("dispose", () => mips.forEach((mip) => mip.close()));
  return texture;
}

function fail(why: string): never {
  throw new Error(`@drawcall/lod: ${why}`);
}
