import { Cache, CompressedTexture, SRGBColorSpace, UnsignedByteType, UVMapping, type Object3D, type Renderer, type Texture } from "three/webgpu";
import { sampleLike } from "../codec/sampling.js";
import { textureSlots } from "../textures.js";
import { madeChain, heldChain } from "./chain.js";
import { deviceOf, encodeTexture } from "./encode.js";
import { formatOf, threeFormat } from "./index.js";

// The maps of a decoded mesh or of a source: images until a renderer draws them, then GPU blocks encoded on its device,
// a quarter of the memory of their RGBA8 texels.

/**
 * Each map to encode: a decoded map, which holds its mips as images of its own, or a source's, whose one image the GPU
 * makes mips of; once its encode started, the renderer encoding it and its blocks.
 */
const swaps = new WeakMap<Texture, { mips: "held" | "made"; renderer?: Renderer; blocks?: Promise<Texture> }>();

/** The renderer each set of blocks was encoded on: they drop their bytes once uploaded, so they draw on it alone. */
const owners = new WeakMap<Texture, Renderer>();

/** Let `encodeMaps` replace `map`, an image texture with its mips as images, with blocks. */
export function encodeLater(map: Texture): void {
  swaps.set(map, { mips: "held" });
}

/**
 * Let `encodeMaps` replace each UV map of `source`'s materials that is one image bitmap, as a loaded glTF's maps are,
 * with blocks of the mips the GPU makes of it, and close the image. A map or image an earlier load gave fails: a source
 * makes its materials, maps and images anew at each load.
 */
export function encodeSourceLater(source: Object3D): void {
  for (const texture of new Set(textureSlots(source).map(({ texture }) => texture))) {
    const { image } = texture;
    if (swaps.has(texture) || owners.has(texture) || (isBitmap(image) && image.width === 0))
      throw new Error(`@drawcall/lod: a source gave the map "${texture.name}" or its image again; make its materials, maps and images anew at each load`);
    if (texture.mipmaps.length === 0 && isBitmap(image) && texture.mapping === UVMapping && !texture.premultiplyAlpha) swaps.set(texture, { mips: "made" });
  }
}

/** The bakes drawing each object, each until it lets go (see `drawForBake`). */
const baking = new WeakMap<Object3D, Set<Promise<void>>>();

/**
 * Hold `object`, level 0 of the Lod `name`, for a bake, which draws its maps on a renderer of its own, until the
 * returned function lets go; encoding its maps waits until then. An object whose maps a renderer draws, or encodes, as
 * blocks fails.
 */
export function drawForBake(object: Object3D, name: string): () => void {
  if (textureSlots(object).some(({ texture }) => owners.has(texture) || swaps.get(texture)?.renderer !== undefined))
    throw new Error(
      `@drawcall/lod: a bake draws level 0 of the Lod "${name}", which a renderer draws with GPU blocks of its own; bake with levels of its own, loaded again`,
    );
  let release = () => {};
  const held = new Promise<void>((resolve) => (release = resolve));
  const holds = baking.get(object) ?? new Set();
  baking.set(object, holds.add(held));
  return () => {
    holds.delete(held);
    release();
  };
}

/**
 * Replace every map marked to encode that the materials of `object` bind, their nodes included (see `textureSlots`),
 * with blocks of its mips encoded on `renderer`'s device: BC7 where it samples BC, else ASTC 4x4. A map whose sides are
 * not multiples of the 4-texel block stays as it is. A map another renderer encoded fails: each renderer needs levels of
 * its own. A source's images close once nothing in `object` binds them, unless three's Cache, which hands them to the
 * source's next load, is enabled.
 */
export async function encodeMaps(object: Object3D, renderer: Renderer): Promise<void> {
  // A bake drawing the maps keeps them until it lets go.
  const bakes = baking.get(object);
  if (textureSlots(object).some(({ texture }) => swaps.has(texture))) while (bakes?.size) await Promise.all(bakes);
  const slots = textureSlots(object);
  // every map checked before any is claimed
  for (const { texture } of slots) {
    const owner = owners.get(texture) ?? swaps.get(texture)?.renderer;
    if (owner && owner !== renderer)
      throw new Error(`@drawcall/lod: the map "${texture.name}" belongs to another renderer; each renderer needs levels of its own, loaded again`);
  }
  const images = new Set<ImageBitmap>();
  const replaced = slots.flatMap(({ holder, key, texture }) => {
    const entry = swaps.get(texture);
    if (!entry) return [];
    entry.renderer = renderer;
    if (entry.mips === "made" && isBitmap(texture.image)) images.add(texture.image);
    entry.blocks ??= encode(texture, renderer, entry.mips);
    return [
      entry.blocks.then((blocks) => {
        // A map that stays as it is, not whole blocks, draws on any renderer.
        if (blocks === texture) swaps.delete(texture);
        else Reflect.set(holder, key, blocks);
      }),
    ];
  });
  await Promise.all(replaced);
  if (Cache.enabled) return;
  // Closed, an image frees its memory at once: left to the garbage collector, a close-up's maps can exhaust a headset's.
  const bound = new Set(textureSlots(object).map(({ texture }) => texture.image));
  for (const image of images) if (!bound.has(image)) image.close();
}

async function encode(map: Texture, renderer: Renderer, mips: "held" | "made"): Promise<Texture> {
  const images: unknown[] = mips === "held" ? map.mipmaps : [map.image];
  const bitmaps = images.map((image) => (isBitmap(image) ? image : fail(map)));
  const [base] = bitmaps;
  if (!base) return fail(map);
  const { width, height } = base;
  if (width === 0) throw new Error(`@drawcall/lod: the map "${map.name}" has a closed image; make a source's materials, maps and images anew at each load`);
  if (width % 4 || height % 4) return map;
  const device = deviceOf(renderer);
  const format = formatOf(device);
  const bytes = await encodeTexture(device, format, () =>
    mips === "held" ? heldChain(device, bitmaps) : madeChain(device, base, map.flipY, map.colorSpace === SRGBColorSpace),
  );
  const levels = bytes.map((data, m) => ({ data, width: Math.max(1, width >> m), height: Math.max(1, height >> m) }));
  const blocks = new CompressedTexture(levels, width, height, threeFormat(format), UnsignedByteType);
  sampleLike(blocks, map);
  blocks.needsUpdate = true;
  // three reads a texture's levels again only once it is marked for update.
  blocks.onUpdate = () => (blocks.mipmaps = blocks.mipmaps.map(({ width, height }) => ({ data: EMPTY, width, height })));
  owners.set(blocks, renderer);
  if (mips === "held") for (const image of bitmaps) image.close();
  map.dispose();
  return blocks;
}

const EMPTY = new Uint8Array(0);

const isBitmap = (value: unknown): value is ImageBitmap => typeof ImageBitmap === "function" && value instanceof ImageBitmap;

function fail(map: Texture): never {
  throw new Error(`@drawcall/lod: the map "${map.name}" holds no image bitmaps`);
}
