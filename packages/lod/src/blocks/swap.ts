import { CompressedTexture, Texture, UnsignedByteType, type Object3D, type Renderer } from "three/webgpu";
import { sampleLike } from "../codec/sampling.js";
import { textureSlots } from "../textures.js";
import { deviceOf, encodeTexture } from "./encode.js";
import { formatOf, threeFormat } from "./index.js";

// The maps of a decoded level, a mesh's or an impostor's: images until a Lod draws them, then GPU blocks encoded on its
// renderer's device, a quarter of the memory of their RGBA8 texels.

/**
 * Each decoded map, and the blocks made of one, with the renderer that encodes it and its blocks: the blocks drop their
 * bytes once uploaded, so they draw on that renderer alone.
 */
const swaps = new WeakMap<Texture, { renderer?: Renderer; blocks?: Promise<Texture> }>();

/** The decoded images each map holds: disposing the map, as encoding it does, closes them, so no other map may hold them. */
const owned = new WeakSet<ImageBitmap>();

/**
 * A map of `mips`, a decoded mip chain, each half its predecessor's size, that `encodeMaps` replaces with blocks. Images
 * another map holds fail: share that map, as clones of its mesh do.
 */
export function decodedMap(mips: readonly ImageBitmap[]): Texture {
  const [base] = mips;
  if (!base) throw new Error("@drawcall/lod: a decoded map has no mips");
  if (mips.some((mip) => owned.has(mip))) throw new Error("@drawcall/lod: another map holds these decoded images; clone its mesh, or decode the file again");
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
  for (const mip of mips) owned.add(mip);
  // The images are the map's alone, so they go with it, encoded or not.
  map.addEventListener("dispose", () => mips.forEach((mip) => mip.close()));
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

async function encode(map: Texture, renderer: Renderer): Promise<Texture> {
  const mips: unknown[] = map.mipmaps;
  const images = mips.map((image) => (image instanceof ImageBitmap ? image : fail(map)));
  const [base] = images;
  if (!base) return fail(map);
  const { width, height } = base;
  if (width % 4 || height % 4) return map;
  const device = deviceOf(renderer);
  const format = formatOf(device);
  const chain = upload(device, images);
  let bytes: Uint8Array[];
  try {
    bytes = await encodeTexture(device, format, chain);
  } finally {
    chain.destroy();
  }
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

/** `mips`, a mip chain, as an RGBA8 texture on `device` that gputex encodes. */
function upload(device: GPUDevice, mips: readonly ImageBitmap[]): GPUTexture {
  const [base] = mips;
  if (!base) throw new Error("@drawcall/lod: a map has no mips");
  const texture = device.createTexture({
    size: [base.width, base.height],
    format: "rgba8unorm",
    mipLevelCount: mips.length,
    usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  mips.forEach((source, mipLevel) => device.queue.copyExternalImageToTexture({ source }, { texture, mipLevel }, [source.width, source.height]));
  return texture;
}

function fail(map: Texture): never {
  throw new Error(`@drawcall/lod: the decoded map "${map.name}" holds no image bitmaps`);
}
