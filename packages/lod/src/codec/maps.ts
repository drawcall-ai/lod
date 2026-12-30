import { Texture, UnsignedByteType, UVMapping, type Object3D, type Renderer } from "three/webgpu";
import { finestMips } from "./density.js";
import { encodeLater } from "../blocks/swap.js";
import { file, list, record, fail, refuse } from "./fields.js";
import { applySampling, samplingOf } from "./sampling.js";
import { readMips } from "./readback.js";
import { decodeWebP, encodeWebP } from "./webp.js";

// A mesh file's maps: each as one WebP image, or one per mip where the map has mips of its own, such as a cut-out's that
// keep its coverage, and how materials sample it.

/** Flags of the textures a map cannot be: a level stores 2D images of 8-bit texels. */
const UNSUPPORTED = ["isCubeTexture", "isData3DTexture", "isDataArrayTexture", "isCompressedArrayTexture", "isDepthTexture", "isVideoTexture"];

/**
 * Add `maps`, those of `object`'s materials, to `files`, each from the finest mip `object` shows up to `maxPixels` tall
 * (see `finestMips`), the smaller ones only where the map has them: else the GPU makes them at load. Texels are as `renderer`, a bake renderer, samples them (see `readMips`). Returns
 * their metadata. A map that is not a UV-mapped 2D image of 8-bit texels and straight alpha fails.
 */
export async function writeMaps(maps: readonly Texture[], object: Object3D, maxPixels: number, renderer: Renderer, files: Uint8Array[]): Promise<unknown[]> {
  for (const map of maps) {
    if (UNSUPPORTED.some((flag) => Reflect.get(map, flag) === true) || map.isRenderTargetTexture || map.type !== UnsignedByteType)
      refuse(`"${map.name}", which is not a 2D map of 8-bit texels`);
    if (map.mapping !== UVMapping || map.premultiplyAlpha) refuse(`"${map.name}", which is not a UV-mapped map of straight alpha`);
  }
  const finest = finestMips(object, maxPixels);
  const written: unknown[] = [];
  for (const map of maps) {
    const images: number[] = [];
    const mips = await readMips(map, finest.get(map) ?? 0, renderer);
    for (const mip of map.mipmaps.length > 1 ? mips : mips.slice(0, 1)) images.push(files.push(await encodeWebP(mip)) - 1);
    written.push({ images, ...samplingOf(map) });
  }
  return written;
}

/** The maps `writeMaps` wrote, as `values` describe them: their images decoded, to draw as they are or compressed later. */
export function readMaps(values: unknown, files: readonly Uint8Array[]): Promise<Texture[]> {
  return Promise.all(
    list(values).map(async (value) => {
      const meta = record(value);
      const mips = await Promise.all(list(meta.images).map((index) => decodeWebP(file(files, index))));
      const [base] = mips;
      if (!base) fail("map without images");
      mips.forEach((mip, m) => {
        if (mip.width !== Math.max(1, base.width >> m) || mip.height !== Math.max(1, base.height >> m)) fail("invalid mip size");
      });
      const map = new Texture(base);
      if (mips.length > 1) {
        // three's types leave out mips as image bitmaps, which its WebGPU backend uploads as it does images.
        Reflect.set(map, "mipmaps", mips);
        map.generateMipmaps = false;
      }
      map.flipY = false;
      applySampling(map, meta);
      map.needsUpdate = true;
      encodeLater(map);
      return map;
    }),
  );
}
