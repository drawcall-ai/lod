import { UnsignedByteType, UVMapping, type Object3D, type Renderer, type Texture } from "three/webgpu";
import { finestMips } from "./density.js";
import { at } from "../at.js";
import { decodedMap } from "../blocks/swap.js";
import { file, list, record, fail, refuse } from "./fields.js";
import { applySampling, samplingOf } from "./sampling.js";
import { readMips } from "./readback.js";
import { encodeWebP, withDecodedWebPs } from "./webp.js";

// A mesh file's maps: each as WebP images of the mips it draws, and how materials sample it.

/** Flags of the textures a map cannot be: a level stores 2D images of 8-bit texels. */
const UNSUPPORTED = ["isCubeTexture", "isData3DTexture", "isDataArrayTexture", "isCompressedArrayTexture", "isDepthTexture", "isVideoTexture"];

/**
 * Add `maps`, those of `object`'s materials, to `files`, each as WebP images of its mips from the finest `object` shows
 * up to `maxPixels` tall (see `finestMips`) on, as `renderer`, a bake renderer, samples them (see `readMips`); returns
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
    for (const mip of await readMips(map, finest.get(map) ?? 0, renderer)) images.push(files.push(await encodeWebP(mip)) - 1);
    written.push({ images, ...samplingOf(map) });
  }
  return written;
}

/** The maps `writeMaps` wrote, as `values` describe them: their images decoded, to draw as they are or compressed later. */
export function readMaps(values: unknown, files: readonly Uint8Array[]): Promise<Texture[]> {
  const metas = list(values).map(record);
  const chains = metas.map((meta) => list(meta.images).map((index) => file(files, index)));
  return withDecodedWebPs(
    chains,
    (images) =>
      metas.map((meta, i) => {
        let map: Texture;
        try {
          map = decodedMap(at(images, i));
        } catch (error) {
          fail("invalid mip chain", error);
        }
        applySampling(map, meta);
        return map;
      }),
    fail,
  );
}
