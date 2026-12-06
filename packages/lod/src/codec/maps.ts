import { DataTexture, RGBFormat, Texture, UnsignedByteType, UnsignedInt5999Type, UVMapping, type Object3D, type Renderer } from "three/webgpu";
import { finestMips } from "./density.js";
import { at } from "../at.js";
import { encodeLater } from "../blocks/swap.js";
import { file, integer, list, record, fail, refuse } from "./fields.js";
import { applySampling, samplingOf } from "./sampling.js";
import { readMips } from "./readback.js";
import { decodeWebP, encodeWebP } from "./webp.js";

// A mesh file's maps: each as WebP images of the mips it draws, or, for light in high dynamic range, as its RGB9E5 texels
// as they are, and how materials sample it.

/** Flags of the textures a map cannot be: a level stores 2D images of 8-bit or RGB9E5 texels. */
const UNSUPPORTED = ["isCubeTexture", "isData3DTexture", "isDataArrayTexture", "isCompressedArrayTexture", "isDepthTexture", "isVideoTexture"];

/**
 * Add `maps`, those of `object`'s materials, to `files`, each as WebP images of its mips from the finest `object` shows
 * up to `maxPixels` tall (see `finestMips`) on, as `renderer`, a bake renderer, samples them (see `readMips`); an RGB9E5
 * map, which holds its mips, as those mips' texels. Returns their metadata. A map that is not a UV-mapped 2D image of
 * 8-bit texels and straight alpha, or of RGB9E5 texels with every mip, fails.
 */
export async function writeMaps(maps: readonly Texture[], object: Object3D, maxPixels: number, renderer: Renderer, files: Uint8Array[]): Promise<unknown[]> {
  for (const map of maps) {
    if (
      UNSUPPORTED.some((flag) => Reflect.get(map, flag) === true) ||
      map.isRenderTargetTexture ||
      (map.type !== UnsignedByteType && map.type !== UnsignedInt5999Type)
    )
      refuse(`"${map.name}", which is not a 2D map of 8-bit or RGB9E5 texels`);
    if (map.type === UnsignedInt5999Type && !rgb9e5Mips(map)) refuse(`"${map.name}", an RGB9E5 map without its mips down to 1×1`);
    if (map.mapping !== UVMapping || map.premultiplyAlpha) refuse(`"${map.name}", which is not a UV-mapped map of straight alpha`);
  }
  const finest = finestMips(object, maxPixels);
  const written: unknown[] = [];
  for (const map of maps) {
    const held = rgb9e5Mips(map);
    if (held) {
      const stored = held.slice(finest.get(map) ?? 0);
      const base = at(stored, 0);
      const texels = stored.map(({ data }) => files.push(new Uint8Array(data.buffer, data.byteOffset, data.byteLength)) - 1);
      written.push({ texels, width: base.width, height: base.height, ...samplingOf(map) });
      continue;
    }
    const images: number[] = [];
    for (const mip of await readMips(map, finest.get(map) ?? 0, renderer)) images.push(files.push(await encodeWebP(mip)) - 1);
    written.push({ images, ...samplingOf(map) });
  }
  return written;
}

/** The maps `writeMaps` wrote, as `values` describe them: their images decoded, to draw as they are or compressed later. */
export function readMaps(values: unknown, files: readonly Uint8Array[]): Promise<Texture[]> {
  return Promise.all(
    list(values).map(async (value) => {
      const meta = record(value);
      if ("texels" in meta) return readRgb9e5(meta, files);
      const mips = await Promise.all(list(meta.images).map((index) => decodeWebP(file(files, index))));
      const [base] = mips;
      if (!base) fail("map without images");
      mips.forEach((mip, m) => {
        if (mip.width !== Math.max(1, base.width >> m) || mip.height !== Math.max(1, base.height >> m)) fail("invalid mip size");
      });
      const map = new Texture(base);
      // three's types leave out mips as image bitmaps, which its WebGPU backend uploads as it does images.
      Reflect.set(map, "mipmaps", mips);
      map.generateMipmaps = false;
      map.flipY = false;
      applySampling(map, meta);
      map.needsUpdate = true;
      encodeLater(map);
      return map;
    }),
  );
}

/** One mip of an RGB9E5 map. */
interface Rgb9e5Mip {
  data: Uint32Array;
  width: number;
  height: number;
}

const isRgb9e5Mip = (mip: unknown): mip is Rgb9e5Mip =>
  typeof mip === "object" && mip !== null && "data" in mip && mip.data instanceof Uint32Array && "width" in mip && "height" in mip;

/** The mips of `map`, an RGB9E5 data texture, down to 1×1, the base first; null for another map or one missing a mip. */
function rgb9e5Mips(map: Texture): Rgb9e5Mip[] | null {
  if (map.type !== UnsignedInt5999Type || !(map instanceof DataTexture)) return null;
  const { width, height } = map.image;
  const mips: unknown[] = map.mipmaps;
  const held = mips.filter(isRgb9e5Mip);
  const whole =
    held.length === mips.length &&
    held.every((mip, m) => mip.width === Math.max(1, width >> m) && mip.height === Math.max(1, height >> m) && mip.data.length === mip.width * mip.height);
  return whole && Math.max(width, height) >> (held.length - 1) === 1 ? held : null;
}

/** An RGB9E5 map `writeMaps` wrote as `meta`, its mips' texels in `files`. */
function readRgb9e5(meta: Record<string, unknown>, files: readonly Uint8Array[]): Texture {
  const [width, height] = [integer(meta.width), integer(meta.height)];
  const mips = list(meta.texels).map((index, m) => {
    const [w, h] = [Math.max(1, width >> m), Math.max(1, height >> m)];
    const bytes = file(files, index);
    if (bytes.byteLength !== w * h * 4) fail("invalid mip size");
    // Its own copy, aligned: a view would keep the whole file alive with the level.
    return { data: new Uint32Array(bytes.slice().buffer), width: w, height: h };
  });
  if (Math.max(width, height) >> (mips.length - 1) !== 1) fail("map without its mips down to 1×1");
  const base = at(mips, 0);
  const map = new DataTexture(base.data, width, height, RGBFormat, UnsignedInt5999Type);
  map.mipmaps = mips;
  map.generateMipmaps = false;
  applySampling(map, meta);
  map.needsUpdate = true;
  return map;
}
