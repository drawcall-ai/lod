import { pack, unpack } from "../codec/container.js";
import { decodeWebP, encodeWebP } from "../codec/webp.js";
import { isTexels, mipLevels, texelPixels, validateMeta, validateImpostor, type Impostor, type ImpostorMeta } from "./impostor.js";

/** Serializes a baked `impostor`: every field but the layers as JSON, then each map's mip levels as WebP images. */
export async function encodeImpostorAsync(impostor: Impostor): Promise<Uint8Array> {
  validateImpostor(impostor);
  const { layers, ...meta } = impostor;
  if (!layers.every(isTexels)) throw new Error("encodeImpostorAsync: encode a baked impostor; this one holds decoded images");
  const images: Uint8Array[] = [];
  for (const layer of layers)
    for (const [m, data] of layer.entries()) {
      const side = impostor.size >> m;
      images.push(await encodeWebP({ data: new Uint8ClampedArray(data.buffer, data.byteOffset, data.byteLength), width: side, height: side }));
    }
  return pack(meta, images);
}

/**
 * Parses a file written by `encodeImpostorAsync`; needs `createImageBitmap`, a browser's or @drawcall/webgpu's while one
 * of its canvases is open. Its layers hold their decoded images, which make one ImpostorMesh: draw copies as its clones,
 * and decode the file again for other draw settings. A Lod drawing it replaces its atlases with GPU blocks encoded on
 * its renderer, which alone then draws them, and closes the images.
 */
export async function decodeImpostorAsync(bytes: Uint8Array): Promise<Impostor> {
  const { meta, layers } = await read(bytes);
  const impostor: unknown = { ...meta, layers: await Promise.all(layers.map((layer) => Promise.all(layer.map(decodeWebP)))) };
  validateImpostor(impostor);
  return impostor;
}

/** `texelPixels` of the impostor `bytes` holds, read without decoding its maps, which Node may have no decoder for. */
export async function storedTexelPixels(bytes: Uint8Array): Promise<number> {
  return texelPixels((await read(bytes)).meta);
}

/** The metadata of the impostor `bytes` holds, and its maps' encoded images, each map's levels. */
async function read(bytes: Uint8Array): Promise<{ meta: ImpostorMeta; layers: Uint8Array[][] }> {
  const { header: meta, files } = await unpack(bytes, fail);
  try {
    validateMeta(meta);
  } catch (error) {
    fail(error instanceof Error ? error.message : "invalid metadata", error);
  }
  const levels = mipLevels(meta);
  if (files.length !== meta.maps.length * levels) fail("files do not match the maps");
  return { meta, layers: meta.maps.map((_, i) => files.slice(i * levels, (i + 1) * levels)) };
}

function fail(why: string, cause?: unknown): never {
  throw new Error(`Invalid impostor file: ${why}`, { cause });
}
