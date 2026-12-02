import { pack, unpack } from "../codec/container.js";
import { decodeWebP, encodeWebP } from "../codec/webp.js";
import { isTexels, mipLevels, texelPixels, validateFields, validateImpostor, type Impostor, type ImpostorFields } from "./impostor.js";

/** Serializes a baked `impostor`: every field but the layers as JSON, then each map's mip levels as WebP images. */
export async function encodeImpostorAsync(impostor: Impostor): Promise<Uint8Array> {
  validateImpostor(impostor);
  const { layers, ...fields } = impostor;
  if (!layers.every(isTexels)) throw new Error("encodeImpostorAsync: encode a baked impostor; this one holds decoded images");
  const images: Uint8Array[] = [];
  for (const layer of layers)
    for (const [m, data] of layer.entries()) {
      const side = impostor.size >> m;
      images.push(await encodeWebP({ data: new Uint8ClampedArray(data.buffer, data.byteOffset, data.byteLength), width: side, height: side }));
    }
  return pack(fields, images);
}

/**
 * Parses a file written by `encodeImpostorAsync`; needs `createImageBitmap`, a browser's or @drawcall/webgpu's while one
 * of its canvases is open. Its layers hold their decoded images, which make one ImpostorMesh: draw copies as its clones,
 * and decode the file again for other draw settings. A Lod drawing it replaces its atlases with GPU blocks encoded on
 * its renderer, which alone then draws them, and closes the images.
 */
export async function decodeImpostorAsync(bytes: Uint8Array): Promise<Impostor> {
  const { fields, layers } = await read(bytes);
  const impostor: unknown = { ...fields, layers: await Promise.all(layers.map((layer) => Promise.all(layer.map(decodeWebP)))) };
  validateImpostor(impostor);
  return impostor;
}

/** `texelPixels` of the impostor `bytes` holds, read without decoding its maps, which Node may have no decoder for. */
export async function storedTexelPixels(bytes: Uint8Array): Promise<number> {
  return texelPixels((await read(bytes)).fields);
}

/** The fields of the impostor `bytes` holds, and its maps' encoded images, each map's levels. */
async function read(bytes: Uint8Array): Promise<{ fields: ImpostorFields; layers: Uint8Array[][] }> {
  const { header: fields, files } = await unpack(bytes, fail);
  try {
    validateFields(fields);
  } catch (error) {
    fail("invalid metadata", error);
  }
  const levels = mipLevels(fields);
  if (files.length !== fields.maps.length * levels) fail("files do not match the maps");
  return { fields, layers: fields.maps.map((_, i) => files.slice(i * levels, (i + 1) * levels)) };
}

function fail(why: string, cause?: unknown): never {
  throw new Error(`Invalid impostor file: ${why}`, { cause });
}
