import { pack, unpack } from "../codec/container.js";
import { encodeWebP } from "../codec/webp.js";
import { isTexels, mipLevels, validateMeta, validateImpostor, type Impostor, type ImpostorMeta } from "./impostor.js";

/** Serializes `impostor`: every field but the layers as JSON, then each map's mip levels as WebP images. */
export async function encodeImpostorAsync(impostor: Impostor): Promise<Uint8Array> {
  validateImpostor(impostor);
  const { layers, ...meta } = impostor;
  const images: Uint8Array[] = [];
  // One at a time: libwebp's WebAssembly encodes synchronously, on one thread.
  for (const layer of layers) {
    if (!isTexels(layer)) {
      images.push(...layer.webp);
      continue;
    }
    for (const [m, data] of layer.entries()) {
      const side = impostor.size >> m;
      images.push(await encodeWebP({ data: new Uint8ClampedArray(data.buffer, data.byteOffset, data.byteLength), width: side, height: side }));
    }
  }
  return pack(meta, images);
}

/**
 * Parses a file written by `encodeImpostorAsync`. Its layers hold the WebP images as stored, which an ImpostorMesh of it
 * draws once they are encoded to GPU blocks: by a Lod that loads it as a level's `load`, else by `encodeMapsAsync`.
 */
export async function decodeImpostorAsync(bytes: Uint8Array): Promise<Impostor> {
  const { meta, layers } = await read(bytes);
  const impostor: unknown = { ...meta, layers: layers.map((webp) => ({ webp })) };
  validateImpostor(impostor);
  return impostor;
}

/** The metadata of the impostor `bytes` holds, and its maps' encoded images, each map's levels. */
async function read(bytes: Uint8Array): Promise<{ meta: ImpostorMeta; layers: Uint8Array[][] }> {
  const { header: meta, files } = await unpack(bytes, fail);
  validateMeta(meta);
  const levels = mipLevels(meta);
  if (files.length !== meta.maps.length * levels) fail("files do not match the maps");
  return { meta, layers: meta.maps.map((_, i) => files.slice(i * levels, (i + 1) * levels)) };
}

function fail(why: string, cause?: unknown): never {
  throw new Error(`Invalid impostor file: ${why}`, { cause });
}
