import { RGBAFormat, type Renderer } from "three/webgpu";
import { threeFormat, type BlockFormat } from "../blocks/index.js";
import { encodeBlocks } from "../blocks/encode.js";
import { readKtx2, writeKtx2, type Ktx2File } from "../codec/ktx2.js";
import { validateImpostor, type Impostor } from "./impostor.js";

// A stored impostor is a KTX2 array texture, a layer per map in the order of `maps`, and every other field as JSON under
// `KEY` in its key/value data. Its `base` and `emissive` layers hold sRGB colour.

const KEY = "drawcall.impostor";

/**
 * Serializes a baked `impostor` as a KTX2 array texture, a layer per map in `maps` order, its other fields JSON
 * metadata under "drawcall.impostor". A page samples one format (see `BlockFormat`),
 * so store a file per format to serve every page.
 */
export async function encodeImpostorAsync(impostor: Impostor, renderer: Renderer, format: BlockFormat): Promise<Uint8Array> {
  return writeKtx2(await impostorFile(impostor, renderer, format));
}

/** Parses a file written by `encodeImpostorAsync`; its maps' blocks are drawn as they are. */
export async function decodeImpostorAsync(bytes: Uint8Array): Promise<Impostor> {
  return readImpostorFile(await readKtx2(bytes, fail));
}

/** A baked `impostor`'s maps as blocks of `format`, encoded on `renderer`'s device, its other fields as metadata. */
export async function impostorFile(impostor: Impostor, renderer: Renderer, format: BlockFormat): Promise<Ktx2File> {
  validateImpostor(impostor);
  const { layers, size, ...meta } = impostor;
  if (layers.some((layer) => layer.format !== RGBAFormat)) throw new Error("@drawcall/lod: encode a baked impostor; this one holds compressed blocks");
  const encoded = await Promise.all(layers.map((layer) => encodeBlocks(renderer, format, layer.mipmaps, size)));
  return { format, size, layers: encoded, metadata: { [KEY]: meta } };
}

/** The impostor `file` holds, as `impostorFile` made it. */
export function readImpostorFile({ format, size, layers, metadata }: Ktx2File): Impostor {
  const meta = metadata[KEY];
  if (typeof meta !== "object" || meta === null) fail(`missing "${KEY}" metadata`);
  const impostor: unknown = { ...meta, size, layers: layers.map((mipmaps) => ({ format: threeFormat(format), mipmaps })) };
  validateImpostor(impostor);
  return impostor;
}

function fail(why: string, cause?: unknown): never {
  throw new Error(`Invalid impostor file: ${why}`, { cause });
}
