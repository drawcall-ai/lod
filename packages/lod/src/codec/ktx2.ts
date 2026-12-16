import {
  KHR_DF_FLAG_ALPHA_STRAIGHT,
  KHR_DF_KHR_DESCRIPTORTYPE_BASICFORMAT,
  KHR_DF_MODEL_ASTC,
  KHR_DF_PRIMARIES_BT709,
  KHR_DF_TRANSFER_LINEAR,
  KHR_DF_VENDORID_KHRONOS,
  KHR_DF_VERSION,
  KHR_SUPERCOMPRESSION_ZLIB,
  VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
  VK_FORMAT_BC7_UNORM_BLOCK,
  createDefaultContainer,
  read,
  write,
  type KTX2DataFormatDescriptorBasicFormat,
  type VKFormat,
} from "ktx-parse";
import { at } from "../at.js";
import { own, piped } from "../bytes.js";
import { BLOCK_FORMATS, blockBytes, type BlockFormat } from "../blocks/index.js";

// Maps of GPU blocks as KTX2 array textures, a layer per map, each level zlib-compressed, the KTX2 supercompression
// browsers inflate natively, whose checksum fails a corrupt level instead of decoding it.
//
// Block layers are stored as UNORM whatever colour space their texels are in: they are drawn as the bytes they are, and
// the file's user says which layers hold sRGB colour.

/** What `writeKtx2` stores. */
export interface Ktx2File {
  format: BlockFormat;
  /** The edge of level 0; level `m` is `size >> m` square. */
  size: number;
  /** Each layer's levels, level 0 first, every layer with as many. */
  layers: Uint8Array[][];
  /** JSON values by key, stored in the file's key/value data. */
  metadata: Record<string, unknown>;
}

/** `KHR_DF_MODEL_BC7`, which ktx-parse leaves out. */
const KHR_DF_MODEL_BC7 = 134;

const VK_FORMATS: Record<BlockFormat, VKFormat> = { bc7: VK_FORMAT_BC7_UNORM_BLOCK, astc: VK_FORMAT_ASTC_4x4_UNORM_BLOCK };

/** The data format descriptor of `format`, as Khronos' dfdutils writes it: its 128-bit block, one sample of its only channel. */
function descriptor(format: BlockFormat): KTX2DataFormatDescriptorBasicFormat {
  return {
    vendorId: KHR_DF_VENDORID_KHRONOS,
    descriptorType: KHR_DF_KHR_DESCRIPTORTYPE_BASICFORMAT,
    versionNumber: KHR_DF_VERSION,
    colorModel: format === "bc7" ? KHR_DF_MODEL_BC7 : KHR_DF_MODEL_ASTC,
    colorPrimaries: KHR_DF_PRIMARIES_BT709,
    transferFunction: KHR_DF_TRANSFER_LINEAR,
    flags: KHR_DF_FLAG_ALPHA_STRAIGHT,
    texelBlockDimension: [3, 3, 0, 0],
    bytesPlane: [16, 0, 0, 0, 0, 0, 0, 0],
    samples: [{ bitOffset: 0, bitLength: 127, channelType: 0, samplePosition: [0, 0, 0, 0], sampleLower: 0, sampleUpper: 0xffffffff }],
  };
}

/** `file` as a KTX2 file. */
export async function writeKtx2({ format, size, layers, metadata }: Ktx2File): Promise<Uint8Array> {
  const count = layers[0]?.length ?? 0;
  if (!count || layers.some((layer) => layer.length !== count)) throw new Error("writeKtx2: every layer needs the same levels, at least one");
  const container = createDefaultContainer();
  container.vkFormat = VK_FORMATS[format];
  container.typeSize = 1;
  container.pixelWidth = size;
  container.pixelHeight = size;
  container.layerCount = layers.length;
  container.levelCount = count;
  container.supercompressionScheme = KHR_SUPERCOMPRESSION_ZLIB;
  container.dataFormatDescriptor = [descriptor(format)];
  container.keyValue = Object.fromEntries(Object.entries(metadata).map(([key, value]) => [key, JSON.stringify(value)]));
  container.levels = await Promise.all(
    Array.from({ length: count }, async (_, m) => {
      const level = new Blob(layers.map((layer) => own(at(layer, m))));
      return { levelData: await piped(level, new CompressionStream("deflate")), uncompressedByteLength: level.size };
    }),
  );
  return write(container);
}

/** What `writeKtx2` stored; `fail` reports why `bytes` is not such a file. */
export async function readKtx2(bytes: Uint8Array, fail: (why: string, cause?: unknown) => never): Promise<Ktx2File> {
  let container;
  try {
    container = read(bytes);
  } catch (error) {
    fail("not a KTX2 file", error);
  }
  const { vkFormat, pixelWidth: size, pixelHeight, layerCount, levelCount, supercompressionScheme, levels } = container;
  const format = BLOCK_FORMATS.find((name) => VK_FORMATS[name] === vkFormat) ?? fail("unsupported vkFormat");
  if (supercompressionScheme !== KHR_SUPERCOMPRESSION_ZLIB) fail("levels are not zlib-compressed");
  if (!size || pixelHeight !== size || !layerCount || !levelCount) fail("not a square array texture");
  const end = bytes.byteOffset + bytes.byteLength;
  const layers: Uint8Array[][] = Array.from({ length: layerCount }, () => []);
  for (const [m, { levelData }] of levels.entries()) {
    if (levelData.byteOffset + levelData.byteLength > end) fail("corrupt or truncated");
    let level: Uint8Array;
    try {
      level = await piped(new Blob([levelData]), new DecompressionStream("deflate"));
    } catch (error) {
      fail("corrupt or truncated", error);
    }
    const layerBytes = blockBytes(Math.max(1, size >> m));
    if (level.byteLength !== layerBytes * layerCount) fail(`level ${m} has the wrong length`);
    layers.forEach((layer, i) => layer.push(level.subarray(i * layerBytes, (i + 1) * layerBytes)));
  }
  const metadata: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(container.keyValue)) {
    if (/^ktx/i.test(key) || typeof value === "string") continue;
    try {
      // Written as a string, which ends in NUL.
      metadata[key] = JSON.parse(new TextDecoder().decode(value.subarray(0, value.at(-1) === 0 ? -1 : undefined)));
    } catch (error) {
      fail(`metadata "${key}" is not JSON`, error);
    }
  }
  return { format, size, layers, metadata };
}
