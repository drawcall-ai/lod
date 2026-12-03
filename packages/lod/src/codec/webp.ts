import { inNode } from "../node-process.js";
import type { Mip } from "../mips.js";

// Maps as WebP: libwebp's encoder as WebAssembly, alike in Node and browsers, and createImageBitmap's decoder.

/**
 * The quality maps are stored at: about 44 dB on colour maps and under 2° on tangent-space normals, at a sixth of BC7's
 * bytes. Its chroma is subsampled, as WebP's lossy mode always is, so the channels of a packed map such as ORM blur into
 * each other at texel scale.
 *
 * An impostor's atlases use it too: their object-space normals on foliage, which turn from texel to texel, come out
 * further off than BC7 would leave them, yet lit they render close to blocks of the exact atlases, and lossless normals
 * would take more bytes than BC7.
 */
const QUALITY = 90;

let encoder: Promise<(image: ImageData) => Promise<ArrayBuffer>> | undefined;

/**
 * `image` as a lossy WebP of `QUALITY`, its alpha lossless, keeping the colour of transparent texels, which filtering
 * blends into the edges of cut-outs.
 */
export async function encodeWebP({ data, width, height }: Mip): Promise<Uint8Array> {
  encoder ??= (async () => {
    const { default: encode, init } = await import("@jsquash/webp/encode.js");
    // Node fetches no file: URL, where the encoder finds its WebAssembly by default.
    if (inNode) {
      const { readFile } = process.getBuiltinModule("node:fs/promises");
      await init(await WebAssembly.compile(await readFile(new URL(import.meta.resolve("@jsquash/webp/codec/enc/webp_enc_simd.wasm")))));
    }
    return (image) => encode(image, { quality: QUALITY, exact: 1 });
  })();
  const encode = await encoder;
  const own = data.buffer instanceof ArrayBuffer ? new Uint8ClampedArray(data.buffer, data.byteOffset, data.byteLength) : data.slice();
  return new Uint8Array(await encode({ data: own, width, height, colorSpace: "srgb" }));
}

/** The size of the WebP image `bytes` holds, read from its header; undefined unless it is one. */
export function webpSize(bytes: Uint8Array): { width: number; height: number } | undefined {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const tag = (at: number) => String.fromCharCode(...bytes.subarray(at, at + 4));
  if (bytes.length >= 30 && tag(0) === "RIFF" && tag(8) === "WEBP") {
    const u24 = (at: number) => view.getUint16(at, true) + ((bytes[at + 2] ?? 0) << 16);
    // The canvas of an extended image, the frame of a lossy one, the packed 14-bit sizes of a lossless one.
    if (tag(12) === "VP8X") return { width: u24(24) + 1, height: u24(27) + 1 };
    if (tag(12) === "VP8 ") return { width: view.getUint16(26, true) & 0x3fff, height: view.getUint16(28, true) & 0x3fff };
    if (tag(12) === "VP8L") {
      const bits = view.getUint32(21, true);
      return { width: (bits & 0x3fff) + 1, height: ((bits >>> 14) & 0x3fff) + 1 };
    }
  }
  return undefined;
}

/**
 * The images of `chain`, in order: the texels `encodeWebP` stored, as they are, straight alpha and no colour conversion.
 * If one does not decode, the rest are closed, which is all that holds their memory until collected.
 */
export async function decodeWebPs(chain: readonly Uint8Array[]): Promise<ImageBitmap[]> {
  if (typeof createImageBitmap === "undefined")
    throw new Error("@drawcall/lod: decoding stored maps needs createImageBitmap, a browser's or @drawcall/webgpu's");
  const settled = await Promise.allSettled(chain.map(decodeWebP));
  const images = settled.flatMap((result) => (result.status === "fulfilled" ? [result.value] : []));
  const failed = settled.find((result) => result.status === "rejected");
  if (!failed) return images;
  for (const image of images) image.close();
  throw new Error("@drawcall/lod: a stored map's image does not decode", { cause: failed.reason });
}

function decodeWebP(bytes: Uint8Array): Promise<ImageBitmap> {
  const own = bytes.buffer instanceof ArrayBuffer ? new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength) : bytes.slice();
  return createImageBitmap(new Blob([own], { type: "image/webp" }), { premultiplyAlpha: "none", colorSpaceConversion: "none" });
}
