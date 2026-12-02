import { inNode } from "../node-process.js";
import type { Mip } from "../mips.js";

// Maps as WebP: libwebp's encoder as WebAssembly, alike in Node and browsers, and createImageBitmap's decoder.

/**
 * The quality maps are stored at: about 44 dB on colour maps and under 2° on tangent-space normals, at a sixth of BC7's
 * bytes. Its chroma is subsampled, as WebP's lossy mode always is, so the channels of a packed map such as ORM blur into
 * each other at texel scale.
 *
 * An impostor's object-space normals on foliage are off by about 14° a texel on average, BC7's by 6°, and its atlases
 * take four fifths of BC7's bytes. Lit and drawn from the blocks a Lod encodes, an impostor still renders within about
 * 1 dB, 2 dB lower on an atlas already at 49 dB, of one drawn from blocks of its exact atlases; lossless normals would cost more bytes than BC7.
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

/** The texels `encodeWebP` stored, as they are: straight alpha, no colour conversion. */
export async function decodeWebP(bytes: Uint8Array): Promise<ImageBitmap> {
  if (typeof createImageBitmap === "undefined")
    throw new Error("@drawcall/lod: decoding stored maps needs createImageBitmap, a browser's or @drawcall/webgpu's while one of its canvases is open");
  const own = bytes.buffer instanceof ArrayBuffer ? new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength) : bytes.slice();
  return createImageBitmap(new Blob([own], { type: "image/webp" }), { premultiplyAlpha: "none", colorSpaceConversion: "none" });
}

/**
 * `use` of the images of `chains` (see `decodeWebP`), each chain's in order. A failed decode, or a failing `use`, closes
 * every image decoded, which is all that holds their memory until collected.
 */
export async function withDecodedWebPs<T>(chains: readonly (readonly Uint8Array[])[], use: (images: ImageBitmap[][]) => T): Promise<T> {
  const settled = await Promise.all(chains.map((chain) => Promise.allSettled(chain.map(decodeWebP))));
  try {
    return use(settled.map((chain) => chain.map((result) => (result.status === "fulfilled" ? result.value : throwReason(result.reason)))));
  } catch (error) {
    for (const chain of settled) for (const result of chain) if (result.status === "fulfilled") result.value.close();
    throw error;
  }
}

function throwReason(reason: unknown): never {
  throw reason;
}
