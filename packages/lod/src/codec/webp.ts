import { inNode } from "../node-process.js";
import type { Mip } from "../mips.js";

// Maps as WebP: libwebp's encoder as WebAssembly, alike in Node and browsers, and the browser's decoder.

/**
 * The quality maps are stored at: about 44 dB on colour maps and under 2° on normals, at a sixth of BC7's bytes. Its
 * chroma is subsampled, as WebP's lossy mode always is, so the channels of a packed map such as ORM blur into each
 * other at texel scale.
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
export function decodeWebP(bytes: Uint8Array): Promise<ImageBitmap> {
  const own = bytes.buffer instanceof ArrayBuffer ? new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength) : bytes.slice();
  return createImageBitmap(new Blob([own], { type: "image/webp" }), { premultiplyAlpha: "none", colorSpaceConversion: "none" });
}
