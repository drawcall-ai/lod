import { DataTexture, LinearFilter, LinearMipmapLinearFilter, SRGBColorSpace } from "three/webgpu";

/** A `size`² sRGB map of a colour gradient, its alpha 0 left of `cut` with its colour kept. */
export function gradient(size: number, cut = 0): DataTexture {
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) data.set([(x * 255) / size, (y * 255) / size, 128, x < cut ? 0 : 255], (y * size + x) * 4);
  const map = new DataTexture(data, size, size);
  map.colorSpace = SRGBColorSpace;
  map.minFilter = LinearMipmapLinearFilter;
  map.magFilter = LinearFilter;
  map.generateMipmaps = true;
  map.needsUpdate = true;
  return map;
}

/** The peak signal-to-noise ratio (dB) of `pixels` against `reference`. */
export function psnr(pixels: ArrayLike<number>, reference: ArrayLike<number>): number {
  let squared = 0;
  for (let i = 0; i < pixels.length; i++) squared += ((pixels[i] ?? 0) - (reference[i] ?? 0)) ** 2;
  return 10 * Math.log10((255 ** 2 * pixels.length) / squared);
}
