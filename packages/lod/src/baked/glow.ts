import { DataTexture, LinearFilter, LinearMipmapLinearFilter, NoColorSpace, RGBFormat, UnsignedInt5999Type } from "three/webgpu";

// A baked level's glow, the light the source has of its own, in high dynamic range: RGB9E5 texels, a shared exponent and three 9-bit mantissas, which keep 1/512
// of the brightest channel at any brightness, the light of a lamp shade and of the dim wall beside it alike.

/** The largest value RGB9E5 holds. */
const MAX = (511 / 512) * 2 ** 16;

/** `r`, `g` and `b`, linear, as one RGB9E5 texel. */
function rgb9e5(r: number, g: number, b: number): number {
  const [x, y, z] = [r, g, b].map((v) => Math.min(Math.max(v, 0), MAX)) as [number, number, number];
  const brightest = Math.max(x, y, z);
  let exponent = Math.max(-16, Math.floor(Math.log2(brightest))) + 16;
  let unit = 2 ** (exponent - 24);
  if (Math.floor(brightest / unit + 0.5) === 512) unit = 2 ** (++exponent - 24);
  const m = (v: number) => Math.floor(v / unit + 0.5);
  return (m(x) | (m(y) << 9) | (m(z) << 18) | (exponent << 27)) >>> 0;
}

/**
 * The glow `light`, linear RGBA floats per texel of a `size` square, row 0 at v = 0, as an RGB9E5 texture with
 * its mips down to 1×1, each the mean of four texels of the one before.
 */
export function glowTexture(light: Float32Array, size: number): DataTexture {
  const mips: { data: Uint32Array; width: number; height: number }[] = [];
  let level = light;
  for (let side = size; ; side >>= 1) {
    mips.push({
      data: Uint32Array.from({ length: side * side }, (_, t) => rgb9e5(level[t * 4] ?? 0, level[t * 4 + 1] ?? 0, level[t * 4 + 2] ?? 0)),
      width: side,
      height: side,
    });
    if (side === 1) break;
    const half = side >> 1;
    const next = new Float32Array(half * half * 4);
    for (let y = 0; y < half; y++)
      for (let x = 0; x < half; x++)
        for (let c = 0; c < 3; c++) {
          const at = (dx: number, dy: number) => level[(Math.min(2 * y + dy, side - 1) * side + Math.min(2 * x + dx, side - 1)) * 4 + c] ?? 0;
          next[(y * half + x) * 4 + c] = (at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1)) / 4;
        }
    level = next;
  }
  const [base] = mips;
  if (!base) throw new Error("bakeMesh: a glow has no texels");
  const texture = new DataTexture(base.data, size, size, RGBFormat, UnsignedInt5999Type);
  texture.mipmaps = mips;
  texture.generateMipmaps = false;
  texture.colorSpace = NoColorSpace;
  texture.minFilter = LinearMipmapLinearFilter;
  texture.magFilter = LinearFilter;
  texture.anisotropy = 4;
  texture.needsUpdate = true;
  return texture;
}
