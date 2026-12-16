import { linearToSrgb } from "../mips.js";

// A baked level's glow, the light the source has of its own, as glTF stores emissive light: an 8-bit sRGB map scaled
// by an intensity, its brightest channel's light. sRGB's steps grow with brightness, so a dim wall beside a lamp keeps
// its light, if in coarser steps than the lamp's.

/** The glow `light`, linear RGBA floats per texel, as RGBA8 sRGB texels and the intensity that scales them; null when nothing glows. */
export function glowTexels(light: Float32Array): { texels: Uint8ClampedArray; intensity: number } | null {
  let intensity = 0;
  for (let i = 0; i < light.length; i++) if (i % 4 !== 3) intensity = Math.max(intensity, light[i] ?? 0);
  if (intensity === 0) return null;
  const texels = new Uint8ClampedArray(light.length);
  for (let i = 0; i < light.length; i++) texels[i] = i % 4 === 3 ? 255 : linearToSrgb((light[i] ?? 0) / intensity) * 255;
  return { texels, intensity };
}
