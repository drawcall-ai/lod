import { expect, it } from "vitest";
import { glowTexels } from "../../src/baked/glow.js";
import { srgbToLinear } from "../../src/mips.js";

it("keeps glow a thousand times dimmer than the brightest beside it, within a tenth of its light", () => {
  const light = new Float32Array([1000, 500, 100, 1, 2, 1, 1, 1]);
  const glow = glowTexels(light);
  expect(glow?.intensity).toBe(1000);
  for (let i = 0; i < light.length; i++) {
    if (i % 4 === 3) continue;
    const kept = srgbToLinear((glow?.texels[i] ?? NaN) / 255) * 1000;
    expect(Math.abs(kept - (light[i] ?? 0))).toBeLessThanOrEqual((light[i] ?? 0) * 0.1 + 1e-3);
  }
  expect(glowTexels(new Float32Array([0, 0, 0, 1]))).toBeNull();
});
