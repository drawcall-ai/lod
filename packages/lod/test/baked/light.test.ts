import { describe, expect, it } from "vitest";
import { lightTexture } from "../../src/baked/light.js";

/** The linear RGB of an RGB9E5 texel. */
const decode = (texel: number) => [0, 9, 18].map((shift) => ((texel >>> shift) & 511) * 2 ** ((texel >>> 27) - 24));

describe("lightTexture", () => {
  it("keeps light a thousand times dimmer than the brightest beside it, and mips by the mean", () => {
    const light = new Float32Array([1000, 500, 100, 1, 0.5, 0.25, 0.125, 1, 0, 0, 0, 1, 2, 0, 0, 1]);
    const mips: unknown[] = lightTexture(light, 2).mipmaps;
    const [base, top] = mips.map((mip) => {
      const data: unknown = Reflect.get(Object(mip), "data");
      if (!(data instanceof Uint32Array)) throw new Error("expected RGB9E5 texels");
      return [...data].map(decode);
    });
    // Each channel within half a step of its texel's shared exponent, 1/512 of its brightest channel.
    for (let t = 0; t < 4; t++) {
      const brightest = Math.max(...light.subarray(t * 4, t * 4 + 3));
      for (let c = 0; c < 3; c++) expect(Math.abs((base?.[t]?.[c] ?? NaN) - (light[t * 4 + c] ?? 0))).toBeLessThanOrEqual(brightest / 512);
    }
    expect(top?.[0]?.[0]).toBeCloseTo((1000 + 0.5 + 0 + 2) / 4, 0);
  });
});
