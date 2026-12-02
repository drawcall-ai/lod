import type { Impostor } from "../../src/impostor/impostor.js";

/** A made-up impostor of blank atlases: what a test places, draws or refuses without baking one. */
export const blank = (): Impostor => ({
  version: 5,
  layout: "full",
  frames: 4,
  size: 16,
  box: [-1, 0, -1, 1, 2, 1],
  halfSize: 1.5,
  maps: ["base", "normalDepth", "orm"],
  layers: [0, 1, 2].map(() => [16, 8, 4].map((size) => new Uint8Array(size * size * 4))),
});
