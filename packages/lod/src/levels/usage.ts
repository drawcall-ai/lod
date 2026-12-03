import { at } from "../at.js";
import { has } from "./draw.js";

// When a Lod's levels were last in use, which decides when one unloads.

/** How long a level no camera draws or needs stays loaded by default (see `Lod.unloadAfter`). */
const UNLOAD_AFTER_MS = 5000;

/**
 * When each level of a Lod was last in use: a camera needed it, or drew it as a stand-in, or a shadow map cast with
 * it.
 */
export class LevelUsage {
  /** See `Lod.unloadAfter`. */
  unloadAfter = UNLOAD_AFTER_MS;
  private readonly usedAt: number[];

  constructor(count: number) {
    this.usedAt = Array.from({ length: count }, () => performance.now());
  }

  /** The levels of `bits` are in use in an update just now. */
  use(bits: number): void {
    const now = performance.now();
    this.usedAt.forEach((_, level) => {
      if (has(bits, level)) this.usedAt[level] = now;
    });
  }

  /** Whether level `level` has been out of use for `unloadAfter` ms. */
  unused(level: number): boolean {
    return performance.now() - at(this.usedAt, level) >= this.unloadAfter;
  }
}
