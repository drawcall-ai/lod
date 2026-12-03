import { CacheEntry, type CacheEntryOptions, type Value } from "@drawcall/cache";
import type { BlockFormat } from "../blocks/index.js";
import type { Derived } from "./level.js";
import { derived, inferredImpostor, type Ladder } from "./request.js";

// What a level is stored under.

/**
 * What builds and lays out a stored level, and so what identifies it beside its request: bump it with any change to
 * the bytes a level or shape entry holds.
 */
const version = "lod-level@32";

/**
 * The entry of derived level `of` of `ladder` with its maps in `format`, or of its shape, keyed by the request alone. An
 * impostor is stored once per block format; a mesh level, whose maps are images, once. A shape holds the `texelPixels`
 * of the impostors without `maxPixels`, so their requests key it too.
 */
export function entryOf(
  ladder: Ladder,
  of: number | "shape",
  { basePath, root }: Pick<CacheEntryOptions, "basePath" | "root">,
  format: BlockFormat | null = null,
): CacheEntry {
  const level = of === "shape" ? { type: of, impostors: ladder.levels.filter(inferredImpostor).map(parameters) } : parameters(derived(ladder.levels, of));
  const value = { url: ladder.key, ...(ladder.source && { source: ladder.source }), level, ...(format && { format }) };
  return new CacheEntry({ basePath, root, version, dependencies: { level: { value } } });
}

/**
 * What derives a level's content, by its role rather than its ladder position, so adding or removing another level
 * keeps this one's entry. Impostor draw options apply at decode, so changing one reuses it; `maxPixels` sizes an
 * impostor's bake and a mesh level's maps.
 */
function parameters(level: Derived): Value {
  switch (level.type) {
    case "simplify":
      return { type: level.type, ratio: level.ratio ?? null, maxPixels: mapHeight(level.maxPixels), dropNodes: level.dropNodes ?? false };
    case "baked":
      return {
        type: level.type,
        ratio: level.ratio ?? null,
        maxPixels: mapHeight(level.maxPixels),
        textureSize: level.textureSize ?? null,
        low: level.low ?? null,
        interior: level.interior ?? null,
      };
    case "impostor":
      return {
        type: level.type,
        // The impostor reads its textures for this height, at every mip.
        maxPixels: level.maxPixels ?? null,
        layout: level.layout ?? null,
        frames: level.frames ?? null,
        resolution: level.resolution ?? null,
        emissive: level.emissive ?? null,
        supersample: level.supersample ?? null,
      };
  }
}

/** The height a mesh level's maps are stored for: null for any height, with or without `maxPixels: Infinity`. */
const mapHeight = (maxPixels: number | undefined): number | null => (maxPixels !== undefined && Number.isFinite(maxPixels) ? maxPixels : null);
