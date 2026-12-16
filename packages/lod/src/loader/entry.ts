import type { Value } from "@drawcall/cache";
import { REVISION } from "three/webgpu";
import { BLOCK_FORMATS, type BlockFormat } from "../blocks/index.js";
import type { Derived } from "./level.js";
import type { Ladder } from "./request.js";

// Draw options and empty-level thresholds do not affect the stored geometry.
export function ladderInputs({ key, source, levels }: Ladder) {
  let count = levels.length;
  while (count && levels[count - 1]?.type === "empty") count--;
  return {
    url: key,
    source: source ?? null,
    three: REVISION,
    levels: levels.slice(0, count).map((level) => (level.type === "empty" ? null : parameters(level))),
  };
}

export const formats = (level: Derived): readonly (BlockFormat | null)[] => (level.type === "impostor" ? BLOCK_FORMATS : [null]);
/** The output a level stores at ladder position `index`: an impostor as a KTX2 file per block format, a baked level as a GLB, a simplified one as a mesh file. */
export function filename(index: number, { type }: Derived, format: BlockFormat | null): string {
  if (type === "impostor") {
    if (!format) throw new Error("CachedLodLoader: an impostor level's file needs a block format");
    return `level-${index}-${format}.ktx2`;
  }
  return type === "baked" ? `level-${index}.glb` : `level-${index}.bin`;
}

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
