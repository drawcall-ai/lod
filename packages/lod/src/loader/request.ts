import type { LoadingManager, Object3D } from "three/webgpu";
import type { CachedLodLoader } from "./index.js";
import type { ImpostorMeshOptions } from "../impostor/mesh/index.js";
import type { BakeImpostorOptions } from "../impostor/bake/index.js";
import type { SimplifyOptions } from "../simplify/index.js";
import type { Derived } from "./level.js";
import { loaderPathURL } from "./url.js";

// What a CachedLodLoader is asked for, normalised.

/**
 * Levels derived from the source, finest first. In browsers each derived level is built when it loads and the cache
 * lacks it; in Node every level is built with the ladder. A level without `maxPixels` gets the default
 * `LodLevel.maxPixels` describes; an impostor's is `texelPixels` of its bake when Node described the ladder, which
 * bakes it first, else `framePixels` of its resolution. An impostor's `maxPixels` also sizes its bake, and a simplified
 * or baked level's the maps it stores with its own materials: those keep the texels it shows up to that height, without
 * it all of them. `maxPixels: Infinity` on the first level, unless it is an impostor, draws it at any height in place
 * of the source; no stored level fetches the source.
 */
export type LodLevelRequest =
  | ({
      type: "simplify";
      maxPixels?: number;
      /** Store the source's node materials without their nodes, which `onLevel` adds back (see `EncodeMeshOptions`). */
      dropNodes?: boolean;
    } & SimplifyOptions)
  | ({
      type: "baked";
      maxPixels?: number;
      textureSize?: number;
      /**
       * Rooms for window baking: an asset URL relative to the source, whose scene's children are the rooms, or an
       * inline function that returns the rooms.
       */
      interior?: string | LodInterior;
    } & (
      | {
          /** Authored low shell to bake onto: an asset URL relative to the source, or an inline function. */
          low: string | LodLow;
          ratio?: never;
        }
      | { low?: never; ratio?: number }
    ))
  | ({ type: "impostor"; draw?: ImpostorMeshOptions } & BakeImpostorOptions)
  | { type: "empty"; maxPixels: number };

/** An impostor whose fitted atlas supplies the missing threshold. */
export function inferredImpostor(level: LodLevelRequest): level is Extract<LodLevelRequest, { type: "impostor" }> {
  return level.type === "impostor" && level.maxPixels === undefined;
}

/** What an inline function of a request is called with. */
export interface LodContext {
  loader: CachedLodLoader;
  manager: LoadingManager;
}

/**
 * What an inline low shell or interior is called with: also the source the level is built from, to leave as it is, as
 * Node builds every level from one source.
 */
export interface LodLevelContext extends LodContext {
  source: Object3D;
}

/**
 * Make a fresh source each time the ladder needs one, with its own materials, maps and images: the loader disposes it,
 * and closes the images of its maps it draws as GPU blocks.
 */
export type LodSource = (context: LodContext) => Object3D | Promise<Object3D>;

/** Make the low shell of a baked level, fresh as a source is: the loader disposes it. */
export type LodLow = (context: LodLevelContext) => Object3D | Promise<Object3D>;

/**
 * Make the rooms of a baked level's interior, one object per room: parts of `source`, such as
 * `({ source }) => source.children.slice(1)`, or fresh as a source is, which the loader then disposes.
 */
export type LodInterior = (context: LodLevelContext) => readonly Object3D[] | Promise<readonly Object3D[]>;

/**
 * A .glb, .gltf or .glts asset URL, or an inline function that builds the model, and the levels derived from it. The
 * source level loads or builds the source on demand; with no levels, the source is the whole ladder.
 */
export type LodRequest = ({ url: string; source?: never } | { source: LodSource; url?: never }) & { levels: readonly LodLevelRequest[] };

/** A normalized request. */
export type Ladder = ReturnType<typeof normalize>;

/**
 * `request` with its source URL resolved against `path`, which loads it, and `publicPath` of that, which its levels are
 * stored under. An inline source stands for a source in the loader's directory, or the page's without a path. A baked
 * level's low and interior URLs stay relative to the source.
 */
export function normalize(request: LodRequest, path: string, publicPath: (url: string) => string) {
  const url = request.source ? path || "./" : loaderPathURL(request.url, path);
  // A copy of each level's fields, which the caller may replace; levels may hold functions, which cannot be cloned.
  const levels = request.levels.map((level) => ({ ...level }));
  levels.forEach((level, position) => {
    if (level.maxPixels !== Infinity) return;
    if (position > 0) throw new Error(`CachedLodLoader: only the first level can have maxPixels Infinity, not level ${position + 1}`);
    if (level.type === "impostor") throw new Error("CachedLodLoader: an impostor's maxPixels sizes its bake, so it cannot be Infinity");
  });
  return { url, key: publicPath(url), source: request.source, levels };
}

/** The request of ladder level `index`, which must be a derived level. */
export function derived(levels: readonly LodLevelRequest[], index: number): Derived {
  const level = levels[index - 1];
  if (!level || level.type === "empty") throw new Error(`CachedLodLoader: level ${index} is not derived`);
  return level;
}
