import { Color, type Box3, type Object3D } from "three/webgpu";
import type { d } from "typegpu";
import { at } from "../at.js";
import { levelBox } from "./bounds.js";
import { texelPixels } from "../impostor/impostor.js";
import { isImpostorMesh } from "../three.js";
import { FADE, MAX_LEVELS, drawLevels, type DrawLevels } from "./draw.js";
import { LevelHeights } from "./load.js";

// The levels of a Lod: what one is, the checks a list of them passes, and their default thresholds.

/**
 * One level of a Lod: an object given, or one `load` makes when a camera needs it, which `box` bounds meanwhile.
 * `lod.levels` holds the same shape, with `object` the Lod's own copy while the level is loaded: the template its level
 * meshes are made from, never in the scene.
 *
 * Objects you give, and those a load without an `unload` makes, are yours to dispose, as a three Mesh never disposes
 * its geometry or material; a Lod frees only what it made of them, and gives each object a load made back to `unload`
 * once it no longer draws it. CachedLodLoader frees its own (see `CachedLodLoader.loadAsync`).
 */
export interface LodLevel {
  /** The level's object: yours to dispose. */
  object?: Object3D;
  /**
   * Makes the level's object, yours to dispose. A Lod runs it once while the level stays loaded, and again after it
   * gave the object back to `unload`. A load shared across several Lods runs in each: to share one object, memoize it, or,
   * with an `unload`, count its loads and unloads and make it anew once all were unloaded.
   */
  load?: () => Promise<Object3D>;
  /**
   * Is given back an object `load` made by whoever ran the load: a Lod once it no longer draws it, as it unloads the
   * level (see `Lod.unloadAfter`) or is disposed, or a bake once its copy is disposed. The GPU buffers a Lod drew the
   * object's geometries with go only once those geometries are disposed.
   */
  unload?: (object: Object3D) => void;
  /** A deferred level's bounds in the Lod's space; empty for a level that draws nothing. */
  box?: Box3;
  /**
   * Largest on-screen height, in CSS pixels × Lod.quality, at which this level draws: Infinity for level 0, the finest;
   * every later one at most (1 - Lod.fade) of its finer neighbour's, which leaves room for the fades. A level without
   * one gets the height its impostor is sharp to (see `texelPixels`), else half its finer neighbour's (512 for level 1),
   * raised to leave room for the fades. Level 1 at Infinity never draws level 0, and the level after it defaults to 512.
   */
  maxPixels?: number;
  /**
   * Holds what the level's object comes from while a Lod draws it: every Lod made from the level, a copy or clone
   * included, calls each distinct `hold` once as it is made, and the release it answers once it is disposed; so does a
   * bake (`bakeImpostor`, `bakeMesh`) for the level 0 it loads, until it is done.
   */
  hold?: () => () => void;
}

/** A level with its threshold, as `lod.levels` holds it. */
export type ThresholdedLevel = LodLevel & { maxPixels: number };

/** Throws unless `levels` can be drawn: each given or deferred with a finite box, and thresholds as `LodLevel` says. */
export function checkLevels(levels: readonly ThresholdedLevel[], who: string): void {
  if (levels.length > MAX_LEVELS) throw new Error(`${who}: ${levels.length} levels, but at most ${MAX_LEVELS}`);
  levels.forEach(({ object, load, box }, i) => {
    if (!object && !load) throw new Error(`${who}: level ${i} has neither an object nor a load`);
    if (!object && !box) throw new Error(`${who}: deferred level ${i} needs a box`);
    if (box && !box.isEmpty() && ![...box.min.toArray(), ...box.max.toArray()].every(Number.isFinite))
      throw new Error(`${who}: level ${i}'s box must be finite`);
  });
  checkThresholds(
    levels.map(({ maxPixels }) => maxPixels),
    who,
  );
}

/** Throws unless `thresholds` are maxPixels as `LodLevel` says. */
function checkThresholds(thresholds: readonly number[], who: string): void {
  thresholds.forEach((maxPixels, i) => {
    if (i === 0 && maxPixels !== Infinity) throw new Error(`${who}: level 0 needs maxPixels Infinity, got ${maxPixels}`);
    if (!(maxPixels > 0)) throw new Error(`${who}: maxPixels must be > 0, got ${maxPixels}`);
    const finer = thresholds[i - 1];
    if (finer !== undefined && maxPixels > finer * (1 - FADE))
      throw new Error(
        `${who}: level ${i} has maxPixels ${maxPixels}, but at most ${finer * (1 - FADE)} (${1 - FADE} × level ${i - 1}'s ${finer}) leaves room for the fades`,
      );
  });
}

/**
 * `inputs` as `lod.levels` holds them: each object cloned, each threshold given or defaulted (see `LodLevel.maxPixels`).
 * Throws unless they can be drawn.
 */
export function levelsFrom(inputs: readonly LodLevel[], who: string): ThresholdedLevel[] {
  const thresholds = resolveThresholds(
    inputs.map(({ object, maxPixels }) => ({ maxPixels, texels: object && isImpostorMesh(object) ? texelPixels(object.impostor) : undefined })),
    who,
  );
  const levels = inputs.map((input, i) => ({ ...input, object: input.object?.clone(), maxPixels: at(thresholds, i) }));
  checkLevels(levels, who);
  return levels;
}

/** The bits of the levels that draw nothing: an empty object or box. */
export function emptyLevels(levels: readonly LodLevel[]): number {
  return levels.reduce((bits, level, i) => (levelBox(level).isEmpty() ? bits | (1 << i) : bits), 0);
}

/** Debug tints by level index, see `Lod.debug`. */
const TINTS = [0xff6060, 0x60ff60, 0x6080ff, 0xffd040, 0xff60ff, 0x60ffff].map((hex) => new Color(hex));
const WHITE = new Color(1, 1, 1);

/** Level `index`'s debug tint, or white. */
export const tintOf = (index: number, debug: boolean): Color => (debug ? at(TINTS, index % TINTS.length) : WHITE);

/** A level to find a threshold for: its own maxPixels, else the height its impostor is sharp to, if it is one. */
interface Unresolved {
  maxPixels?: number;
  texels?: number;
}

/**
 * Thresholds for `levels`: each level's own maxPixels, else its impostor's texels' height, else half the previous one
 * (512 for level 1), raised where needed to leave room for the fades. Throws if the result does not (see `checkLevels`).
 */
export function resolveThresholds(levels: readonly Unresolved[], who: string): number[] {
  let finer = 1024;
  const defaults = levels.map(({ maxPixels, texels }, index) => {
    if (index === 0) return Infinity;
    // A finer level drawn at any height leaves the default as it is after the source.
    finer = maxPixels ?? texels ?? (finer === Infinity ? 1024 : finer) / 2;
    return finer;
  });
  const thresholds = levels.map(() => Infinity);
  let next = 0;
  for (let i = levels.length - 1; i > 0; i--) {
    const value = levels[i]?.maxPixels ?? Math.max(at(defaults, i), 2 * next);
    thresholds[i] = value;
    next = value;
  }
  thresholds[0] = levels[0]?.maxPixels ?? Infinity;
  checkThresholds(thresholds, who);
  return thresholds;
}

/**
 * Levels as levelsToDraw reads them, and what they draw at each height once asked: all loaded, and with the two sets of
 * loaded levels last asked for (an arrival's levels before and after).
 */
interface Encoding {
  readonly levels: d.Infer<typeof DrawLevels>;
  heights: LevelHeights | null;
  readonly loading: LevelHeights[];
}

/**
 * A Lod's levels as levelsToDraw reads them (see `drawLevels`), checked and encoded again only when a
 * threshold or the forced level has changed. What it returns is shared: read it, do not hold on to it.
 */
export class EncodedLevels {
  private thresholds: number[] = [];
  private forced: number | null = null;
  /** For cameras that fade levels and for those that do not. */
  private encoded: { fading: Encoding; still: Encoding };

  constructor(
    private readonly levels: readonly ThresholdedLevel[],
    /** The bits of the levels that draw nothing. */
    private readonly empty: number,
    private readonly who: string,
  ) {
    this.encoded = this.encode(null);
  }

  /** The levels with `forced` the forced level, for a camera that `fades` levels or not. Throws unless they can be drawn. */
  get(forced: number | null, fades: boolean): d.Infer<typeof DrawLevels> {
    let changed = forced !== this.forced;
    for (let i = 0; i < this.levels.length && !changed; i++) changed = this.levels[i]?.maxPixels !== this.thresholds[i];
    if (changed) this.encoded = this.encode(forced);
    return (fades ? this.encoded.fading : this.encoded.still).levels;
  }

  /**
   * What `levels`, as `get` gave them, draw at each height with the levels of `loaded` loaded, all by default (see
   * LevelHeights): worked out the first time it is asked, and anew with the levels.
   */
  heights(levels: d.Infer<typeof DrawLevels>, loaded = (1 << levels.count) - 1): LevelHeights {
    const { fading, still } = this.encoded;
    const encoding = levels === fading.levels ? fading : levels === still.levels ? still : null;
    if (!encoding) throw new Error(`${this.who}: heights of levels it did not encode, or no longer does`);
    if (loaded === (1 << levels.count) - 1) return (encoding.heights ??= new LevelHeights(levels));
    const { loading } = encoding;
    const found = loading.find((heights) => heights.loaded === loaded);
    if (found) return found;
    const made = new LevelHeights(levels, loaded);
    loading.unshift(made);
    loading.length = Math.min(loading.length, 2);
    return made;
  }

  private encode(forced: number | null) {
    const { levels, empty, who } = this;
    checkLevels(levels, who);
    if (forced !== null && !levels[forced]) throw new Error(`${who}: forceLevel ${forced} is not a level`);
    this.thresholds = levels.map(({ maxPixels }) => maxPixels);
    this.forced = forced;
    const encoding = (fades: boolean): Encoding => ({ levels: drawLevels(levels, empty, forced, fades), heights: null, loading: [] });
    return { fading: encoding(true), still: encoding(false) };
  }
}
