import type { d } from "typegpu";
import { at } from "../at.js";
import { ANY_HEIGHT, FADE, has, levelsToDraw, loadedOrCoarser, type Draw, type DrawLevels } from "./draw.js";

// Which levels a camera needs loaded, and which it can draw.

/**
 * The bits of the levels to load for objects whose heights on a camera's screen lie in `ranges` (shortest and tallest,
 * in px), read from `heights`, all levels loaded: every level a height in a range draws once all are loaded, the finer
 * neighbour inside a fade included, and with any that draws something the coarsest level that draws something, which
 * every draw waits for (see levelsToDraw). None where nothing draws.
 */
export function levelsToLoad(ranges: Iterable<readonly [shortest: number, tallest: number]>, heights: LevelHeights): number {
  const { count, empty, coarsest } = heights.levels;
  const all = (1 << count) - 1;
  let wanted = 0;
  for (const [shortest, tallest] of ranges) {
    wanted |= heights.drawnIn(shortest, tallest);
    // Every level that draws something is wanted already.
    if ((wanted & ~empty) === (all & ~empty)) break;
  }
  return wanted & ~empty ? wanted | (1 << coarsest) : wanted;
}

/**
 * The bits of the levels in use by cameras that need those of `needed` while those of `loaded` are loaded: the levels
 * they need, the stand-in of each missing one (see `loadedOrCoarser`), and the coarsest level that draws something,
 * which every draw waits for.
 */
export function levelsInUse(needed: number, loaded: number, levels: d.Infer<typeof DrawLevels>): number {
  let used = needed | (1 << levels.coarsest);
  for (let level = 0; level < levels.count; level++) {
    if (!has(needed, level) || has(loaded, level)) continue;
    const standIn = loadedOrCoarser(level, levels, loaded);
    if (standIn >= 0) used |= 1 << standIn;
  }
  return used;
}

/** How much wider than asked, relatively, the ranges `LevelHeights.drawnIn` takes are: the GPU measures heights in f32. */
const SLACK = 1e-4;

/**
 * What levelsToDraw draws at every height with `levels` and the levels of `loaded` loaded, no arrival under way. It
 * changes only at a level's maxPixels and where its fade starts, so it is asked once between each two of these, rather
 * than for every cluster each frame.
 */
export class LevelHeights {
  /** The heights where what is drawn may change, ascending, from 0 to Infinity. */
  private readonly edges: readonly number[];
  /** The bits of the levels drawn from each edge to the next: a level, and inside a fade the finer one too. */
  private readonly drawn: readonly number[];

  constructor(
    readonly levels: d.Infer<typeof DrawLevels>,
    loaded = (1 << levels.count) - 1,
  ) {
    const tops = levels.maxPixels.slice(1, levels.count).filter((maxPixels) => maxPixels < ANY_HEIGHT);
    const changes = tops.flatMap((maxPixels) => [maxPixels * (1 - FADE), maxPixels]).sort((a, b) => a - b);
    this.edges = [0, ...changes, Infinity];
    this.drawn = [...changes, Infinity].map((end, i) => {
      const middle = Math.min((at(this.edges, i) + end) / 2, ANY_HEIGHT);
      return drawnBits(levelsToDraw(middle, levels, loaded, loaded, 1));
    });
  }

  /** The bits of the levels objects from `shortest` to `tallest` px tall draw, and of those they would a hair beyond. */
  drawnIn(shortest: number, tallest: number): number {
    const low = shortest * (1 - SLACK);
    const high = tallest * (1 + SLACK);
    let bits = 0;
    for (let i = 0; i < this.drawn.length; i++) if (high >= at(this.edges, i) && low <= at(this.edges, i + 1)) bits |= at(this.drawn, i);
    return bits;
  }
}

/** The bits of the levels `draw` draws: its level, and its finer one while it fades; none for level -1. */
export function drawnBits({ level, finer, fade }: d.Infer<typeof Draw>): number {
  if (level < 0) return 0;
  return (1 << level) | (fade > 0 ? 1 << finer : 0);
}
