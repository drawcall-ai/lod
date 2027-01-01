import { IndirectStorageBufferAttribute, type Renderer } from "three/webgpu";

// The indirect draws of a renderer's Lods lie together in few buffers, a range per Lod and camera: a browser checks
// every buffer a render pass draws from apart from the others, which with a buffer per Lod costs more than their draws.

/** Words per indirect draw, including the unused final word of a non-indexed draw, and the bytes they take. */
export const DRAW_WORDS = 5;
export const DRAW_BYTES = DRAW_WORDS * 4;

/** Draws per buffer, unless one range needs more. */
const BUFFER_DRAWS = 1024;

/**
 * `count` indirect draws of `args`, from draw `first` on. No mesh draws the last: its first word tells the bits of the
 * levels the instances want, which the CPU clears with the draws' counts and the sort sets.
 */
export interface DrawRange {
  /** Shared: upload only a range's own words, as the GPU wrote the others'. */
  readonly args: IndirectStorageBufferAttribute;
  readonly first: number;
  readonly count: number;
}

/** The word of `args` that tells which levels the instances want. */
export const wantedWord = ({ first, count }: DrawRange): number => (first + count - 1) * DRAW_WORDS;

/** Hands out ranges, and takes them back to hand them out again to who needs as many draws. */
class DrawRanges {
  /** Free ranges by their count. */
  private readonly free = new Map<number, DrawRange[]>();
  private args = drawBuffer(BUFFER_DRAWS);
  private used = 0;

  /** A range for the draws of `draws` meshes. */
  take(draws: number): DrawRange {
    const count = draws + 1;
    const freed = this.free.get(count)?.pop();
    if (freed) return freed;
    if (this.used + count > this.args.count / DRAW_WORDS) {
      this.args = drawBuffer(Math.max(count, BUFFER_DRAWS));
      this.used = 0;
    }
    const range = { args: this.args, first: this.used, count };
    this.used += count;
    return range;
  }

  /** The render under way may hold draws of `range`, which a sort for its next owner would run before: free it after. */
  give(range: DrawRange): void {
    queueMicrotask(() => {
      const freed = this.free.get(range.count);
      if (freed) freed.push(range);
      else this.free.set(range.count, [range]);
    });
  }
}

const drawBuffer = (draws: number) => new IndirectStorageBufferAttribute(new Uint32Array(draws * DRAW_WORDS), 1);

const ranges = new WeakMap<Renderer, DrawRanges>();

/** The draws `renderer`'s Lods share. */
export function drawRangesOf(renderer: Renderer): DrawRanges {
  const known = ranges.get(renderer) ?? new DrawRanges();
  ranges.set(renderer, known);
  return known;
}
