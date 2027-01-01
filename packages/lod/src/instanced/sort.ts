import { StorageBufferAttribute, type Camera, type Frustum, type Renderer, type Sphere } from "three/webgpu";
import { at } from "../at.js";
import type { Loading, LocalCamera } from "./camera.js";
import { Key } from "./key.js";
import { MAX_LEVELS } from "../levels/draw.js";
import type { DrawnInstances, InstanceSlots } from "../levels/fade.js";
import { deviceOf } from "../levels/renderer.js";
import type { ClusterView } from "./clusters.js";
import type { Cull } from "./cull.js";
import { DRAW_WORDS, drawRangesOf, wantedWord } from "./draws.js";
import { BLOCKS_AT, BLOCK_WORDS, FLOATS_AT, INTS_AT, floatsBuffer, forcedWord, wordsBuffer } from "./rows.js";
import { BLOCK, MAX_BLOCKS, sortPass, type SortPass } from "./update.js";

// A Lod sorts its instances for each camera with a pass of its own (see update.ts), submitted together with the other
// Lods' due for that camera. A camera's row, blocks, lists and indirect draws are its own, so a camera's sort reads only
// what the Lod wrote for it. After the draws change, every camera sorts again with the values it last sorted with before
// it next draws.

/** One indirect draw: a level's mesh, drawing `count` indices (or vertices) from `start`. */
export interface IndirectDraw {
  level: number;
  count: number;
  start: number;
  indexed: boolean;
}

/** Per renderer and camera, the Lods' lists to sort before the camera next draws one of them. */
const dues = new WeakMap<Renderer, WeakMap<Camera, Set<InstanceLists>>>();

function dueFor(renderer: Renderer, camera: Camera): Set<InstanceLists> {
  const cameras = dues.get(renderer) ?? new WeakMap<Camera, Set<InstanceLists>>();
  dues.set(renderer, cameras);
  const lists = cameras.get(camera) ?? new Set<InstanceLists>();
  cameras.set(camera, lists);
  return lists;
}

/** Sort every Lod due for `camera`, in one submission; a Lod whose sort fails reports it, and the others still sort. */
export function sortDue(renderer: Renderer, camera: Camera): void {
  const due = dueFor(renderer, camera);
  const all = [...due];
  due.clear();
  submit(renderer, camera, all);
}

function submit(renderer: Renderer, camera: Camera, all: readonly InstanceLists[]): void {
  try {
    const passes = all.flatMap((lists) => lists.prepare(camera) ?? []);
    if (passes.length > 0) {
      renderer.compute(passes);
      hearWanted(renderer, camera, all);
    }
    // Creating a buffer uploads it whole and keeps its ranges, which a later upload would write over what the GPU counted.
    for (const lists of all) lists.slots(camera)?.draws.args.clearUpdateRanges();
  } catch (error) {
    const [only, ...others] = all;
    if (only && others.length === 0) return only.report(error);
    for (const lists of all) submit(renderer, camera, [lists]);
  }
}

/** Have those of `all` that ask know, in a few frames, which levels the sorts just submitted for `camera` found wanted. */
function hearWanted(renderer: Renderer, camera: Camera, all: readonly InstanceLists[]): void {
  const asking = all.flatMap((lists) => {
    const buffers = lists.asking(camera);
    if (!buffers) return [];
    // Where it is told now: its draws may have moved by the time it is read.
    const { draws } = buffers.slots;
    return [{ lists, buffers, args: draws.args, word: wantedWord(draws) }];
  });
  for (const args of new Set(asking.map((asked) => asked.args))) {
    const told = asking.filter((asked) => asked.args === args);
    renderer.getArrayBufferAsync(args).then(
      (read) => {
        const words = new Uint32Array(read);
        for (const { buffers, word } of told) buffers.wanted = at(words, word);
      },
      (error: unknown) => {
        for (const { lists } of told) lists.report(error);
      },
    );
  }
}

/** What a Lod sorts by for a camera, everything in its space. */
export interface SortInputs extends LocalCamera, Loading {
  cull: Cull | null;
  source: Sphere;
  reach: number;
  frustum: Frustum;
  view: ClusterView;
  onlyLevel: number;
  /** Whether the CPU asks the GPU which levels the instances want. */
  asks: boolean;
  version: number;
}

/** One camera's buffers. */
interface CameraBuffers {
  readonly key: Key;
  slots: InstanceSlots;
  /** Its row's u32s, followed by the blocks of instances it sorts (see rows.ts), and its f32s. */
  words: StorageBufferAttribute;
  readonly floats: StorageBufferAttribute;
  /** How many blocks it sorts. */
  blockCount: number;
  listSize: number;
  asks: boolean;
  /** The bits of the levels its instances want, as the GPU last told; null before it has. */
  wanted: number | null;
}

/** One Lod's sorts: every camera's buffers, and the pass sorting into them. */
export class InstanceLists {
  private readonly cameras = new Map<Camera, CameraBuffers>();
  private draws: readonly IndirectDraw[] = [];
  private pass: SortPass | null = null;
  /** The one drawing the Lod: known once it sorts. */
  private renderer: Renderer | null = null;

  constructor(
    /** As a mask, the levels that have an instance list: those that draw something. */
    private readonly listed: number,
    /** The instances it sorts. */
    private readonly instances: DrawnInstances,
    /** Report a sort that failed. */
    readonly report: (error: unknown) => void,
  ) {}

  /** The meshes draw `draws`, in level order, in place of those they drew. */
  setDraws(draws: readonly IndirectDraw[]): void {
    this.draws = draws;
    const { renderer } = this;
    if (!renderer) return;
    for (const [camera, buffers] of this.cameras) {
      const ranges = drawRangesOf(renderer);
      ranges.give(buffers.slots.draws);
      buffers.slots = { ...buffers.slots, draws: ranges.take(draws.length) };
      this.place(buffers);
      dueFor(renderer, camera).add(this);
    }
  }

  /** Where `camera`'s lists and indirect draws lie; null before a sort was written for it. */
  slots(camera: Camera): InstanceSlots | null {
    return this.cameras.get(camera)?.slots ?? null;
  }

  /** The bits of the levels the instances want for `camera`, in its frustum or not, as the GPU last told; null before it has. */
  wanted(camera: Camera): number | null {
    return this.cameras.get(camera)?.wanted ?? null;
  }

  /** `camera`'s buffers, if it asks which levels are wanted. */
  asking(camera: Camera): CameraBuffers | null {
    const buffers = this.cameras.get(camera);
    return buffers?.asks ? buffers : null;
  }

  /** Have `camera` sort by `values` before `renderer` next draws it, unless it last sorted by the same. */
  sort(renderer: Renderer, camera: Camera, values: SortInputs): void {
    const { ranges, instances } = values.view;
    if (!ranges.length) return;
    this.renderer = renderer;
    const buffers = this.cameras.get(camera) ?? this.makeBuffers(renderer);
    this.cameras.set(camera, buffers);
    if (!buffers.key.changed(values)) return;
    try {
      if (instances > buffers.listSize) this.grow(buffers, instances, deviceOf(renderer).limits.maxStorageBufferBindingSize);
      this.writeBlocks(buffers, ranges);
    } catch (error) {
      this.free(camera, buffers);
      throw error;
    }
    const { levels, loaded, before, progress, eye, scale, ortho, cull, source, reach, frustum, asks } = values;
    buffers.asks = asks;
    const words = buffers.words.array;
    words.set([levels.count, levels.coarsest, forcedWord(levels.forced)], INTS_AT.levels * 4);
    words.set([levels.empty, levels.fades, loaded, before], INTS_AT.masks * 4);
    words.set([Number(ortho), Number(cull !== null), Number(asks)], INTS_AT.flags * 4);
    this.place(buffers);
    const floats = buffers.floats.array;
    floats.set(levels.maxPixels, FLOATS_AT.low * 4);
    floats.set([eye.x, eye.y, eye.z, scale], FLOATS_AT.eye * 4);
    floats.set([source.center.x, source.center.y, source.center.z, source.radius], FLOATS_AT.source * 4);
    floats.set([progress, reach, cull?.near ?? 0, cull?.far ?? 1], FLOATS_AT.values * 4);
    if (cull) floats.set([cull.eye.x, cull.eye.y, cull.eye.z, 0], FLOATS_AT.cullEye * 4);
    frustum.planes.forEach(({ normal, constant }, i) => floats.set([normal.x, normal.y, normal.z, constant], (FLOATS_AT.planes + i) * 4));
    buffers.floats.needsUpdate = true;
    dueFor(renderer, camera).add(this);
  }

  /** The pass sorting for `camera`, its draws' instance counts back at zero; none once its buffers are freed. */
  prepare(camera: Camera): SortPass["pass"] | undefined {
    const buffers = this.cameras.get(camera);
    if (!buffers) return;
    const { args, first, count } = buffers.slots.draws;
    args.addUpdateRange(first * DRAW_WORDS, count * DRAW_WORDS);
    args.needsUpdate = true;
    const sort = { ...buffers, ...buffers.slots, args, matrices: this.instances.matrices };
    this.pass ??= sortPass(sort);
    this.pass.point(sort, buffers.blockCount);
    return this.pass.pass;
  }

  /** Drop transient cameras as soon as the load manager stops tracking them. */
  prune(camera: Camera, rendering: (camera: Camera) => boolean): void {
    for (const [other, buffers] of this.cameras) {
      if (other === camera || rendering(other)) continue;
      this.free(other, buffers);
    }
  }

  dispose(): void {
    for (const [camera, buffers] of this.cameras) this.free(camera, buffers);
    this.pass?.dispose();
    this.pass = null;
  }

  private free(camera: Camera, { words, floats, slots: { indices, fades, draws } }: CameraBuffers): void {
    this.cameras.delete(camera);
    for (const attribute of [words, floats, indices, fades]) attribute.dispose();
    if (!this.renderer) return;
    drawRangesOf(this.renderer).give(draws);
    dueFor(this.renderer, camera).delete(this);
  }

  private makeBuffers(renderer: Renderer): CameraBuffers {
    return {
      key: new Key(),
      words: wordsBuffer(1),
      floats: floatsBuffer(),
      blockCount: 1,
      listSize: 0,
      asks: false,
      wanted: null,
      slots: {
        indices: new StorageBufferAttribute(new Uint32Array(1), 1),
        fades: new StorageBufferAttribute(new Float32Array(1), 1),
        draws: drawRangesOf(renderer).take(this.draws.length),
      },
    };
  }

  /** Grow `buffers`' lists to hold `instances` per level, by doubling, each buffer within `limit` bytes. */
  private grow(buffers: CameraBuffers, instances: number, limit: number): void {
    let size = Math.max(buffers.listSize, 1);
    while (size < instances) size *= 2;
    const slots = countBits(this.listed) * size;
    if (slots * 4 > limit)
      throw new RangeError(
        `Lod: lists of ${size} instances for each of its ${countBits(this.listed)} levels take ${slots * 4} bytes, more than the device's storage binding of ${limit} bytes: draw fewer instances in view of one camera per Lod, or raise maxStorageBufferBindingSize in the renderer's requiredLimits`,
      );
    buffers.slots.indices.dispose();
    buffers.slots.fades.dispose();
    buffers.slots = {
      ...buffers.slots,
      indices: new StorageBufferAttribute(new Uint32Array(slots), 1),
      fades: new StorageBufferAttribute(new Float32Array(slots), 1),
    };
    buffers.listSize = size;
  }

  /** Write the blocks of `ranges` into `buffers`, growing its words: one empty block for none, as a dispatch visits one at least. */
  private writeBlocks(buffers: CameraBuffers, ranges: readonly number[]): void {
    let count = 0;
    for (let i = 0; i < ranges.length; i += 2) count += Math.ceil((ranges[i + 1] ?? 0) / BLOCK);
    if (count > MAX_BLOCKS)
      throw new RangeError(`Lod: a camera sees ${count} blocks of ${BLOCK} instances, more than one dispatch's ${MAX_BLOCKS}: split the instances across Lods`);
    if (buffers.words.array.length < BLOCKS_AT + Math.max(count, 1) * BLOCK_WORDS) {
      buffers.words.dispose();
      buffers.words = wordsBuffer(count);
    }
    const words = buffers.words.array;
    let at = BLOCKS_AT;
    for (let i = 0; i < ranges.length; i += 2) {
      const start = ranges[i] ?? 0;
      const end = start + (ranges[i + 1] ?? 0);
      for (let first = start; first < end; first += BLOCK, at += BLOCK_WORDS) words.set([first, end], at);
    }
    if (count === 0) words.set([0, 0], at);
    buffers.blockCount = Math.max(count, 1);
    buffers.words.needsUpdate = true;
  }

  /** Write where each level's list and indirect draws lie into the row of `buffers`, and the draws, of no instances yet. */
  private place({ words, listSize, slots: { draws: range } }: CameraBuffers): void {
    const starts: number[] = [];
    let start = 0;
    let next = 0;
    for (let level = 0; level < MAX_LEVELS; level++) {
      starts.push(start);
      words.array[INTS_AT.starts * 4 + level] = start;
      words.array[INTS_AT.draws * 4 + level] = range.first + next;
      while (this.draws[next]?.level === level) next++;
      if (this.listed & (1 << level)) start += listSize;
    }
    words.array[INTS_AT.draws * 4 + MAX_LEVELS] = range.first + next;
    words.needsUpdate = true;
    this.draws.forEach(({ level, count, start, indexed }, i) => {
      const slot = at(starts, level);
      // Indexed: count, instances, first index, base vertex, first instance; else count, instances, first vertex, first
      // instance and an unused word.
      range.args.array.set(indexed ? [count, 0, start, 0, slot] : [count, 0, start, slot, 0], (range.first + i) * DRAW_WORDS);
    });
  }
}

/** Set bits of `mask`. */
function countBits(mask: number): number {
  let count = 0;
  for (let bits = mask; bits !== 0; bits &= bits - 1) count++;
  return count;
}
