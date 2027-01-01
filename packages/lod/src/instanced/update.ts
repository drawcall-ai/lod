import type { IndirectStorageBufferAttribute, Node, StorageBufferAttribute, StorageInstancedBufferAttribute } from "three/webgpu";
import {
  Fn,
  If,
  Loop,
  Return,
  atomicAdd,
  atomicOr,
  computeKernel,
  distance,
  dot,
  float,
  int,
  localId,
  select,
  storage,
  uint,
  vec4,
  workgroupId,
} from "three/tsl";
import { MAX_LEVELS, levelsToDrawNode } from "../levels/draw.js";
import { column, maxScale, stretch } from "../tsl.js";
import { toTsl } from "../typegpu.js";
import { instanceOnScreen, thinnedOut } from "./measure.js";
import { DRAW_WORDS } from "./draws.js";
import { BLOCKS_AT, BLOCK_WORDS, FLOATS_AT, INTS_AT } from "./rows.js";

// Sorting a Lod's instances into its levels' instance lists for one camera, on the GPU, in a pass it builds once (see
// sort.ts).
//
// One workgroup per block of `BLOCK` instances of the ranges the camera sees (see clusters.ts), one lane per instance:
// updateInstance skips an instance at scale 0, thins it out by `cullDistance`, measures its height on screen from its
// matrix with instanceOnScreen, tells the levels it wants if the CPU asks, skips it outside the camera's frustum, picks
// what it draws with levelsToDraw, the function the CPU runs too, and appends itself to each level it draws: counting
// itself in the level's indirect draws gives it the next free slot of the level's list, for its index and signed fade.
// The list starts at the slot the row gives, where the level's draws start too (their first instance), and holds every
// instance sorted. The blocks share the row's u32s' buffer, within WebGPU's default limit of 8 storage buffers per stage.

const thinnedOutNode = toTsl("lodThinnedOut", ["origin", "distance", "near", "far"], thinnedOut);
const instanceOnScreenNode = toTsl("lodInstanceOnScreen", ["matrix", "source", "eye", "scale", "ortho"], instanceOnScreen);

/** Instances per block of a range, one workgroup's lanes. */
export const BLOCK = 64;

/** WebGPU's guaranteed maxComputeWorkgroupsPerDimension: the most blocks one sort visits. */
export const MAX_BLOCKS = 65535;

/** The buffers the sort reads and writes: pointed at a camera's as it sorts. */
export interface SortBuffers {
  /** The camera's row, its u32s followed by its blocks, and its f32s (see rows.ts). */
  words: StorageBufferAttribute;
  floats: StorageBufferAttribute;
  /** The instances' matrices. */
  matrices: StorageInstancedBufferAttribute;
  /** The camera's slots: per slot, the instance it draws and its signed fade. */
  indices: StorageBufferAttribute;
  fades: StorageBufferAttribute;
  /** The indirect draws the camera's lie among (see draws.ts), their instance counts zero before the sort. */
  args: IndirectStorageBufferAttribute;
}

/** The sort over `buffers`, its nodes pointed at other buffers by `point`. */
export function sortPass(buffers: SortBuffers) {
  const nodes = nodesOf(buffers);
  const pass = computeKernel(
    Fn(() => {
      const block = workgroupId.x.mul(BLOCK_WORDS).add(BLOCKS_AT).toVar();
      const index = nodes.words.element(block).add(localId.x).toVar();
      If(index.greaterThanEqual(nodes.words.element(block.add(1))), () => void Return());
      updateInstance(nodes, index);
    })(),
    [BLOCK],
  );
  return {
    pass,
    /** Point the pass at `next`, dispatching it over its `blocks` blocks: before it runs. */
    point(next: SortBuffers, blocks: number): void {
      nodes.words.value = next.words;
      nodes.floats.value = next.floats;
      nodes.matrices.value = next.matrices;
      nodes.indices.value = next.indices;
      nodes.fades.value = next.fades;
      nodes.args.value = next.args;
      pass.dispatchSize = [blocks, 1, 1];
    },
    dispose: () => pass.dispose(),
  };
}

export type SortPass = ReturnType<typeof sortPass>;

/** The storage nodes of `buffers`, as the pass reads and writes them. */
function nodesOf(buffers: SortBuffers) {
  return {
    words: storage(buffers.words, "uint", 0).setName("lodRowWords").toReadOnly(),
    floats: storage(buffers.floats, "float", 0).setName("lodRowFloats").toReadOnly(),
    matrices: storage(buffers.matrices, "mat4", 0).setName("lodMatrices").toReadOnly(),
    indices: storage(buffers.indices, "uint", 0).setName("lodSlotIndices"),
    fades: storage(buffers.fades, "float", 0).setName("lodSlotFades"),
    args: storage(buffers.args, "uint", 0).setName("lodDrawArgs").toAtomic(),
  };
}

type Nodes = ReturnType<typeof nodesOf>;

/** The row's values, by name. */
function rowOf(nodes: Nodes) {
  const u = (k: number, c: number) => nodes.words.element(k * 4 + c).toVar();
  const f = (k: number, c: number) => nodes.floats.element(k * 4 + c);
  const f4 = (k: number) => vec4(f(k, 0), f(k, 1), f(k, 2), f(k, 3)).toVar();
  const eye = f4(FLOATS_AT.eye);
  const values = f4(FLOATS_AT.values);
  return {
    count: int(u(INTS_AT.levels, 0)),
    coarsest: int(u(INTS_AT.levels, 1)),
    forced: int(u(INTS_AT.levels, 2)).sub(1), // see forcedWord
    empty: u(INTS_AT.masks, 0),
    fades: u(INTS_AT.masks, 1),
    loaded: u(INTS_AT.masks, 2),
    before: u(INTS_AT.masks, 3),
    ortho: u(INTS_AT.flags, 0),
    culled: u(INTS_AT.flags, 1),
    asked: u(INTS_AT.flags, 2),
    /** The first slot of level `level`'s list. */
    start: (level: Node<"uint">) => nodes.words.element(uint(INTS_AT.starts * 4).add(level)),
    /** The first of level `level`'s indirect draws, which end where the next level's start; after the last level, the draw that tells the levels wanted. */
    draw: (level: Node<"uint">) => nodes.words.element(uint(INTS_AT.draws * 4).add(level)),
    low: f4(FLOATS_AT.low),
    high: f4(FLOATS_AT.high),
    eye: eye.xyz,
    scale: eye.w,
    source: f4(FLOATS_AT.source),
    progress: values.x,
    reach: values.y,
    near: values.z,
    far: values.w,
    cullEye: f4(FLOATS_AT.cullEye).xyz,
    planes: Array.from({ length: 6 }, (_, i) => f4(FLOATS_AT.planes + i)),
  };
}

/** Instance `index`, sorted into the lists of the levels it draws for the camera whose row `nodes` read. */
function updateInstance(nodes: Nodes, index: Node<"uint">): void {
  const r = rowOf(nodes);
  const { count, coarsest, forced, empty, fades, loaded, before, eye, scale, progress, reach, near, far, ortho, culled, low, high } = r;
  const m = nodes.matrices.element(index).toVar();
  const hide = () => void Return();
  If(maxScale(m).equal(0), hide);
  If(culled.equal(uint(1)), () => {
    const origin = column(m, 3).xyz.toVar();
    If(thinnedOutNode({ origin, distance: distance(origin, r.cullEye), near, far }), hide);
  });
  const onScreen = instanceOnScreenNode({ matrix: m, source: r.source, eye, scale, ortho }).toVar();
  const centre = onScreen.xyz;
  const height = onScreen.w;
  // In the frustum or not, so that levels are there as the camera turns.
  If(r.asked.equal(uint(1)), () => {
    const all = uint(1).shiftLeft(uint(count)).sub(1).toVar();
    const wanted = levelsToDrawNode({ height, count, low, high, empty, coarsest, forced, fades, loaded: all, before: all, progress: float(1) }).toVar();
    const bit = (level: Node<"float">) => uint(1).shiftLeft(uint(level));
    const finer = select(wanted.z.greaterThan(0), bit(wanted.y), uint(0));
    atomicOr(nodes.args.element(r.draw(uint(MAX_LEVELS)).mul(DRAW_WORDS)), bit(wanted.x).bitOr(finer));
  });
  // Outside the camera's frustum: wholly behind one of its planes, with every level and its sway.
  const extent = reach
    .mul(stretch(m))
    .mul(1 + 1e-4)
    .negate();
  for (const plane of r.planes) If(dot(plane.xyz, centre).add(plane.w).lessThan(extent), hide);
  const drawn = levelsToDrawNode({ height, count, low, high, empty, coarsest, forced, fades, loaded, before, progress }).toVar();
  const level = int(drawn.x).toVar();
  const finer = int(drawn.y).toVar();
  const fade = drawn.z.toVar();
  /** Count the instance in indirect draw `draw`, and return how many it held. */
  const countIn = (draw: Node<"uint">) => atomicAdd(nodes.args.element(draw.mul(DRAW_WORDS).add(1)), uint(1));
  /** Append the instance to level `at`'s list with `signed`, if the level draws something. */
  const append = (at: Node<"int">, signed: Node<"float">) => {
    const level = uint(at).toVar();
    const first = r.draw(level).toVar();
    const end = r.draw(level.add(1)).toVar();
    If(first.lessThan(end), () => {
      const slot = countIn(first).add(r.start(level)).toVar();
      nodes.indices.element(slot).assign(index);
      nodes.fades.element(slot).assign(signed);
      Loop({ start: first.add(1), end, type: "uint", condition: "<" }, ({ i }) => void countIn(i));
    });
  };
  If(level.greaterThanEqual(0), () => append(level, fade));
  // The finer neighbour fading out with it.
  If(finer.greaterThanEqual(0).and(fade.greaterThan(0)), () => append(finer, fade.negate()));
}
