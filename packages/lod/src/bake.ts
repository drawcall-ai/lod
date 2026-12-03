import {
  Color,
  DataUtils,
  Group,
  InstancedMesh,
  Matrix4,
  NodeMaterial,
  QuadMesh,
  WebGPURenderer,
  type Object3D,
  type RenderTarget,
  type Renderer,
} from "three/webgpu";
import { mrt, vec4 } from "three/tsl";
import { disposeCopies } from "./dispose.js";
import type { Lod } from "./lod.js";
import { clone } from "three/addons/utils/SkeletonUtils.js";
import { at } from "./at.js";
import { drawForBake } from "./blocks/swap.js";
import { callEach } from "./each.js";
import { instancesOf } from "./source/detail.js";
import { isLod, isMesh, isStorageInstanced } from "./three.js";

// What the GPU bakes (impostor frames, interior rooms) share: the renderer they draw with, one bake at a time on it,
// and reading back what they drew.

/**
 * A renderer for bakes, initialised: it clears to transparent black, only when a bake clears, and its canvas is never
 * shown or sized. Pass it to `bakeImpostor`, or to `bakeMesh` with an interior, and dispose it when done. CachedLodLoader
 * makes one for itself; so does a .glts script that bakes.
 */
export function createBakeRenderer(): Promise<WebGPURenderer> {
  return setUpBakeRenderer(new WebGPURenderer({ antialias: false }));
}

/** `renderer`, made without antialiasing, set up and initialised as `createBakeRenderer` sets one up. */
export async function setUpBakeRenderer(renderer: WebGPURenderer): Promise<WebGPURenderer> {
  renderer.setClearColor(0x000000, 0);
  renderer.autoClear = false;
  await renderer.init();
  return renderer;
}

/**
 * Throw unless `renderer` draws bakes as `createBakeRenderer` sets one up: initialised, clearing to transparent black
 * and only when told to, with no MRT or XR camera of its own. A bake draws through every such setting; `who` names it.
 */
export function checkBakeRenderer(renderer: Renderer, who: string): void {
  const fail = (why: string) => {
    throw new Error(`${who}: the renderer ${why}; make one for bakes with createBakeRenderer`);
  };
  if (!renderer.initialized) fail("is not initialised (await renderer.init())");
  if (!renderer.getClearColor(new Color()).equals(BLACK) || renderer.getClearAlpha() !== 0) fail("must clear to transparent black");
  if (renderer.autoClear) fail("must not clear on its own (autoClear)");
  if (renderer.getMRT() !== null) fail("has an MRT set");
  if (renderer.xr.isPresenting) fail("is presenting XR");
}

const BLACK = new Color(0x000000);

/** A copy of what a bake draws, and what frees it once drawn. */
export interface BakeCopy {
  readonly root: Object3D;
  /**
   * Free what the copy made, its InstancedMeshes' buffers and every Lod's draw state, and give each level 0 it loaded
   * back to the level's `unload`, letting go of its `hold`: the level may free the object then.
   */
  dispose(): void;
}

/**
 * A fresh copy of `root` to bake, each Lod in it drawn as plain InstancedMeshes of its level 0 at every instance it
 * draws, that level loaded first where it is deferred: a Lod draws with the renderer that first drew it, the app's, and
 * nothing in its first frame. The CPU reads the instances, so a Lod with a storage attribute is refused.
 */
export async function bakeCopy(root: Object3D): Promise<BakeCopy> {
  root.traverse((node) => {
    if (isLod(node) && [node.instanceMatrix, node.instanceColor].some((attribute) => attribute && isStorageInstanced(attribute)))
      throw new Error(`@drawcall/lod: a bake reads a Lod's instances on the CPU, but "${node.name}" has a storage instanceMatrix or instanceColor`);
  });
  let copy = clone(root);
  const lods: Lod[] = [];
  copy.traverse((node) => {
    if (isLod(node)) lods.push(node);
  });
  // Gives back each level 0 a load made, and lets go of its hold, once the copy no longer draws it.
  const giveBacks: (() => void)[] = [];
  const giveAllBack = () => callEach(giveBacks.splice(0));
  try {
    // Every load settles first, so that each one made is given back.
    const settled = await Promise.allSettled(lods.map((lod) => levelZeroOf(lod, giveBacks)));
    const sources = settled.map((result) => {
      if (result.status === "rejected") throw result.reason;
      return result.value;
    });
    lods.forEach((lod, i) => {
      const drawn = levelZero(lod, at(sources, i));
      // Only the root has no parent here.
      const { parent } = lod;
      if (parent) parent.add(drawn);
      else copy = drawn;
      lod.removeFromParent();
    });
  } catch (error) {
    // Throws `error`, with whatever giving back throws.
    callEach([
      giveAllBack,
      () => {
        throw error;
      },
    ]);
  } finally {
    for (const lod of lods) lod.dispose();
  }
  return {
    root: copy,
    dispose: () => {
      disposeCopies(copy);
      giveAllBack();
    },
  };
}

/**
 * `lod`'s level 0 object: its own while it is loaded, else what the level's load makes, with what gives it back noted in
 * `giveBacks`.
 */
async function levelZeroOf(lod: Lod, giveBacks: (() => void)[]): Promise<Object3D> {
  const object = at(lod.levels, 0).object ?? (await loadLevelZero(lod, giveBacks));
  giveBacks.push(drawForBake(object, lod.name));
  return object;
}

/** What `lod`'s level 0 load makes, with what gives it back noted in `giveBacks`. */
async function loadLevelZero(lod: Lod, giveBacks: (() => void)[]): Promise<Object3D> {
  const { load, unload, hold } = at(lod.levels, 0);
  if (!load) throw new Error(`@drawcall/lod: level 0 of the Lod "${lod.name}" has neither an object nor a load`);
  // Held while the copy draws it: the last Lod letting go of the levels would free it.
  const release = hold?.();
  const object = await load().catch((error: unknown) => {
    release?.();
    throw error;
  });
  giveBacks.push(
    () => unload?.(object),
    () => release?.(),
  );
  return object;
}

/**
 * `source`, `lod`'s level 0, as a Group in the Lod's place, an InstancedMesh per visible mesh of it drawing it at every
 * instance the Lod draws (see `instancesOf`), coloured as the instances are.
 */
function levelZero(lod: Lod, source: Object3D): Group {
  const group = new Group();
  group.name = lod.name;
  group.position.copy(lod.position);
  group.quaternion.copy(lod.quaternion);
  group.scale.copy(lod.scale);
  group.matrixAutoUpdate = lod.matrixAutoUpdate;
  group.matrix.copy(lod.matrix);
  group.visible = lod.visible;
  group.layers.mask = lod.layers.mask;
  source.updateWorldMatrix(true, true);
  const outside = source.parent ? source.parent.matrixWorld.clone().invert() : new Matrix4();
  const instance = new Matrix4();
  const color = new Color();
  source.traverseVisible((node) => {
    if (!isMesh(node)) return;
    const placement = outside.clone().multiply(node.matrixWorld);
    const drawn = [...instancesOf(lod)];
    const mesh = new InstancedMesh(node.geometry, node.material, drawn.length);
    drawn.forEach((index, i) => {
      mesh.setMatrixAt(i, lod.getMatrixAt(index, instance).multiply(placement));
      if (lod.instanceColor) mesh.setColorAt(i, lod.getColorAt(index, color));
    });
    mesh.name = node.name;
    mesh.castShadow = node.castShadow;
    mesh.receiveShadow = node.receiveShadow;
    group.add(mesh);
  });
  return group;
}

/**
 * The bake under way on each renderer and those queued after it. Bakes run one at a time on a renderer: each holds one
 * target's renders in flight, and a scene's bakes all at once queued GPU work seconds deep (macOS ends a device whose
 * work holds the display up). A side table, as the renderers are the caller's.
 */
const queues = new WeakMap<Renderer, Promise<unknown>>();

/** Run `bake` on `renderer` once every bake queued on it before has settled. */
export function inTurn<T>(renderer: Renderer, bake: () => Promise<T>): Promise<T> {
  const next = (queues.get(renderer) ?? Promise.resolve()).then(bake);
  // The queue goes on past a failed bake; its caller has the failure.
  queues.set(
    renderer,
    next.catch(() => {}),
  );
  return next;
}

/**
 * Texture `index` of `target` as floats, four channels a texel, rows packed and bottom
 * row first: the layout the bakes write their images in. For float and half-float
 * targets.
 */
export async function readFloats(renderer: Renderer, target: RenderTarget, index: number): Promise<Float32Array> {
  const read = await renderer.readRenderTargetPixelsAsync(target, 0, 0, target.width, target.height, index);
  if (read instanceof Float32Array) return bottomFirst(read, target, (n) => new Float32Array(n));
  // Half floats come back as their bits.
  if (read instanceof Uint16Array) return fromHalves(bottomFirst(read, target, (n) => new Uint16Array(n)));
  throw new Error(`@drawcall/lod: read ${read.constructor.name} from a float render target`);
}

/** Texture `index` of an 8-bit `target`, laid out as `readFloats` lays it out. */
export async function readBytes(renderer: Renderer, target: RenderTarget, index: number): Promise<Uint8Array> {
  const read = await renderer.readRenderTargetPixelsAsync(target, 0, 0, target.width, target.height, index);
  if (!(read instanceof Uint8Array)) throw new Error(`@drawcall/lod: read ${read.constructor.name} from an 8-bit render target`);
  return bottomFirst(read, target, (n) => new Uint8Array(n));
}

/** Every half float by its bits: an immutable table, made once. */
const HALF = Float32Array.from({ length: 65536 }, (_, bits) => DataUtils.fromHalfFloat(bits));

function fromHalves(bits: Uint16Array): Float32Array {
  const out = new Float32Array(bits.length);
  // Typed-array reads below are in bounds; `?? 0` only answers noUncheckedIndexedAccess.
  for (let i = 0; i < bits.length; i++) out[i] = HALF[bits[i] ?? 0] ?? 0;
  return out;
}

/** `read`'s rows, packed and top first, as three reads a target back, reordered bottom first. */
function bottomFirst<T extends Float32Array | Uint16Array | Uint8Array>(read: T, { width, height }: RenderTarget, make: (length: number) => T): T {
  const row = width * 4;
  if (read.length !== row * height) throw new Error(`@drawcall/lod: read ${read.length} values from a ${width} × ${height} render target, not ${row * height}`);
  const out = make(row * height);
  for (let y = 0; y < height; y++) out.set(read.subarray(y * row, (y + 1) * row), (height - 1 - y) * row);
  return out;
}

/**
 * A quad that writes zero to every output of `names`, which a target's colours are cleared with: three clears every
 * attachment of a target but the first to opaque black.
 */
export function zeroes(names: readonly string[]): { quad: QuadMesh; material: NodeMaterial } {
  const material = new NodeMaterial();
  material.depthTest = material.depthWrite = false;
  material.mrtNode = mrt(Object.fromEntries(names.map((name) => [name, vec4(0)])));
  return { quad: new QuadMesh(material), material };
}
