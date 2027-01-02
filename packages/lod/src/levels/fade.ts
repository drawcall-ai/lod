import {
  type Camera,
  Vector4,
  Matrix4,
  StorageBufferAttribute,
  StorageInstancedBufferAttribute,
  type Node,
  type NodeBuilder,
  type Object3D,
} from "three/webgpu";
import {
  Fn,
  NodeUpdateType,
  bool,
  cameraProjectionMatrix,
  cameraViewMatrix,
  clamp,
  dot,
  float,
  fract,
  instanceIndex,
  mat3,
  max,
  modelWorldMatrix,
  normalLocal,
  positionLocal,
  transformNormal,
  instanceColor,
  screenCoordinate,
  screenSize,
  renderGroup,
  select,
  storage,
  tangentLocal,
  uniform,
  uniformGroup,
  varying,
  vec2,
  vec3,
} from "three/tsl";
import { isImpostorMesh } from "../three.js";
import { column, isOrthographic, maxScale } from "../tsl.js";
import type { DrawRange } from "../instanced/draws.js";
import { drawnTarget } from "./renderer.js";

// The dithered fade between neighbouring levels of one object.
//
// Each draw of a level (a mesh, or one instance of it) has a signed fade f: f >= 0 keeps
// the pixels whose dither is at least f, f < 0 those below -f, and f = 0 draws whole. In
// a fade of progress t in (0, 1) the coarser level draws with t and the finer with -t,
// so every pixel is drawn by exactly one of them. Shadow maps fade the same way, in
// their own pixels: a fading object casts one shadow, a dithered mix of both levels'.
//
// Each level mesh of a Lod draws a list of slots, which the sort fills for each camera with the index of the
// instance a slot draws and its fade (see `FadeSource`). Materials read them per object while it renders, so the copies
// of one material every level draws with share one compiled shader (see material.ts).

/**
 * For one camera, the instances a Lod's level meshes draw: per slot, the instance and its signed fade, and the camera's
 * indirect draws of them.
 */
export interface InstanceSlots {
  /** the index of the instance each slot draws */
  readonly indices: StorageBufferAttribute;
  /** its signed fade */
  readonly fades: StorageBufferAttribute;
  /** The indirect draws of the Lod's meshes, in the order of their lists (see `IndirectDraw`). */
  readonly draws: DrawRange;
}

/** What a Lod's level meshes draw their instances from: every instance's matrix, and its colour (RGB and a pad). */
export interface DrawnInstances {
  matrices: StorageInstancedBufferAttribute;
  colors: StorageInstancedBufferAttribute;
}

/** How a mesh drawing instances is drawn: where its fade and shadow size come from. */
export interface FadeSource {
  /** per camera, the instance and signed fade of each slot; null for an ImpostorMesh outside a Lod, drawn whole */
  slots: ((camera: Camera) => InstanceSlots | null) | null;
  /** one instance's bounding radius in its own space */
  readonly radius: number;
  /** The instances it draws. */
  readonly instances: DrawnInstances;
  /**
   * Where its template sits in the instance's space, which the shader applies before the instance's matrix, so that the
   * geometry draws as it is.
   */
  readonly placement: Matrix4;
}

/**
 * Per level mesh, where its fade comes from: a side table, as three's Object3D has no typed place for a package's state
 * (userData is the app's).
 */
const sources = new WeakMap<Object3D, FadeSource>();

/** Draw `mesh` as `source` says: its materials read it while it renders. */
export const setFadeSource = (mesh: Object3D, source: FadeSource): void => void sources.set(mesh, source);
export const fadeSourceOf = (mesh: Object3D): FadeSource | undefined => sources.get(mesh);

const of = (object: Object3D | null) => (object ? sources.get(object) : undefined);

// Per-object values, shared by every material: each draw reads its own.
const instanceRadius = uniform(0).onObjectUpdate(({ object }) => of(object)?.radius ?? 0);

/** Interleaved gradient noise over the pixels of the target being drawn. */
export const dither = (pixel: Node<"vec2">): Node<"float"> => fract(float(52.9829189).mul(fract(dot(pixel, vec2(0.06711056, 0.00583715)))));

const IDENTITY = new Matrix4();
/** Where this draw's geometry sits in its instance's space. */
export const placement = uniform(new Matrix4()).onObjectUpdate(({ object }) => of(object)?.placement ?? IDENTITY);

// The draw buffers below are replaced per object, so they stay out of three's texture-keyed
// binding caches: each render object has its own bindings of this group, while its shader
// reads the shared nodes.
const instanceGroup = uniformGroup("lodInstances", 2, NodeUpdateType.OBJECT);

const identityStorage = new StorageInstancedBufferAttribute(new Float32Array(new Matrix4().elements), 16);
const matrices = storage(identityStorage, "mat4", 0)
  .setName("lodInstanceMatrices")
  .setGroup(instanceGroup)
  .toReadOnly()
  .onObjectUpdate(({ object }) => {
    const instances = of(object)?.instances;
    if (!instances) throw new Error("Lod: instance draw has no matrices");
    return instances.matrices;
  });
/** `object`'s slots as `camera` draws it, when it draws slots. */
function slotsOf(object: Object3D | null, camera: Camera | null) {
  const draw = of(object);
  return draw?.slots && camera ? draw.slots(camera) : null;
}
const zero = new StorageBufferAttribute(new Float32Array(1), 1);
const fades = storage(zero, "float", 0)
  .setName("lodInstanceFades")
  .setGroup(instanceGroup)
  .toReadOnly()
  .onObjectUpdate(({ object, camera }) => slotsOf(object, camera)?.fades ?? zero);
const none = new StorageBufferAttribute(new Uint32Array(1), 1);
const indices = storage(none, "uint", 0)
  .setName("lodInstanceSlots")
  .setGroup(instanceGroup)
  .toReadOnly()
  .onObjectUpdate(({ object, camera }) => slotsOf(object, camera)?.indices ?? none);
/** The instance this draw's instance index stands for: the one in its slot, or an ImpostorMesh's own outside a Lod. */
const instance = Fn(() => indices.element(instanceIndex));

/** This draw's instance matrix when its matrices live in storage, else null. */
export function instanceMatrixOf(object: Object3D): Node<"mat4"> | null {
  return of(object) ? matrices.element(instance()) : null;
}

/** The colour of a draw whose instances have none: given one from the start, a draw's shader stays the same once they do. */
export const white = new StorageInstancedBufferAttribute(new Float32Array([1, 1, 1, 1]), 4);
/** One instance as it is, for an ImpostorMesh outside a Lod. */
export const ONE: DrawnInstances = { matrices: identityStorage, colors: white };
const colors = storage(white, "vec4", 0)
  .setName("lodInstanceColors")
  .setGroup(instanceGroup)
  .toReadOnly()
  .onObjectUpdate(({ object }) => of(object)?.instances.colors ?? white);
const colorStride = uniform(0, "uint").onObjectUpdate(({ object }) => {
  const colors = of(object)?.instances.colors;
  return Number(!!colors && colors !== white);
});

/**
 * Pass this draw's instance colour (white without colours) on through three's varying instanceColor, written in the
 * vertex stage: no varying of its own, of the 16 a vertex stage passes on every WebGPU device.
 */
export function passInstanceColor(): void {
  instanceColor.assign(colors.element(instance().mul(colorStride)).xyz);
}

/**
 * Place the geometry by its placement and the level's shared instance bindings, before its own deformation, as Three
 * does for InstancedMesh.
 */
export function placeInstances(builder: NodeBuilder): void {
  if (!of(builder.object)) return;
  const matrix = matrices.element(instance()).mul(placement);
  positionLocal.assign(matrix.mul(positionLocal).xyz);
  if (builder.geometry.hasAttribute("normal")) normalLocal.assign(transformNormal(normalLocal, matrix));
  if (builder.geometry.hasAttribute("tangent")) tangentLocal.assign(mat3(matrix).mul(tangentLocal));
  passInstanceColor();
}

// A shared uniform keeps the viewport in the same shader layout across materials.
const viewport = uniform(new Vector4())
  .setGroup(renderGroup)
  .onRenderUpdate(({ renderer }, self) => {
    if (!renderer) throw new Error("Lod: a fade needs its renderer");
    const target = drawnTarget(renderer);
    return target ? self.value.copy(target.viewport) : renderer.getViewport(self.value).multiplyScalar(renderer.getPixelRatio());
  });

/**
 * What an instance passes its pixels unchanged: its mask's offset in pixels and its signed fade. One varying holds both, as an impostor's card leaves few of the 16 a vertex stage passes on every WebGPU device.
 */
const passed = Fn((): Node<"vec3"> => {
  const pivot = cameraProjectionMatrix
    .mul(cameraViewMatrix)
    .mul(modelWorldMatrix)
    .mul(column(matrices.element(instance()), 3));
  // Bound the offset for meshes whose pivot crosses the eye or lies far outside the viewport.
  const ndc = clamp(pivot.xy.div(max(pivot.w, 1e-4)), -2, 2);
  const offset = ndc.mul(vec2(0.5, -0.5)).mul(viewport.zw).round();
  return varying(vec3(offset, fades.element(instanceIndex)), "vLodInstance").setInterpolation("flat");
})();

/** The levels share a screen-space mask anchored to the instance pivot, so a pan carries it with the object. */
export const keepsPixel = Fn((builder): Node<"bool"> => {
  const source = of(builder.object);
  if (!isImpostorMesh(builder.object) && !source?.slots) return bool(true);
  const f = passed.z;
  const d = dither(screenCoordinate.xy.sub(passed.xy));
  return select(f.greaterThanEqual(0), d.greaterThanEqual(f), d.lessThan(f.negate()));
});

/**
 * Whether this draw is too small for the shadow map being drawn: narrower than a texel
 * of an orthographic (directional light's) map, it would cover a texel centre only by
 * chance, flickering as it or the map moves. Only valid in a shadow map render.
 */
const tooSmallToCast = Fn((builder): Node<"bool"> => {
  const { object } = builder;
  const instance = instanceMatrixOf(object);
  // Neither a Lod's mesh nor an ImpostorMesh: never too small to cast.
  if (!instance) return bool(false);
  const diameter = maxScale(modelWorldMatrix.mul(instance)).mul(instanceRadius).mul(2);
  // projection[1][1] is 2 × zoom / (top - bottom)
  const texel = float(2).div(column(cameraProjectionMatrix, 1).y.mul(screenSize.y));
  return isOrthographic(cameraProjectionMatrix).and(diameter.lessThan(texel));
});

/** `position` in a shadow map render, or nothing (a point) when the draw is too small to cast. */
export const castPosition = (position: Node<"vec3">): Node<"vec3"> => select(tooSmallToCast(), vec3(0), position);
