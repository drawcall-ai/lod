import {
  Box3,
  Color,
  DefaultLoadingManager,
  Frustum,
  InstancedBufferAttribute,
  Matrix4,
  Object3D,
  Sphere,
  type Camera,
  type Intersection,
  type LoadingManager,
  type Raycaster,
  type Renderer,
} from "three/webgpu";
import { at } from "./at.js";
import { disposeCopies } from "./dispose.js";
import { EncodedLevels, emptyLevels, levelsFrom, type LodLevel, type ThresholdedLevel } from "./levels/index.js";
import { FADE } from "./levels/draw.js";
import type { DrawnInstances } from "./levels/fade.js";
import { levelsInUse, levelsToLoad } from "./levels/load.js";
import { LodLevelLoadManager, type LodEventMap } from "./levels/manager.js";
import { deviceOf, inShadowMap } from "./levels/renderer.js";
import { isRenderer, isStorageInstanced, sameClass } from "./three.js";
import { WIND, type Breeze } from "./wind/sway.js";
import { frustumIn, localCamera, shownBy, type LocalCamera } from "./instanced/camera.js";
import { Areas, ClusterView, measuredBox, type LodCluster } from "./instanced/clusters.js";
import { cullIn, emptyCull, type CullDistance } from "./instanced/cull.js";
import { Instances, measure } from "./instanced/instances.js";
import { MeshesByLevel, type Drawing } from "./instanced/levels.js";
import { InstanceLists, sortDue } from "./instanced/sort.js";
import { instanceLevel } from "./instanced/measure.js";
import { drawInstances, freeMesh } from "./instanced/meshes.js";
import { raycastInstances } from "./instanced/raycast.js";
import { Sentinel } from "./instanced/sentinel.js";
import { InstanceShape } from "./instanced/shape.js";

/**
 * Copies of one object at levels of detail, driven like a three InstancedMesh: `instanceMatrix`, `instanceColor`,
 * `count` and `boundingBox`, and `clusters` to cull and choose levels by. `new Lod(levels)` is one object at the Lod's
 * own transform. Each copy draws the level for its height on screen (see `LodLevel`), switching with dithered fades.
 *
 * The attributes are assignable. A CPU attribute's edits draw once its `needsUpdate` is set (within its update ranges,
 * which the Lod takes and clears), as an InstancedMesh's do; edits made before the Lod first draws need no
 * `needsUpdate`. A StorageInstancedBufferAttribute, such as one the app's compute pass writes, is read in place, every
 * frame; a storage colour holds four floats per instance. A matrix of scale 0 draws nothing. Instance matrices may
 * scale arbitrarily; the Lod's own transform and its parents should scale uniformly.
 *
 * Each camera, a shadow map's included, draws the instances in its frustum and loads the levels they can need, judged
 * by the instances' bounds: per cluster, its box and scales, and then only the clusters' instances draw; without
 * clusters, `boundingBox` around the first `count` instances, else what the CPU measures of a CPU instanceMatrix. Where
 * a cluster or a storage instanceMatrix has no box, the GPU alone culls them, and tells the Lod a few frames later which
 * levels they need. Nothing draws until the coarsest level that draws something has loaded; from then on the nearest
 * loaded coarser level stands in for a missing one.
 *
 * It draws with the first renderer that draws it, three's WebGPURenderer on its WebGPU backend with
 * `indirect-first-instance`; that renderer's first frame draws nothing of it, and another renderer drawing it is its
 * error. A nested render with a camera that the outer render also draws with replaces that camera's instances, so
 * exclude the Lod from it with camera layers.
 *
 * Levels draw with copies of their meshes, children of the Lod on its layers, each with its template's renderOrder,
 * castShadow and receiveShadow; the Lod sets their `visible`, so hide the Lod itself. Levels hold static meshes with node
 * materials or supported built-in ones: skinned meshes, InstancedMeshes, lines, points, sprites, LODs and
 * ShaderMaterials are refused. Build a new Lod after adding or moving meshes within a level.
 */
export class Lod extends Object3D<LodEventMap> {
  /** Multiplies every measured height: below 1, cheaper levels take over sooner. */
  static quality = 1;
  /** Share of a level's range its fade spans: from `maxPixels × (1 - fade)` up to its `maxPixels`, the finer level draws too. */
  static readonly fade = FADE;

  readonly isLOD = true;
  readonly isLod = true;
  /** Has three call `update` as it renders. */
  readonly autoUpdate = true;
  /** Draw only this level, without fades, once the coarsest level that draws something has loaded. */
  forceLevel: number | null = null;
  /** The levels, each `object` the template its level meshes are made from while it is loaded (never in the scene). */
  readonly levels: ThresholdedLevel[] = [];
  /** Thins the instances out with distance from a camera, in every camera; null draws them at any distance. */
  cullDistance: CullDistance | null = null;
  /** 16 floats per instance: a CPU InstancedBufferAttribute (identities to start with) or a storage one. */
  instanceMatrix: InstancedBufferAttribute;
  /** RGB per instance, white without: three floats on the CPU, four in a storage attribute. */
  instanceColor: InstancedBufferAttribute | null = null;
  /** How many of `instanceMatrix`'s instances draw. */
  count: number;
  /** Bounds every instance at every level, in the Lod's space (see `computeBoundingBox`); measured when null. */
  boundingBox: Box3 | null = null;
  /** Disjoint ranges of instances, which cull and choose levels apart where they have a box; clipped to `count`. */
  clusters: LodCluster[] | undefined = undefined;
  /**
   * Set after editing `clusters` in place, the array or a cluster, as three's `needsUpdate`: the next update takes
   * them in and clears it. Assigning a new array needs no flag.
   */
  clustersNeedUpdate = false;

  /**
   * Gets an item while the Lod is `pending`, for a host that waits on its loads to render meanwhile. An item starts on
   * the manager assigned then. A Lod its renderer rendered around for a frame without updating it, such as a hidden one,
   * ends its item until its next update.
   */
  manager: LoadingManager = DefaultLoadingManager;

  /** The levels as they were given, which a copy is made from. */
  private inputs: readonly LodLevel[] = [];
  /** What it is made of for its levels, which a copy makes anew. */
  private built: Built;
  private disposed = false;
  private readonly instances = new Instances();
  /** What the level meshes draw. */
  private readonly drawn: DrawnInstances;
  /** Around every instance: what every level mesh is culled and boxed by. */
  private readonly bounds = { sphere: new Sphere(), box: new Box3() };
  /** The clusters as the CPU tests them. */
  private readonly areas = new Areas();
  private readonly frustum = new Frustum();
  private readonly view = new ClusterView();
  /** What `cullIn` writes cullDistance into, in this Lod's space. */
  private readonly cull = emptyCull();
  private readonly sentinel: Sentinel;
  /** Whether the instances were taken in whole, every edit marked or not, once a renderer drew the Lod. */
  private takenWhole = false;

  /** `levels[0]` is the source; empty only as the target of `copy`. `count` instances, at the Lod's origin to start with. */
  constructor(levels: readonly LodLevel[], count = 1) {
    super();
    if (!Number.isInteger(count) || count < 0) throw new RangeError(`Lod: count must be a nonnegative integer, not ${count}`);
    this.count = count;
    this.instanceMatrix = identities(count);
    this.instances.refresh(this, false);
    this.drawn = { matrices: this.instances.matrixStorage, colors: this.instances.colorStorage };
    this.sentinel = new Sentinel(this.bounds, this.layers, (renderer) => this.built.loads.guard(() => void this.see(renderer)));
    this.add(this.sentinel);
    this.built = this.init(levels);
    this.refresh();
  }

  /**
   * Whether levels a camera needs were missing, compiling or fading in when it last rendered: once false, that frame
   * showed the Lod complete. Never while it is hidden or in no Scene, as no camera waits for it then. What instances
   * without a box need, it knows as of a few frames before.
   */
  get pending(): boolean {
    return this.built.loads.pending;
  }

  /** What first failed of fetching, decoding, preparing or drawing, also reported on the manager; the loaded levels still draw. */
  get error(): Error | undefined {
    return this.built.loads.error;
  }

  /**
   * How long, in ms, a deferred level whose `unload` takes it back stays loaded once no camera nor shadow map draws it
   * and no camera needs it, before the Lod unloads it, to load it again once a camera needs it: 5000 by default,
   * Infinity keeps every level loaded. The coarsest level that draws something never unloads, nor does a level without
   * an `unload`, until the Lod is disposed. Keep it longer than the longest gap between renders of any camera drawing
   * the Lod: a level only a rarely rendered camera draws otherwise unloads between its renders and loads again.
   */
  get unloadAfter(): number {
    return this.built.loads.usage.unloadAfter;
  }
  set unloadAfter(ms: number) {
    if (!(ms >= 0)) throw new RangeError(`Lod: unloadAfter must be a nonnegative number of ms, not ${ms}`);
    this.built.loads.usage.unloadAfter = ms;
  }

  setMatrixAt(index: number, matrix: Matrix4): this {
    matrix.toArray(this.instanceMatrix.array, index * 16);
    return this;
  }

  getMatrixAt(index: number, matrix: Matrix4): Matrix4 {
    return matrix.fromArray(this.instanceMatrix.array, index * 16);
  }

  /** Write instance `index`'s colour, making a white `instanceColor` for every instance first if there is none. */
  setColorAt(index: number, color: Color): this {
    this.instanceColor ??= new InstancedBufferAttribute(new Float32Array(this.instanceMatrix.count * 3).fill(1), 3);
    color.toArray(this.instanceColor.array, index * this.instanceColor.itemSize);
    return this;
  }

  /** Instance `index`'s colour: white without `instanceColor`. */
  getColorAt(index: number, color: Color): Color {
    const colors = this.instanceColor;
    return colors ? color.fromArray(colors.array, index * colors.itemSize) : color.setRGB(1, 1, 1);
  }

  /**
   * Set `boundingBox` around the first `count` instances at every level and its sway, from a CPU instanceMatrix as it
   * is now; the CPU cannot read a storage one.
   */
  computeBoundingBox(): void {
    if (isStorageInstanced(this.instanceMatrix))
      throw new Error("Lod.computeBoundingBox: the CPU cannot read a storage instanceMatrix: set boundingBox or clusters");
    this.boundingBox = measuredBox(measure(this.instanceMatrix, this.count, null), this.built.shape, this.boundingBox ?? new Box3());
  }

  /** What this Lod is made of for `inputs`: its levels, their meshes and their loading. */
  private init(inputs: readonly LodLevel[]): Built {
    const shape = new InstanceShape(inputs);
    const empty = emptyLevels(inputs);
    const lists = new InstanceLists(((1 << inputs.length) - 1) & ~empty, this.drawn, (error) => this.built.loads.report(error));
    const drawing = { shape, lists, drawn: this.drawn };
    this.inputs = inputs;
    if (inputs.length > 0) this.levels.push(...levelsFrom(inputs, "Lod"));
    const encoded = new EncodedLevels(this.levels, empty, "Lod");
    const drawFor = (renderer: unknown, camera: Camera) => this.built.loads.guard(() => sortDue(this.see(renderer), camera));
    const meshes = new MeshesByLevel(this, this.levels, drawing, this.bounds, drawFor);
    // Its sorts show them.
    meshes.show(0);
    const loads = new LodLevelLoadManager(
      this,
      `Lod ${this.uuid}`,
      inputs,
      encoded.get(null, true),
      (level, loaded) => meshes.prepare(level, loaded),
      (level) => meshes.of(level),
      (level) => meshes.remove(level),
    );
    return { ...drawing, meshes, loads, encoded };
  }

  /** `renderer`, which three hands a mesh's draw, draws the Lod (see `LodLevelLoadManager.see`): it, once checked. */
  private see(renderer: unknown): Renderer {
    if (!isRenderer(renderer)) throw new Error("Lod: three drew a mesh of it with no renderer");
    this.built.loads.see(renderer);
    return renderer;
  }

  /** Sway in `breeze` (see `Wind.apply`). */
  [WIND](breeze: Breeze, amplitude: number, anchorY?: number): void {
    const { loads, shape, meshes } = this.built;
    if (loads.renderer) throw new Error("Lod: apply wind before the first render");
    if (shape.sway) throw new Error("Lod: wind is already applied");
    shape.wind(breeze, amplitude, anchorY);
    meshes.sway();
    this.refresh();
  }

  /** Take in the instances as they are now, so that its level meshes bound them (see Box3.setFromObject), then update the world matrices. */
  override updateMatrixWorld(force?: boolean): void {
    if (!this.disposed && this.levels.length > 0) this.built.loads.guard(() => this.refresh());
    super.updateMatrixWorld(force);
  }

  /** Called by three as it renders the Lod with `camera`, a shadow map's included. What fails is reported (see `error`). */
  update(camera: Camera): void {
    if (this.disposed || this.levels.length === 0) return;
    // A shadow map draws nothing of a Lod whose levels cast nothing; one not loaded yet may.
    const shadow = inShadowMap(this);
    if (shadow && !this.levels.some(({ object }, i) => !object || this.built.meshes.of(i).some((mesh) => mesh.castShadow))) return;
    this.built.loads.guard(() => {
      const { renderer } = this.built.loads;
      this.sentinel.visible = renderer === null;
      if (renderer) this.sort(renderer, camera, shadow);
    });
  }

  /** Take in the attributes, clusters and cullDistance as they are now, and bound the instances. */
  private refresh(): void {
    const { meshes, shape } = this.built;
    const whole = !this.takenWhole && this.built.loads.renderer !== null;
    this.takenWhole ||= whole;
    this.instances.refresh(this, whole);
    const matrices = this.instances.matrixStorage;
    const colors = this.instances.colorStorage;
    if (matrices !== this.drawn.matrices || colors !== this.drawn.colors) {
      this.drawn.matrices = matrices;
      this.drawn.colors = colors;
      drawInstances(meshes.all(), this.drawn);
    }
    this.areas.take(this, this.instances.measured, shape, this.bounds);
    this.clustersNeedUpdate = false;
    this.sentinel.place();
  }

  /** Sort for `camera`, a shadow map's when `shadow`, drawn by `renderer`. */
  private sort(renderer: Renderer, camera: Camera, shadow: boolean): void {
    const { loads, shape, lists, encoded, meshes } = this.built;
    this.refresh();
    const limit = deviceOf(renderer).limits.maxStorageBufferBindingSize;
    const bytes = this.instanceMatrix.count * 64;
    if (bytes > limit)
      throw new RangeError(
        `Lod: its instanceMatrix of ${this.instanceMatrix.count} instances takes ${bytes} bytes, more than the device's storage binding of ${limit} bytes: split the instances across Lods, or raise maxStorageBufferBindingSize in the renderer's requiredLimits`,
      );
    const local = this.localCamera(camera, renderer, shadow);
    const cull = cullIn(this.cullDistance, this.matrixWorld, this.cull);
    const frustum = frustumIn(this.frustum, camera, this.matrixWorld);
    const { view } = this;
    view.see(this.areas, this, this.instances.measured, shape, frustum, local, cull);
    const { levels } = local;
    const heights = encoded.heights(levels);
    // What instances without a box want the GPU tells as it draws them, unless they draw nothing at any height they can have.
    const asks = this.areas.unbounded && (levelsToLoad(view.seen, heights) & ~levels.empty) !== 0;
    const told = asks ? lists.wanted(camera) : 0;
    const wanted = levelsToLoad(view.heights, heights) | (told ?? 0) | (asks ? 1 << levels.coarsest : 0);
    // A shadow map draws from the levels its scene's cameras loaded.
    loads.request(camera, shadow ? 0 : wanted, shadow || told !== null, shadow);
    lists.prune(camera, (other) => loads.rendering(other));
    const { progress } = loads;
    const inUse = asks && told !== null ? levelsInUse(wanted, loads.loaded, levels) | levelsInUse(wanted, loads.before, levels) | levels.empty : ~0;
    // A draw of no instances costs time too, so a camera draws from the levels in use alone. A shadow map may be redrawn so
    // seldom that what the GPU told is long past.
    const drawable = shadow ? ~0 : inUse;
    const [loaded, before] = [loads.loaded & drawable, loads.before & drawable];
    // Three projects this Lod's children for the camera after this update.
    const { shown, only } = shownBy(view.seen, levels, encoded, { loaded, before, progress });
    // A shadow map uses the levels it casts with; what a camera uses, its manager counts as it requests them.
    if (shadow) loads.usage.use(shown & inUse & meshes.casting());
    meshes.show(shown);
    if (!shown) return;
    lists.sort(renderer, camera, {
      ...local,
      cull,
      loaded,
      before,
      progress,
      source: shape.source,
      reach: shape.reach,
      frustum,
      view,
      onlyLevel: only,
      asks,
      version: this.instances.version,
    });
  }

  /** `camera` in this Lod's space, drawn by `renderer` (see `localCamera`). */
  private localCamera(camera: Camera, renderer: Renderer, shadow: boolean): LocalCamera {
    const { loads, encoded } = this.built;
    return localCamera(camera, loads.heightOf(camera, renderer, shadow), this.matrixWorld, encoded, this.forceLevel, Lod.quality);
  }

  /**
   * The level that draws most of instance `index`'s pixels for `camera` from where it is now, with the levels loaded
   * now and no arrival under way (see `drawnLevel`); null at scale 0, thinned out by `cullDistance`, or while no level
   * it could draw is loaded. From the CPU instanceMatrix as it is, edits not yet drawn included; the CPU cannot read a
   * storage one. It measures with the renderer drawing the Lod, so it throws before one has drawn it. Pass the camera
   * that draws, whose height in pixels it measures at: while WebXR presents, `renderer.xr.getCamera()`, not the app's
   * camera or one eye's.
   */
  getLevelAt(index: number, camera: Camera): number | null {
    const { renderer } = this.built.loads;
    if (!renderer) throw new Error("Lod.getLevelAt: render the Lod first: it measures with the renderer drawing it");
    if (isStorageInstanced(this.instanceMatrix)) throw new Error("Lod.getLevelAt: the CPU cannot read a storage instanceMatrix");
    if (!Number.isInteger(index) || index < 0 || index >= this.count)
      throw new RangeError(`Lod.getLevelAt: ${index} is not one of its ${this.count} instances`);
    const cull = cullIn(this.cullDistance, this.matrixWorld, this.cull);
    const local = this.localCamera(camera, renderer, inShadowMap(this));
    return instanceLevel(this.instanceMatrix.array, index * 16, cull, local, this.built.shape.source, this.built.loads.loaded);
  }

  /**
   * Hits the instances as an InstancedMesh does, `instanceId` telling which, on the finest level loaded that draws
   * something, whatever level each draws: an impostor's box while no mesh is loaded. Instances are hit at rest, without
   * wind, and only those of a CPU instanceMatrix: the CPU cannot read a storage one.
   */
  override raycast(raycaster: Raycaster, intersects: Intersection[]): void {
    const { meshes, shape } = this.built;
    if (!isStorageInstanced(this.instanceMatrix))
      raycastInstances(this, meshes.finest, shape.rest, this.instanceMatrix.array, this.count, raycaster, intersects);
  }

  /**
   * Copies `source`'s levels, instances and settings into this Lod without levels (it throws otherwise); the copy
   * shares geometry and textures with `source`, and holds copies of its attributes and clusters. Storage attributes
   * cannot be copied: their instances live on the GPU.
   */
  override copy(source: Lod): this {
    if (this.levels.length > 0) throw new Error("Lod.copy: copy into a Lod without levels");
    const { instanceMatrix, instanceColor } = source;
    if (isStorageInstanced(instanceMatrix) || (instanceColor && isStorageInstanced(instanceColor)))
      throw new Error("Lod.copy: a storage attribute's instances live on the GPU and cannot be copied");
    const inputs = source.inputs.map((input, i) => ({ ...input, maxPixels: at(source.levels, i).maxPixels }));
    super.copy(source, false);
    this.instanceMatrix = new InstancedBufferAttribute(instanceMatrix.array.slice(), 16);
    this.instanceColor = instanceColor && new InstancedBufferAttribute(instanceColor.array.slice(), 3);
    this.count = source.count;
    this.boundingBox = source.boundingBox?.clone() ?? null;
    this.clusters = source.clusters?.map((cluster) => ({ ...cluster, boundingBox: cluster.boundingBox?.clone() }));
    this.cullDistance = source.cullDistance && { ...source.cullDistance };
    this.forceLevel = source.forceLevel;
    this.manager = source.manager;
    this.built.meshes.dispose();
    this.built.lists.dispose();
    this.built.loads.dispose(() => {});
    this.built = this.init(inputs);
    this.built.loads.usage.unloadAfter = source.unloadAfter;
    const { sway } = source.built.shape;
    if (sway) this[WIND](sway.breeze, sway.amplitude, sway.shape.y);
    this.refresh();
    return this;
  }

  override clone(): this {
    const clone = new Lod([], 0).copy(this);
    if (!sameClass(this, clone)) throw new Error("Lod.clone: a subclass must override clone");
    return clone;
  }

  /**
   * Release its buffers and what it made of its levels, once nothing it prepares or compiles still uses them, and give
   * each object a load made back to its level's `unload`. Objects you give, its attributes among them, and those a load
   * without an `unload` makes are yours to dispose; CachedLodLoader frees its own (see `CachedLodLoader.loadAsync`). The
   * GPU buffers it drew their geometries with, and what three keeps of the meshes it drew them with, this Lod among it,
   * go only once those geometries are disposed.
   */
  override dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    super.dispose();
    this.sentinel.removeFromParent();
    freeMesh(this.sentinel);
    this.built.loads.dispose(() => {
      this.built.meshes.dispose();
      this.built.lists.dispose();
      this.instances.dispose();
      for (const { object } of this.levels) if (object) disposeCopies(object);
    });
  }
}

/** What a Lod is made of for its levels: what its meshes draw with, and its loading. */
interface Built extends Drawing {
  readonly meshes: MeshesByLevel;
  readonly loads: LodLevelLoadManager;
  /** The levels as levelsToDraw reads them. */
  readonly encoded: EncodedLevels;
}

/** A CPU instanceMatrix of `count` identities. */
function identities(count: number): InstancedBufferAttribute {
  const array = new Float32Array(count * 16);
  for (let i = 0; i < count; i++) array.set(IDENTITY, i * 16);
  return new InstancedBufferAttribute(array, 16);
}

const IDENTITY = new Matrix4().elements;
