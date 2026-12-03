import type { Camera, Object3D, Object3DEventMap, Renderer } from "three/webgpu";
import type { d } from "typegpu";
import { nextTask } from "../task.js";
import { isObject3D, isScene, rootOf } from "../three.js";
import { compilerOf, type CompileFor } from "./compile/index.js";
import { encodeMapsAsync } from "../blocks/swap.js";
import { CameraRenders } from "./cameras.js";
import type { RenderContext } from "./compile/contexts.js";
import { callEach } from "../each.js";
import { has, type DrawLevels } from "./draw.js";
import { levelsInUse } from "./load.js";
import { LevelUsage } from "./usage.js";
import type { LodLevel } from "./index.js";
import { LoadingItem } from "./item.js";
import { CameraRequests } from "./requests.js";
import { ContextCompiles } from "./compiles.js";
import { checkRenderer } from "./renderer.js";

/** How long an arriving level fades in for, over what drew in its place. */
export const ARRIVAL_MS = 200;

export interface LodEventMap extends Object3DEventMap {
  /** A compiled level has joined the loaded levels, or levels were unloaded. */
  levelschange: {};
  /** Fetch, decode, or GPU preparation failed; the loaded levels still draw. */
  levelserror: { error: Error };
}

/** What a Lod makes of a level's loaded object: `object` compiles, then joins the loaded levels or is discarded. */
export interface PreparedLevel {
  object: Object3D;
  /** The level joins the loaded levels: it draws from now on. */
  join(): void;
  /** The compile failed, or the Lod was disposed meanwhile: free what preparing made. */
  discard(): void;
}

/** The level a load makes, while it runs and once it has made it or failed. */
interface Loading {
  promise: Promise<Object3D>;
  object?: Object3D;
  error?: Error;
}

/**
 * Loads a Lod's levels as its cameras request them, never blocking a render. The coarsest level that
 * draws something loads first, as nothing draws before it has (see levelsToDraw); the other levels a camera wants
 * start loading once it has loaded. A level's load runs once while the level stays loaded; once the render that asked
 * for it has ended, the Lod prepares it (`prepare`), it compiles for the render context of every camera rendering the
 * Lod and joins the loaded levels. Levels join only between arrivals, each of which fades in for ARRIVAL_MS from the
 * levels loaded `before` it.
 * Each render context seen for the first time compiles in the background every loaded level that draws something,
 * given ones included, that no camera rendering the Lod wants: three skips a draw whose pipeline a compileAsync is
 * still building, in any context that shares it, so a level a camera may draw now builds as it first draws instead.
 * Levels unload as `unloadUnused` says.
 *
 * A Lod draws with the first renderer that draws one of its meshes (see `see`), whose renders it learns its cameras
 * from. Once one has, it holds an item on its LoadingManager while anything a camera wants is missing, compiling or
 * arriving.
 */
export class LodLevelLoadManager {
  /** The bits of the levels that draw: given ones from the start, deferred ones once loaded and compiled. */
  loaded = 0;
  /** The bits loaded before the latest arrival (see `progress`). */
  before = 0;
  /** The first failure; it stops further loading. */
  error: Error | undefined;
  /** Whether a renderer has drawn the Lod: its shaders are being or have been built. */
  started = false;
  /** When each level was last in use, which decides when it unloads (see `unloadUnused`). */
  readonly usage: LevelUsage;
  /** Whether a camera has asked for levels since the Lod was bound: until then it is pending. */
  private requested = false;
  /** Its item on a LoadingManager. */
  readonly item: LoadingItem;

  /** The order levels load in: the coarsest level that draws something first, then coarse to fine. */
  private readonly order: number[];
  /** When the latest arrival began. */
  private arrival: number | undefined;
  /** Compiled levels waiting for the arrival under way to end. */
  private readonly ready = new Map<number, PreparedLevel>();
  /** Levels being prepared and compiled to join the loaded ones. */
  private readonly arriving = new Map<number, Promise<void>>();
  /** The background compiles of loaded levels, per render context. */
  private readonly compiles: ContextCompiles;
  /** Per level, its load once started, until the level is unloaded. */
  private readonly loads = new Map<number, Loading>();
  /** What renders told of the cameras that drew the Lod. */
  private readonly seen = new CameraRenders();
  private disposed = false;
  /** What `LodLevel.hold` answered, each called once the Lod is disposed. */
  private readonly releases: (() => void)[];
  /** The renderer drawing the Lod and what the cameras rendering it there asked for, once one drew it (see `see`). */
  private bound: { readonly renderer: Renderer; readonly requests: CameraRequests } | null = null;

  constructor(
    private readonly lod: Object3D<LodEventMap>,
    /** The LoadingManager item's name, which errors name too: the kind of Lod and its uuid. */
    private readonly name: string,
    /** The levels as the Lod was given them: it holds them (see `LodLevel.hold`) until it is disposed. */
    private readonly levels: readonly LodLevel[],
    /** The levels as levelsToDraw reads them: which draw nothing, the coarsest that draws something, and stand-ins. */
    private readonly drawLevels: d.Infer<typeof DrawLevels>,
    private readonly prepare: (level: number, loaded: Object3D) => PreparedLevel,
    /** What draws a loaded level, compiled for each render context it is wanted in. */
    private readonly drawnBy: (level: number) => readonly Object3D[],
    /** Take a loaded level's meshes out of the Lod and free them, with what the Lod made of its object. */
    private readonly remove: (level: number) => void,
  ) {
    this.loaded = this.before = levels.reduce((bits, level, i) => (level.object ? bits | (1 << i) : bits), 0);
    const { coarsest } = drawLevels;
    this.order = levels.length === 0 ? [] : [coarsest, ...[...levels.keys()].reverse().filter((level) => level !== coarsest)];
    this.usage = new LevelUsage(levels.length);
    this.releases = [...new Set(levels.flatMap(({ hold }) => (hold ? [hold] : [])))].map((hold) => hold());
    this.compiles = new ContextCompiles(
      (context, bits) => this.compileLevels(context, bits),
      (error) => this.report(error),
    );
    this.item = new LoadingItem(name);
  }

  /** How far the latest arrival has faded in, in [0, 1]: 1 once it has. */
  get progress(): number {
    if (this.arrival === undefined) return 1;
    return Math.min((performance.now() - this.arrival) / ARRIVAL_MS, 1);
  }

  /** The renderer drawing the Lod: the first that drew one of its meshes; null before. */
  get renderer(): Renderer | null {
    return this.bound?.renderer ?? null;
  }

  /**
   * `renderer` draws one of the Lod's meshes, as three tells a mesh but not a LOD's `update`: the first binds the Lod
   * to it, once checked to draw it; another throws.
   */
  see(renderer: Renderer): void {
    if (this.bound) {
      if (renderer !== this.bound.renderer) throw new Error(`${this.name}: another renderer than the first that drew it drew it`);
      return;
    }
    checkRenderer(renderer, this.name);
    this.bound = { renderer, requests: new CameraRequests(renderer, this.seen) };
    this.started = true;
    // Its first frame drew nothing of it: it holds its item until the next asks for what its cameras need.
    this.sync();
  }

  /** Whether `camera` still renders the Lod (see `CameraRequests.rendering`). */
  rendering(camera: Camera): boolean {
    return this.bound?.requests.rendering(camera) ?? false;
  }

  get pending(): boolean {
    if (this.disposed || this.error || !this.bound) return false;
    if (!this.requested) return true;
    const { requests } = this.bound;
    if (this.arriving.size > 0 || this.ready.size > 0 || (requests.needed() & ~this.loaded) !== 0) return true;
    return this.compiles.running(requests);
  }

  /**
   * `camera`, a shadow map's when `shadow`, wants the levels of the bits `wanted` (see levelsToLoad) in an update once
   * the Lod is bound to a renderer (see `see`): load what is missing, and answer the bits of the levels loaded now. Outside a
   * Scene a missing level is an error, as no render of it would load it.
   */
  request(camera: Camera, wanted: number, shadow: boolean): number {
    const scene = rootOf(this.lod);
    if (this.disposed || this.error) return this.loaded;
    if (!isScene(scene)) {
      if ((wanted & ~this.loaded) !== 0) throw new Error(`${this.name}: render a Scene that holds it to load the levels it needs`);
      return this.loaded;
    }
    this.item.touch();
    const { requests } = this.boundOrThrow();
    this.requested = true;
    const frame = requests.set(scene, camera, wanted, shadow);
    this.load(requests, camera, shadow, frame);
    this.sync();
    return this.loaded;
  }

  /**
   * The height `camera`, a shadow map's when `shadow`, draws at with `renderer` (see CameraRenders.heightOf), which
   * levels are chosen at.
   */
  heightOf(camera: Camera, renderer: Renderer, shadow: boolean): number {
    return this.seen.heightOf(camera, renderer, shadow);
  }

  /** The renderer drawing the Lod and its cameras' requests: known once it drew the Lod, before anything loads. */
  private boundOrThrow(): { readonly renderer: Renderer; readonly requests: CameraRequests } {
    if (!this.bound) throw new Error(`${this.name}: no renderer has updated it`);
    return this.bound;
  }

  /** What compiles for `cameras` are for: the shadow maps they drew, and the targets disposed. */
  private compileFor(cameras: Camera[]): CompileFor {
    return { shadows: this.seen.shadowsOf(cameras), isDisposed: (target) => this.seen.isDisposed(target) };
  }

  /**
   * Load what the cameras still rendering the Lod want, in `order`, compile for `camera`'s render context every loaded
   * level that draws something, none of them wants and is not yet compiled for it, and prepare the levels that have
   * loaded. `shadow` is whether a shadow map renders it, in the renderer's `frame`.
   */
  private load(requests: CameraRequests, camera: Camera, shadow: boolean, frame: number | null): void {
    const needed = requests.needed();
    const { coarsest } = this.drawLevels;
    const coarsestLoaded = has(this.loaded, coarsest) || this.loads.get(coarsest)?.object !== undefined;
    for (const level of this.order) {
      const { load } = this.levelAt(level);
      // A level given with its object never loads.
      if (!load || !has(needed, level) || has(this.loaded, level) || this.loads.has(level)) continue;
      if (!coarsestLoaded && level !== coarsest) continue;
      this.start(level, load);
    }
    // What draws never changes halfway through a frame: once a camera updated the Lod in it, its indirect draws among
    // them, a shadow map rendered later joins nothing. The camera's next update does; a Lod only shadow
    // maps update joins in theirs.
    if (!shadow || requests.cameraFrame !== frame) {
      this.join();
      this.unloadUnused(needed);
    }
    const context = this.seen.contextOf(camera);
    if (!context) return;
    this.compiles.compile(context, this.compiles.claim(context, this.loaded & ~this.drawLevels.empty & ~needed));
    const missing = needed & ~this.loaded;
    for (const level of this.order) {
      if (!has(missing, level) || !this.loads.get(level)?.object || this.arriving.has(level) || this.ready.has(level)) continue;
      this.arrive(level, context);
    }
  }

  /** Run level `level`'s `load`, holding the object it makes. */
  private start(level: number, load: () => Promise<Object3D>): void {
    const entry: Loading = {
      promise: Promise.resolve()
        .then(load)
        .then((object) => {
          if (!isObject3D(object)) throw new Error(`${this.name}: level ${level}'s load must return an Object3D`);
          entry.object = object;
          return object;
        })
        .catch((error: unknown) => {
          entry.error = error instanceof Error ? error : new Error(`${this.name}: level ${level} failed to load`, { cause: error });
          throw entry.error;
        }),
    };
    this.loads.set(level, entry);
    void entry.promise.catch((error: unknown) => this.report(error));
  }

  private levelAt(level: number): LodLevel {
    const found = this.levels[level];
    if (!found) throw new Error(`${this.name}: no level ${level}`);
    return found;
  }

  /** Compile the loaded levels of `bits` for `context`: a background compile (see ContextCompiles). */
  private async compileLevels(context: RenderContext, bits: number): Promise<void> {
    // A context whose target was disposed meanwhile is dropped: compiling would revive the target.
    if (this.disposed || !this.seen.holds(context)) return;
    const objects = this.order.filter((level) => has(bits, level)).flatMap((level) => this.drawnBy(level));
    const { renderer, requests } = this.boundOrThrow();
    const compileFor = this.compileFor(requests.cameras());
    await Promise.all(objects.map((object) => compilerOf(renderer).compileAsync(object, context, compileFor)));
  }

  /**
   * Prepare `level` once the render that asked for it has ended, if a camera still wants it then, and compile it for
   * the render context of every camera still rendering the Lod, `context` among them, to join the loaded levels: a
   * slow level never holds another's, and no camera draws it uncompiled.
   */
  private arrive(level: number, context: RenderContext): void {
    // A render runs within one task: the next starts after it has ended.
    const done = nextTask()
      .then(async () => {
        const object = this.loads.get(level)?.object;
        const { renderer, requests } = this.boundOrThrow();
        if (this.disposed || !object || !has(requests.needed(), level)) return;
        const cameras = requests.cameras();
        // Contexts whose targets were disposed meanwhile are dropped. A camera that starts rendering the Lod while it
        // arrives draws it with pipelines built in that frame.
        const seen = [context, ...cameras.flatMap((camera) => this.seen.contextOf(camera) ?? [])];
        const contexts = new Set(seen.filter((other) => this.seen.holds(other)));
        for (const other of contexts) this.compiles.claim(other, 1 << level);
        // Before its materials are copied: every copy then holds the blocks.
        await encodeMapsAsync(object, renderer);
        const prepared = this.prepare(level, object);
        try {
          const compileFor = this.compileFor(cameras);
          await Promise.all([...contexts].map((other) => compilerOf(renderer).compileAsync(prepared.object, other, compileFor)));
        } catch (error) {
          prepared.discard();
          throw error;
        }
        if (this.disposed) return prepared.discard();
        this.ready.set(level, prepared);
      })
      .catch((error: unknown) => this.report(error))
      .finally(() => {
        this.arriving.delete(level);
        this.join();
      });
    this.arriving.set(level, done);
  }

  /** Let compiled levels join the loaded ones, between arrivals: what draws never changes halfway through a fade. */
  private join(): void {
    if (this.disposed || this.ready.size === 0 || this.progress < 1) return;
    this.before = this.loaded;
    for (const [level, prepared] of this.ready) {
      prepared.join();
      this.loaded |= 1 << level;
    }
    this.ready.clear();
    this.arrival = performance.now();
    this.changed();
  }

  /** Tell the Lod's listeners, once this task is done, that its levels changed. */
  private changed(): void {
    queueMicrotask(() => {
      if (!this.disposed) this.lod.dispatchEvent({ type: "levelschange" });
    });
  }

  /**
   * The counterpart of `join`, which changes the loaded levels as it does.
   * Unload each level with an `unload` out of use for `unloadAfter` ms (see `usage`), the cameras now needing the levels
   * of `needed` (see `levelsInUse`): its meshes leave the Lod, which gives the object its load made back to `unload`.
   * What draws stays as it is: nothing unloads while a level fades in, as the fade draws the levels loaded before it,
   * nor while a background compile, which may compile a level that no camera wants, runs.
   */
  private unloadUnused(needed: number): void {
    // A camera draws a missing level's stand-in this update too, before it tells what it drew.
    const used = levelsInUse(needed, this.loaded, this.drawLevels);
    this.usage.use(used);
    if (this.progress < 1 || !this.compiles.idle()) return;
    let unloaded = 0;
    const unloads: (() => void)[] = [];
    for (const [level, { object }] of this.loads) {
      const { unload } = this.levelAt(level);
      // A level ready to join is skipped too: an arrival may have ended since `join` read its progress.
      if (!unload || !object || has(used, level) || this.arriving.has(level) || this.ready.has(level)) continue;
      if (!this.usage.unused(level)) continue;
      this.loads.delete(level);
      if (has(this.loaded, level)) {
        this.remove(level);
        unloaded |= 1 << level;
      }
      unloads.push(() => unload(object));
    }
    if (unloaded !== 0) {
      this.loaded &= ~unloaded;
      this.before &= ~unloaded;
      this.compiles.forget(unloaded);
      this.changed();
    }
    // Last, once the Lod is consistent without them: an `unload` may throw.
    callEach(unloads);
  }

  /**
   * Hold the item while levels a camera wants are missing, compiling or arriving, and end it once they are done, so a host waiting for its LoadingManager renders its cameras complete. Called at
   * the end of each request.
   */
  private sync(): void {
    this.item.sync(this.renderer, !this.disposed && !this.error && (this.pending || this.progress < 1));
  }

  /**
   * The one failure rule, for a level that fails and for anything that throws while three renders, where a throw would
   * leave its internal target bound: note the error, log it, report it on the LoadingManager the item is held on and
   * end the item, and dispatch `levelserror`. Only the first is reported; it stops further loading.
   */
  report(error: unknown): void {
    if (this.disposed || this.error) return;
    const failure = (this.error = error instanceof Error ? error : new Error("Lod: level failed", { cause: error }));
    console.error(failure);
    this.item.fail();
    this.lod.dispatchEvent({ type: "levelserror", error: failure });
  }

  /** Run `action`, part of an update or a draw callback, reporting what it throws instead. */
  guard(action: () => void): void {
    try {
      action();
    } catch (error) {
      this.report(error);
    }
  }

  /**
   * Stop loading, then `release` what the Lod made of its levels, give each object a load made back to its level's
   * `unload` and let go of what it holds of them (see `LodLevel.hold`), once nothing preparing, compiling or loading
   * still uses them. What the levels gave or loaded is not freed here: it is whoever made it's.
   */
  dispose(release: () => void): void {
    this.disposed = true;
    this.item.sync(this.renderer, false);
    this.seen.dispose();
    for (const prepared of this.ready.values()) prepared.discard();
    this.ready.clear();
    const free = () => {
      const unloads = [...this.loads].map(([level, { object }]) => () => {
        if (object) this.levelAt(level).unload?.(object);
      });
      callEach([release, ...unloads, ...this.releases]);
    };
    const finish = () => {
      const unsettled = [...this.loads.values()].flatMap((entry) => (!entry.object && !entry.error ? [entry.promise] : []));
      // A mesh decode can begin its source-material dependency after disposal starts.
      if (unsettled.length) void Promise.allSettled(unsettled).then(free);
      else free();
    };
    const tasks = [...this.arriving.values(), ...this.compiles.tasks()];
    if (tasks.length > 0) void Promise.all(tasks).then(finish);
    else finish();
  }
}
