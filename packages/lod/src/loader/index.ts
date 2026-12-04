import { Box3, Group, Loader, LoadingManager, type Object3D, type WebGPURenderer } from "three/webgpu";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { publicURL, type CacheEntry, type CacheEntryOptions, type Input } from "@drawcall/cache";
import { at } from "../at.js";
import { createBakeRenderer } from "../bake.js";
import { disposeRecursive } from "../dispose.js";
import { decodeImpostorAsync } from "../impostor/codec.js";
import { framePixels, texelPixels } from "../impostor/impostor.js";
import { BLOCK_FORMATS, adapterFormat, type BlockFormat } from "../blocks/index.js";
import { encodeSourceLater } from "../blocks/swap.js";
import { resolveThresholds, type LodLevel } from "../levels/index.js";
import { meshoptDecoder } from "../meshopt.js";
import { isObject3D, isPartOf, rejectSkinned } from "../three.js";
import { LadderLoad } from "./ladder.js";
import { entryOf } from "./entry.js";
import { decodeLevel, encodeLevel, encodeShape, placedBox, readLevel, readShape, shapeOf, type Derived, type Shape } from "./level.js";
import { derived, inferredImpostor, normalize, type Ladder, type LodContext, type LodRequest } from "./request.js";
import type { BakedParts } from "./build.js";
import { assetPath, publicPath, sourceRelativeURL } from "./url.js";

// The loader: it describes a ladder of levels from a source, builds each level when loaded and the cache lacks it,
// and stores it.

export interface CachedLodLoaderOptions extends Pick<CacheEntryOptions, "root"> {
  /**
   * Apply runtime effects when a level arrives, before draws compile. Does not change built content or bounds.
   * `index` is the returned ladder's: 0 is the source, and `levels[i]` arrives as `i + 1`. Set `castShadow` and
   * `shadowSide` here: a level compiles its draws, shadow maps' included, before it arrives, so a shadow setting
   * changed later compiles mid-frame.
   */
  onLevel?: (object: Object3D, index: number) => void | Promise<void>;
}

/**
 * Loads levels of detail from asset URLs, storing each derived level, and the source's shape, in @drawcall/cache, keyed
 * by the request alone. Load it as a cached loader of @drawcall/cache, with literal requests, so that the cache plugin
 * finds every load and builds its levels in Node, saving them with the files they were built from; browsers read them,
 * and one that misses builds the level itself.
 *
 * Loads asset URLs through manager handlers, else with a GLTFLoader of its own, which decodes meshopt only: register
 * a GLTFLoader configured with Draco or KTX2 decoders for models compressed with them, and a GLTSLoader for .glts
 * sources. Impostor and interior bakes draw with a renderer of the loader's own, made at its first bake and freed
 * once what the last of the ladders it describes loaded is freed (see `loadAsync`).
 */
export class CachedLodLoader extends Loader<LodLevel[], LodRequest> {
  private gltf: GLTFLoader | undefined;
  /**
   * The renderer this loader bakes with, made at its first bake. Its own, not the app's: a bake needs one that clears
   * only when told to, with no MRT and no XR session (see `bakeImpostor`).
   */
  private renderer: Promise<WebGPURenderer> | undefined;
  /** How many ladders it described whose loads are not yet freed. */
  private ladders = 0;
  /** Whether `loadAsync` builds every level with the ladder rather than when a camera needs it and the cache lacks it. */
  protected readonly buildsAll: boolean = false;

  constructor(
    manager?: LoadingManager,
    protected readonly options: CachedLodLoaderOptions = {},
  ) {
    super(manager);
  }

  override load(
    request: LodRequest,
    onLoad: (levels: LodLevel[]) => void,
    _onProgress?: (event: ProgressEvent) => void,
    onError?: (error: unknown) => void,
  ): void {
    this.loadAsync(request).then(onLoad, onError ?? ((error: unknown) => console.error(error)));
  }

  /**
   * Describes the ladder from its source, which the first level loaded then takes. Empty levels load with it, as does
   * the source when it is the only drawable; other levels load when a camera needs them, including a coarse stand-in
   * while its first detail arrives, and each derived level is built when loaded and the cache lacks it; in Node every
   * level is built with the ladder.
   *
   * A level's object is freed once everything that loaded it, a Lod or a bake, has given it back (see
   * `LodLevel.unload`), and loads again when one next needs it: a derived level from its stored bytes, else built again,
   * the source from its asset. What the levels hold then is freed when the last hold on them is released (see
   * `LodLevel.hold`), which spends them: a Lod made from them later throws, so call loadAsync again. Levels nothing ever
   * holds are never freed: they are yours until a Lod holds them. Once every ladder it described is freed, the loader
   * frees the renderer it baked with and stays usable: a later bake makes a new one.
   */
  override async loadAsync(request: LodRequest): Promise<LodLevel[]> {
    const ladder = normalize(request, this.path, (url) => this.publicPath(this.manager.resolveURL(url)));
    return this.loadLadder(ladder);
  }

  protected async loadLadder(ladder: Ladder): Promise<LodLevel[]> {
    const { url, levels: requests } = ladder;
    this.ladders++;
    const ladderLoad = new LadderLoad(
      () => this.source(ladder),
      this.options.onLevel,
      () => {
        if (--this.ladders === 0) void this.dispose();
      },
    );
    this.manager.itemStart(url);
    try {
      const last = requests.length;
      if (!this.buildsAll && last > 0 && requests[last - 1]?.type !== "empty")
        // A ladder that ends drawn draws its last level at any distance, and nothing before that level loads, so a
        // browser reads it alongside the ladder's; a ladder ending empty may never draw. A failed read misses, and its
        // load reads again.
        ladderLoad.setDescribed(
          last,
          this.drawnFormat(ladder, last)
            .then((format) => entryOf(ladder, last, this.options.root, format).load())
            .catch(() => undefined),
        );
      const shape = await this.describe(ladder, () => ladderLoad.source());
      const box = placedBox(shape);
      if (box.isEmpty()) throw new Error("CachedLodLoader: the source has no visible geometry to measure");
      // Building every level, the loader frees what it loaded with as loadAsync resolves (see the Node loader): no
      // level keeps the spare source, and the source loads again only when a level asks for it.
      if (this.buildsAll) {
        const spare = ladderLoad.take();
        if (spare) disposeRecursive(spare);
      }
      let fit = 0;
      const defaults = requests.map((level) => {
        if (!inferredImpostor(level)) return { maxPixels: level.maxPixels };
        return { texels: shape.texels ? at(shape.texels, fit++) : framePixels(level.resolution) };
      });
      const thresholds = resolveThresholds([{}, ...defaults], "CachedLodLoader");
      const { hold } = ladderLoad;
      const unload = (object: Object3D) => ladderLoad.unload(object);
      // Every Lod made from the levels shares each level's object while it is loaded. The source's load starts
      // synchronously, so it takes the spare before a coarser level demanded in the same tick. Its maps draw as blocks,
      // as stored levels' do; they are marked before onLevel runs, which may add maps the app owns.
      const loadSource = async () => {
        const source = ladderLoad.take() ?? (await this.source(ladder));
        // A source refused here holds what an earlier load drew: it is not freed, which would free that too.
        encodeSourceLater(source);
        return ladderLoad.arrive(source, 0);
      };
      const deferred: DeferredLevel[] = [
        { ...shared(loadSource, unload), maxPixels: Infinity, box, hold },
        ...requests.map((level, position): DeferredLevel => {
          const index = position + 1;
          const maxPixels = at(thresholds, index);
          if (level.type === "empty") return { ...shared(async () => ladderLoad.arrive(new Group(), index), unload), maxPixels, box: new Box3(), hold };
          const loads = shared(async () => {
            const bytes = await this.levelBytes(ladder, index, ladderLoad.take(), ladderLoad.takeDescribed(index));
            return ladderLoad.arrive(await this.decode(level.type, readLevel(bytes), level.type === "impostor" ? level.draw : undefined), index);
          }, unload);
          return { ...loads, maxPixels, box: box.clone(), hold };
        }),
      ];
      const levels = await preload(deferred, !this.buildsAll);
      return levels;
    } catch (error) {
      ladderLoad.fail();
      this.manager.itemError(url);
      throw error;
    } finally {
      this.manager.itemEnd(url);
    }
  }

  /**
   * The stored shape of the ladder, else what its source measures, saved. Building every level first, it also holds the
   * `texelPixels` of the impostors without `maxPixels`, so a browser describes them without reading their atlases.
   */
  private async describe(ladder: Ladder, source: () => Promise<Object3D>): Promise<Shape> {
    const entry = entryOf(ladder, "shape", this.options.root);
    const stored = await entry.load();
    const texels: number[] = [];
    if (this.buildsAll) {
      for (const [position, level] of ladder.levels.entries()) {
        if (level.type === "empty") continue;
        const bytes = await this.store(ladder, position + 1, source);
        if (!stored && inferredImpostor(level)) texels.push(texelPixels(await decodeImpostorAsync(readLevel(bytes).payload)));
      }
    }
    if (stored) return readShape(stored);
    // Loading the source also records the inputs of a new shape when every derived level hit the cache.
    const shape = shapeOf(await source());
    if (texels.length) shape.texels = texels;
    await entry.save(encodeShape(shape), { dependencies: this.inputs() });
    return shape;
  }

  /** The block format of derived level `index`'s maps that this page draws: an impostor's; none for a mesh, whose maps are images. */
  private drawnFormat(ladder: Ladder, index: number): Promise<BlockFormat | null> {
    return derived(ladder.levels, index).type === "impostor" ? this.adapterFormat() : Promise.resolve(null);
  }

  /** The block format the GPU this loader's levels draw on samples. */
  protected adapterFormat(): Promise<BlockFormat> {
    return adapterFormat();
  }

  /** Decode a level's stored bytes into its object. */
  protected decode(...args: Parameters<typeof decodeLevel>): Promise<Object3D> {
    return decodeLevel(...args);
  }

  /**
   * Store derived level `index`, an impostor in every block format a page may draw, built from `source` unless each is
   * stored: what Node does for every level, as it builds them for every page.
   */
  private async store(ladder: Ladder, index: number, source: () => Promise<Object3D>): Promise<Uint8Array> {
    const formats = derived(ladder.levels, index).type === "impostor" ? BLOCK_FORMATS : [null];
    const entries = formats.map((format) => ({ format, entry: entryOf(ladder, index, this.options.root, format) }));
    const stored = await Promise.all(entries.map(({ entry }) => entry.load()));
    if (stored.every((bytes) => bytes !== undefined)) return at(stored, 0);
    return at(await this.build(ladder, index, await source(), entries), 0);
  }

  /**
   * The path below the app's base that `url`, as the manager resolved it, loads, such as `/tree/model.glts`: what its
   * levels are stored under, alike wherever the app is served. The manager of a .glts script resolves URLs against the
   * script.
   */
  protected publicPath(url: string): string {
    // The public file URL of the empty path is the app's base.
    return publicPath(url, publicURL(""));
  }

  /** The files and packages what this loader built so far was built from: none in browsers, which do not save. */
  protected inputs(): Input[] {
    return [];
  }

  /**
   * A deferred level's bytes in the block format this page draws: those `described`, else stored, else built from
   * `spare`, the ladder's source, or from a source of its own. Disposes `spare` either way.
   */
  private async levelBytes(
    ladder: Ladder,
    index: number,
    spare: Object3D | undefined,
    described: Promise<Uint8Array | undefined> | undefined,
  ): Promise<Uint8Array> {
    const format = await this.drawnFormat(ladder, index);
    const entry = entryOf(ladder, index, this.options.root, format);
    const bytes = (await described) ?? (await entry.load());
    if (bytes) {
      if (spare) disposeRecursive(spare);
      return bytes;
    }
    const source = spare ?? (await this.source(ladder));
    try {
      return at(await this.build(ladder, index, source, [{ format, entry }]), 0);
    } finally {
      disposeRecursive(source);
    }
  }

  /** Build level `index` from `source`, and save it into each of `entries`, which were loaded, its maps in their format. */
  private async build(
    ladder: Ladder,
    index: number,
    source: Object3D,
    entries: readonly { format: BlockFormat | null; entry: CacheEntry }[],
  ): Promise<Uint8Array[]> {
    const request = derived(ladder.levels, index);
    // What this build loaded or made for itself, freed once it is built; parts of the source stay the source's.
    const made: Object3D[] = [];
    let built: Object3D | undefined;
    try {
      rejectSkinned(source, "CachedLodLoader");
      const parts = request.type === "baked" ? await this.parts(request, ladder.url, source, made) : {};
      // Only a miss builds: simplify, the bakes and their WASM stay out of pages whose levels are all stored.
      const { buildLevel } = await import("./build.js");
      const renderer = () => this.bakeRenderer();
      built = await buildLevel(source, request, parts, renderer);
      const shape = shapeOf(source);
      const files: Uint8Array[] = [];
      for (const { format, entry } of entries) {
        const bytes = await encodeLevel(built, request, shape, format, renderer);
        await entry.save(bytes, { dependencies: this.inputs() });
        files.push(bytes);
      }
      return files;
    } finally {
      for (const object of outermost(made)) disposeRecursive(object);
      // A simplified build draws with the source's materials, which are freed with the source.
      if (built) disposeRecursive(built, { materials: request.type !== "simplify" });
    }
  }

  /**
   * The low shell and interior rooms a baked level names, loaded from their URLs or made with `source` in hand. What is
   * not part of `source` goes into `made`, for the build to free.
   */
  private async parts(request: Extract<Derived, { type: "baked" }>, url: string, source: Object3D, made: Object3D[]): Promise<BakedParts> {
    const own = (object: Object3D) => {
      // Neither part of the source nor holding it, which the build refuses: the source is freed on its own.
      if (!isPartOf(object, source) && !isPartOf(source, object)) made.push(object);
      return object;
    };
    const { low, interior } = request;
    const parts: BakedParts = {};
    if (typeof low === "string") parts.low = own(await this.loadAsset(sourceRelativeURL(low, url)));
    else if (low) {
      parts.low = own(objectMade(await this.make((context) => low({ ...context, source })), "low"));
      // The exterior's bake would project the source onto the shell it holds.
      if (isPartOf(parts.low, source) || isPartOf(source, parts.low))
        throw new Error("CachedLodLoader: an inline low must return a shell of its own, apart from the source");
    }
    if (typeof interior === "string") {
      const scene = own(await this.loadAsset(sourceRelativeURL(interior, url)));
      if (scene.children.length === 0) throw new Error(`CachedLodLoader: the interior "${interior}" has no rooms: its scene's children are its rooms`);
      parts.interior = [...scene.children];
    } else if (interior) {
      const rooms: unknown = await this.make((context) => interior({ ...context, source }));
      // Owned before they are checked, so that the rooms of a result refused are freed too.
      for (const room of [rooms].flat()) if (isObject3D(room)) own(room);
      parts.interior = roomsOf(rooms);
    }
    return parts;
  }

  /** The renderer this loader bakes with, made at its first bake. */
  private bakeRenderer(): Promise<WebGPURenderer> {
    this.renderer ??= this.newBakeRenderer();
    return this.renderer;
  }

  protected newBakeRenderer(): Promise<WebGPURenderer> {
    return createBakeRenderer();
  }

  /** Free `renderer`, which `newBakeRenderer` made, once this loader is done baking with it. */
  protected releaseBakeRenderer(renderer: WebGPURenderer): void {
    renderer.dispose();
  }

  /**
   * Free the renderer this loader made for its bakes, resolving once freed; a bake under way fails. Levels it loaded
   * stay as they are, and a later bake makes a new renderer. Runs once what the last ladder it described loaded is
   * freed. In Node each `loadAsync` frees what it made to load and bake with, the scenes of its GLTSLoader included,
   * before it resolves, and frees what its levels load later once they are freed, so there this frees nothing.
   */
  async dispose(): Promise<void> {
    const renderer = this.renderer;
    this.renderer = undefined;
    // A renderer that failed to initialise failed the bake that made it.
    const made = await renderer?.catch(() => undefined);
    if (made) this.releaseBakeRenderer(made);
  }

  private async source(ladder: Ladder): Promise<Object3D> {
    const { source } = ladder;
    return source ? objectMade(await this.make(source), "source") : this.loadAsset(ladder.url);
  }

  /** What an inline function of the request returns, called with this loader's context. */
  protected async make<T>(inline: (context: LodContext) => T | Promise<T>): Promise<T> {
    return inline({ loader: this, manager: this.manager });
  }

  protected async loadAsset(url: string): Promise<Object3D> {
    const { path, extension } = assetPath(url);
    const handler = this.manager.getHandler(path);
    if (!handler && extension === "glts") throw new Error(`CachedLodLoader: cannot load "${url}": register a GLTSLoader for .glts on the loading manager`);
    let result: unknown;
    if (handler) result = await handler.loadAsync(url);
    else {
      this.gltf ??= new GLTFLoader(this.manager).setMeshoptDecoder(meshoptDecoder());
      const decoder = this.gltf.setCrossOrigin(this.crossOrigin).setWithCredentials(this.withCredentials).setRequestHeader(this.requestHeader);
      result = await decoder.loadAsync(url);
    }
    return objectOf(result, url);
  }
}

/** A level's object, shared by everyone who loads it until the last of them unloads it. */
interface SharedLevel {
  /** The object `make` made, made anew if every load before was unloaded. */
  load(): Promise<Object3D>;
  /** Give back what a `load` made: once every load has, it is freed. */
  unload(object: Object3D): void;
}

/**
 * A level whose object `make` makes once, shared by every load until all are given back, and `free` frees then. A
 * load that fails counts as none, so a later one makes the object anew.
 */
function shared(make: () => Promise<Object3D>, free: (object: Object3D) => void): SharedLevel {
  let made: Promise<Object3D> | undefined;
  let loads = 0;
  return {
    load: () => {
      loads++;
      const loading = (made ??= make());
      loading.catch(() => {
        loads--;
        if (made === loading) made = undefined;
      });
      return loading;
    },
    unload: (object) => {
      if (loads === 0) throw new Error("CachedLodLoader: a level was unloaded more often than it was loaded");
      if (--loads > 0) return;
      made = undefined;
      free(object);
    },
  };
}

/** A level that loads on demand, as every level of a ladder starts. */
type DeferredLevel = LodLevel & SharedLevel & { box: Box3; maxPixels: number };

/**
 * Loads what every camera draws before it picks a level: the empty levels, and, given `preloadSource`, the source if it
 * is the only drawable.
 */
async function preload(levels: DeferredLevel[], preloadSource: boolean): Promise<LodLevel[]> {
  const drawable = levels.filter((level) => !level.box.isEmpty());
  return Promise.all(
    levels.map(async (level) =>
      level.box.isEmpty() || (preloadSource && drawable.length === 1) ? { object: await level.load(), maxPixels: level.maxPixels, hold: level.hold } : level,
    ),
  );
}

function objectOf(result: unknown, url: string): Object3D {
  if (isObject3D(result)) return result;
  const scene: unknown = typeof result === "object" && result !== null ? Reflect.get(result, "scene") : undefined;
  if (isObject3D(scene)) return scene;
  throw new Error(`CachedLodLoader: the handler for "${url}" did not load an Object3D or a glTF`);
}

/** What an inline `source` or `low` returned: an Object3D. */
function objectMade(result: unknown, name: "source" | "low"): Object3D {
  if (!isObject3D(result)) throw new TypeError(`CachedLodLoader: an inline ${name} must return an Object3D`);
  return result;
}

/** The rooms an inline interior returned: an array of Object3Ds. */
function roomsOf(result: unknown): Object3D[] {
  if (!Array.isArray(result) || !result.every(isObject3D))
    throw new TypeError("CachedLodLoader: an inline interior must return an array of Object3Ds, one per room");
  return result;
}

/** `objects` without repeats or objects inside another of them: each tree once, to free. */
function outermost(objects: readonly Object3D[]): Object3D[] {
  const unique = [...new Set(objects)];
  return unique.filter((object) => !unique.some((other) => other !== object && isPartOf(object, other)));
}
