import { Box3, Group, Loader, LoadingManager, type Object3D, type WebGPURenderer } from "three/webgpu";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { CacheEntry, resolvePublicURL, type CacheEntryOptions } from "@drawcall/cache";
import { at } from "../at.js";
import { createBakeRenderer } from "../bake.js";
import { disposeRecursive } from "../dispose.js";
import { ImpostorMesh } from "../impostor/mesh/index.js";
import { texelPixels } from "../impostor/impostor.js";
import { adapterFormat, type BlockFormat } from "../blocks/index.js";
import { encodeSourceLater } from "../blocks/swap.js";
import { resolveThresholds, type LodLevel } from "../levels/index.js";
import { meshoptDecoder } from "../meshopt.js";
import { isObject3D, rejectSkinned } from "../three.js";
import { LadderLoad } from "./ladder.js";
import { filename, formats, ladderInputs } from "./entry.js";
import { decodeLevel, encodeLevel, encodeShape, placedBox, readShape, shapeOf, type Derived } from "./level.js";
import { inferredImpostor, normalize, type Ladder, type LodRequest, type LodSource } from "./request.js";
import { assetPath, publicPath, sourceRelativeURL } from "./url.js";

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
 * Node resolves the source and low shells once, then stores the shape and derived levels as separate outputs.
 * Browsers load the shape and fetch the levels on demand. A missing output fails the load.
 *
 * Loads asset URLs through manager handlers, else with a GLTFLoader of its own, which decodes meshopt only: register
 * a GLTFLoader configured with Draco or KTX2 decoders for models compressed with them, and a GLTSLoader for .glts
 * sources. Impostor and baked levels' bakes draw with a renderer of the loader's own, made at its first bake and freed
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
  /** Whether to warm every output during loadAsync. */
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
   * Describes the ladder from its stored shape. Empty levels load with it, as does
   * the source when it is the only drawable; other levels load when a camera needs them, including a coarse stand-in
   * while its first detail arrives. Node warms the whole ladder.
   *
   * A level's object is freed once everything that loaded it, a Lod or a bake, has given it back (see
   * `LodLevel.unload`), and loads again when one next needs it: a derived level from its stored bytes,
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
    const ladderLoad = new LadderLoad(this.options.onLevel, () => {
      if (--this.ladders === 0) void this.dispose();
    });
    this.manager.itemStart(url);
    try {
      const page = this.buildsAll ? undefined : this.entry(ladder);
      const levelBytes = async (index: number, level: Derived) => {
        const format = level.type === "impostor" ? await this.adapterFormat() : null;
        const name = filename(index, level, format);
        return (page ?? this.entry(ladder)).read(name);
      };
      const last = requests.at(-1);
      // Start the coarsest drawable level alongside the shape. Retry a failed prefetch on demand.
      if (!this.buildsAll && last && last.type !== "empty")
        ladderLoad.setDescribed(
          requests.length,
          levelBytes(requests.length, last).catch(() => undefined),
        );
      // Warm every output, including both GPU formats, even on a shape hit.
      const outputs: string[] = [];
      if (this.buildsAll) {
        for (const [position, level] of requests.entries()) {
          if (level.type === "empty") continue;
          for (const format of formats(level)) outputs.push(filename(position + 1, level, format));
        }
      }
      const shape = readShape(await (page ?? this.entry(ladder)).read("shape.json", outputs));
      const box = placedBox(shape);
      if (box.isEmpty()) throw new Error("CachedLodLoader: the source has no visible geometry to measure");
      let fit = 0;
      const defaults = requests.map((level) => {
        if (!inferredImpostor(level)) return { maxPixels: level.maxPixels };
        return { texels: at(shape.texels ?? [], fit++) };
      });
      const thresholds = resolveThresholds([{}, ...defaults], "CachedLodLoader");
      const { hold } = ladderLoad;
      const unload = (object: Object3D) => ladderLoad.unload(object);
      // Every Lod shares each loaded level. The source's maps draw as blocks,
      // as stored levels' do; they are marked before onLevel runs, which may add maps the app owns.
      const loadSource = async () => {
        const source = await this.source(ladder);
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
            const bytes = (await ladderLoad.takeDescribed(index)) ?? (await levelBytes(index, level));
            return ladderLoad.arrive(await this.decode(level.type, bytes, level.type === "impostor" ? level.draw : undefined, shape.matrix), index);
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

  /** Share one source and dependency set across every output, including the low shells. */
  private entry(ladder: Ladder) {
    const owned = new Set<Object3D>();
    const entry = new CacheEntry({
      version: "@drawcall/lod@35",
      root: this.options.root,
      inputs: ladderInputs(ladder),
      resolve: async () => {
        const source = await this.source(ladder);
        owned.add(source);
        const shells = new Map<number, Object3D>();
        for (const [index, level] of ladder.levels.entries()) {
          if (level.type !== "baked" || !level.low) continue;
          const low = typeof level.low === "string" ? await this.loadAsset(sourceRelativeURL(level.low, ladder.url)) : await this.make(level.low, "low");
          owned.add(low);
          shells.set(index, low);
        }
        return { source, shells };
      },
      compute: (_, { source, shells }) => this.build(ladder, source, shells),
    });
    return {
      async read(name: string, remaining: string[] = []) {
        try {
          const first = await entry.load(name);
          for (const output of remaining) await entry.load(output);
          return first;
        } finally {
          // Resolution can load objects even on a remote hit, where compute never runs.
          for (const object of owned) disposeRecursive(object);
          owned.clear();
        }
      },
    };
  }

  /** The block format the GPU this loader's levels draw on samples. */
  protected adapterFormat(): Promise<BlockFormat> {
    return adapterFormat();
  }

  /** Decode a level's stored bytes into its object. */
  protected decode(...args: Parameters<typeof decodeLevel>): Promise<Object3D> {
    return decodeLevel(...args);
  }

  protected publicPath(url: string): string {
    return publicPath(url, resolvePublicURL("/"));
  }

  private async build(ladder: Ladder, source: Object3D, shells: Map<number, Object3D>): Promise<Record<string, Uint8Array>> {
    const shape = shapeOf(source);
    const outputs: Record<string, Uint8Array> = {};
    const renderer = () => this.bakeRenderer();
    for (const [position, level] of ladder.levels.entries()) {
      if (level.type === "empty") continue;
      rejectSkinned(source, "CachedLodLoader");
      const { buildLevel } = await import("./build.js");
      const built = await buildLevel(source, level, shells.get(position), renderer);
      try {
        for (const format of formats(level)) {
          outputs[filename(position + 1, level, format)] = await encodeLevel(built, level, shape, format, renderer);
        }
        if (inferredImpostor(level) && built instanceof ImpostorMesh) (shape.texels ??= []).push(texelPixels(built.impostor));
      } finally {
        disposeRecursive(built, { materials: level.type !== "simplify" });
      }
    }
    outputs["shape.json"] = encodeShape(shape);
    return outputs;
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
    return source ? this.make(source, "source") : this.loadAsset(ladder.url);
  }

  /** What an inline source or low shell of the request makes, called with this loader's context. */
  protected async make(inline: LodSource, name: "source" | "low"): Promise<Object3D> {
    const made: unknown = await inline({ loader: this, manager: this.manager });
    if (!isObject3D(made)) throw new TypeError(`CachedLodLoader: an inline ${name} must return an Object3D`);
    return made;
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
