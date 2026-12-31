import { Group, Loader, LoadingManager, type Object3D } from "three/webgpu";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { CacheEntry, resolvePublicURL, type CacheEntryOptions } from "@drawcall/cache";
import { at } from "../at.js";
import { withBaker } from "../baker.js";
import { buildLevel, type DerivedLevel } from "../derived/build.js";
import { decodeLevel, encodeLevel } from "../derived/file.js";
import { disposeRecursive, disposeRejected } from "../dispose.js";
import { ImpostorMesh } from "../impostor/mesh/index.js";
import { texelPixels } from "../impostor/impostor.js";
import { adapterFormat, type BlockFormat } from "../blocks/index.js";
import { encodeSourceLater } from "../blocks/swap.js";
import { resolveThresholds, type LodLevel } from "../levels/index.js";
import { meshoptDecoder } from "../meshopt.js";
import { isObject3D, rejectSkinned } from "../three.js";
import { filename, formats, ladderInputs } from "./entry.js";
import { encodeShape, placedBox, readShape, requireInside, shapeOf } from "./shape.js";
import { inferredImpostor, normalize, type DerivedRequest, type Ladder, type LodRequest, type LodSource } from "./request.js";
import { assetPath, publicPath, sourceRelativeURL } from "./url.js";

export interface CachedLodLoaderOptions extends Pick<CacheEntryOptions, "root"> {
  /**
   * Apply runtime effects when a level arrives, before draws compile. Does not change built content or bounds.
   * `index` is the returned ladder's: 0 is the source, and `levels[i]` arrives as `i + 1`. Set `castShadow` and
   * `shadowSide` here: a level compiles its draws, shadow maps' included, before it arrives, so a shadow setting
   * changed later compiles mid-frame. An empty level has nothing to apply them to and never arrives.
   */
  onLevel?: (object: Object3D, index: number) => void | Promise<void>;
}

/**
 * Node resolves the source and low shells once, then stores the shape and derived levels as separate outputs.
 * Browsers load the shape and fetch the levels on demand. A missing output fails the load.
 *
 * Loads asset URLs through manager handlers, else with a GLTFLoader of its own, which decodes meshopt only: register
 * a GLTFLoader configured with Draco or KTX2 decoders for models compressed with them, and a GLTSLoader for .glts
 * sources.
 */
export class CachedLodLoader extends Loader<LodLevel[], LodRequest> {
  private gltf: GLTFLoader | undefined;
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
   * Describes the ladder from its stored shape. Its levels load when a camera needs them, including a coarse stand-in
   * while its first detail arrives. Node warms the whole ladder.
   *
   * A level's object is shared by every Lod and bake that loads it, freed once all of them have given it back (see
   * `LodLevel.unload`), and loaded again when one next needs it: a derived level from its stored bytes, the source from
   * its asset.
   */
  override async loadAsync(request: LodRequest): Promise<LodLevel[]> {
    const ladder = normalize(request, this.path, (url) => this.publicPath(this.manager.resolveURL(url)));
    return this.loadLadder(ladder);
  }

  protected async loadLadder(ladder: Ladder): Promise<LodLevel[]> {
    const { url, levels: requests } = ladder;
    this.manager.itemStart(url);
    try {
      const page = this.buildsAll ? undefined : this.entry(ladder);
      const levelBytes = async (index: number, level: DerivedRequest) => {
        const format = level.type === "impostor" ? await this.adapterFormat() : null;
        const name = filename(index, level, format);
        return (page ?? this.entry(ladder)).read(name);
      };
      const last = requests.at(-1);
      // Start the coarsest drawable level alongside the shape, for its first load to take. Retry a failed prefetch on demand.
      let prefetched = !this.buildsAll && last && last.type !== "empty" ? levelBytes(requests.length, last).catch(() => undefined) : undefined;
      const takePrefetched = () => {
        const bytes = prefetched;
        prefetched = undefined;
        return bytes;
      };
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
      // The source's maps draw as blocks, as stored levels' do; they are marked before onLevel runs, which may add maps
      // the app owns.
      const loadSource = async () => {
        const source = await this.source(ladder);
        // A source refused here holds what an earlier load drew: it is not freed, which would free that too.
        encodeSourceLater(source);
        return this.arrive(source, 0);
      };
      return [
        { ...shared(loadSource), maxPixels: Infinity, box },
        ...requests.map((level, position): LodLevel => {
          const index = position + 1;
          const maxPixels = at(thresholds, index);
          if (level.type === "empty") return { object: new Group(), maxPixels };
          const load = async () => {
            const bytes = (index === requests.length ? await takePrefetched() : undefined) ?? (await levelBytes(index, level));
            return this.arrive(await this.decode(bytes, level.type === "impostor" ? level.draw : undefined), index);
          };
          return { ...shared(load), maxPixels, box: box.clone() };
        }),
      ];
    } catch (error) {
      this.manager.itemError(url);
      throw error;
    } finally {
      this.manager.itemEnd(url);
    }
  }

  /** Apply onLevel to a level's arriving object, freeing it if that fails. */
  private async arrive(object: Object3D, index: number): Promise<Object3D> {
    try {
      await this.options.onLevel?.(object, index);
      return object;
    } catch (error) {
      disposeRejected(object);
      throw error;
    }
  }

  /** Share one source and dependency set across every output, including the low shells. */
  private entry(ladder: Ladder) {
    const owned = new Set<Object3D>();
    const entry = new CacheEntry({
      version: "@drawcall/lod@47",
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
      compute: (_, { source, shells }) =>
        // Held open across the levels: one renderer bakes them all.
        withBaker(() => this.build(ladder, source, shells)),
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
    for (const [position, level] of ladder.levels.entries()) {
      if (level.type === "empty") continue;
      rejectSkinned(source, "CachedLodLoader");
      const built = await buildLevel(source, derivedOf(level, shells.get(position)));
      try {
        requireInside(built, level.type, shape);
        const options = { maxPixels: level.maxPixels, dropNodes: level.type === "simplify" && level.dropNodes };
        for (const format of formats(level))
          outputs[filename(position + 1, level, format)] = await encodeLevel(built, { ...options, format: format ?? undefined });
        if (inferredImpostor(level) && built instanceof ImpostorMesh) (shape.texels ??= []).push(texelPixels(built.impostor));
      } finally {
        disposeRecursive(built, { materials: level.type !== "simplify" });
      }
    }
    outputs["shape.json"] = encodeShape(shape);
    return outputs;
  }

  private async source(ladder: Ladder): Promise<Object3D> {
    const { source } = ladder;
    return source ? this.make(source, "source") : this.loadAsset(ladder.url);
  }

  /** What an inline source or low shell of the request makes, called with this loader's manager. */
  protected async make(inline: LodSource, name: "source" | "low"): Promise<Object3D> {
    const made: unknown = await inline({ manager: this.manager });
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

/**
 * A level whose object `make` makes once, shared by every load until each has given it back to `unload`, which frees it
 * with the last. A load that fails counts as none, so a later one makes the object anew.
 */
function shared(make: () => Promise<Object3D>): Pick<Required<LodLevel>, "load" | "unload"> {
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
      disposeRecursive(object);
    },
  };
}

function objectOf(result: unknown, url: string): Object3D {
  if (isObject3D(result)) return result;
  const scene: unknown = typeof result === "object" && result !== null ? Reflect.get(result, "scene") : undefined;
  if (isObject3D(scene)) return scene;
  throw new Error(`CachedLodLoader: the handler for "${url}" did not load an Object3D or a glTF`);
}

/** `request` as the level to build, a baked one onto `low`, the shell loaded for it, if it names one. */
function derivedOf(request: DerivedRequest, low: Object3D | undefined): DerivedLevel {
  if (request.type !== "baked") return request;
  const { textureSize, ratio } = request;
  return { type: "baked", textureSize, ...(low ? { low } : { ratio }) };
}
