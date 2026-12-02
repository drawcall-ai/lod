import type { Canvas } from "@drawcall/webgpu";
import type { GLTSLoader } from "@drawcall/glts";
import { resolve as resolveImport } from "import-meta-resolve";
import { Loader, LoadingManager, WebGPURenderer, type Object3D } from "three/webgpu";
import { publicFile, publicURL, type Input } from "@drawcall/cache";
import { createBakeRenderer, setUpBakeRenderer } from "../bake.js";
import { adapterFormat, formatOf, type BlockFormat } from "../blocks/index.js";
import type { LodLevel } from "../levels/index.js";
import { CachedLodLoader as BrowserCachedLodLoader, type CachedLodLoaderOptions } from "./index.js";
import { normalize, type Ladder, type LodRequest, type LodSource } from "./request.js";
import { placeholderOrigin, publicPath } from "./url.js";

/**
 * CachedLodLoader in Node, as the cache plugin and the glts CLI run it: `loadAsync` builds and saves every level of
 * the ladder, each with the installed versions of three and of the packages its .glts sources import; while the cache
 * plugin warms the load, it adds the public files the load read. Served paths such as `/trees/oak.glts`, and `file:`
 * URLs in the public directory, as a headless .glts script's manager resolves them to, load at the placeholder origin,
 * which its manager maps to @drawcall/cache's `publicURL` of the path; a load that requests any other URL through it,
 * or a .glts source that imports a module from a CDN, fails, since no stored level could be checked against it. `.glts`
 * sources load through a GLTSLoader of the load's own; bakes draw on a canvas of the process's document, as a glts host
 * has one, or else on a WebGPU device of @drawcall/webgpu, which every load running shares. In a process without a
 * document, the first load that needs WebGPU or the page APIs three's loaders use, to load a source, bake or pick an
 * impostor's block format, imports @drawcall/webgpu, which installs them for the rest of the process. The manager only
 * resolves the request's URL.
 *
 * Each `loadAsync` loads with what it makes for itself, which it frees before resolving, so loads may run concurrently;
 * their bakes take turns on the shared device, freed once the last load running resolves. The levels it returns load
 * their stored bytes as in browsers, and none holds the source: the source level loads it again when a camera needs it,
 * as the glts CLI's renders of a .glts script that draws a Lod do; a .glts source loaded so keeps its GLTSLoader for
 * the rest of the process. Workers a source starts, in any load, run until the source ends them.
 */
export class CachedLodLoader extends BrowserCachedLodLoader {
  constructor(manager?: LoadingManager, options: CachedLodLoaderOptions = {}) {
    super(manager, options);
  }

  override loadAsync(request: LodRequest): Promise<LodLevel[]> {
    const ladder = normalize(request, this.path, (url) => this.publicPath(this.manager.resolveURL(url)));
    return session(async () => {
      const loader = new SessionLoader(this.options, ladder);
      try {
        return await loader.loadLevels();
      } finally {
        await loader.dispose();
      }
    });
  }

  /** Nothing to free: each load frees what it made. */
  override async dispose(): Promise<void> {}

  /**
   * A `file:` URL in the public directory as its served path; others as in browsers, from an app served at the root:
   * paths here, as written or as the cache plugin's `setPath` gives them, leave out the base `basePath` holds.
   */
  protected override publicPath(url: string): string {
    if (!url.startsWith("file:")) return publicPath(url, "/");
    const base = publicFile("/");
    if (!url.startsWith(base)) throw new Error(`CachedLodLoader: cannot precompute "${url}", which lies outside the public directory ${base}`);
    return `/${url.slice(base.length)}`;
  }
}

/** One `loadAsync` of the Node loader: builds every level of `ladder`, with a GLTSLoader and bake renderer of its own. */
class SessionLoader extends BrowserCachedLodLoader {
  protected override readonly buildsAll = true;
  private readonly scripts: ScriptLoader;

  constructor(
    options: CachedLodLoaderOptions,
    private readonly ladder: Ladder,
  ) {
    // An inline source's relative URLs resolve as on a page at the app's root.
    super(publicManager(`${placeholderOrigin}/`), options);
    // An inline source's own loadAsync calls resolve against the served path of the loader it was given.
    if (ladder.source) this.setPath(ladder.key);
    // A .glts script resolves its own URLs against itself, after the manager's modifier has seen them as written.
    this.scripts = new ScriptLoader(publicManager());
    this.manager.addHandler(/\.glts$/i, this.scripts);
  }

  /** The ladder's levels, loaded from its served path. */
  loadLevels(): Promise<LodLevel[]> {
    return this.loadLadder({ ...this.ladder, url: this.ladder.key });
  }

  /** Entries on disk: the cache's URL, which only browsers read, is not resolved through the manager, which maps to files. */
  protected override cacheOptions(): { basePath: string; root: string | undefined } {
    return { basePath: "/_cache/", root: this.options.root };
  }

  /** A load an inline source starts gets its own session, keyed on served paths rather than the files they map to. */
  override loadAsync(request: LodRequest): Promise<LodLevel[]> {
    return new CachedLodLoader(undefined, this.options).setPath(this.path).loadAsync(request);
  }

  override async dispose(): Promise<void> {
    await super.dispose();
    await this.scripts.dispose();
  }

  protected override async makeSource(make: LodSource): Promise<Object3D> {
    await installPage();
    return super.makeSource(make);
  }

  /**
   * Load `url`, a served path, at the placeholder origin, which gives a .glts source a URL its relative imports and
   * resources resolve against.
   */
  protected override async loadAsset(url: string): Promise<Object3D> {
    await installPage();
    return super.loadAsset(placeholderOrigin + url);
  }

  protected override newBakeRenderer(): Promise<WebGPURenderer> {
    // A process with a document, such as a glts host's, has WebGPU of its own: bake on a canvas of that document, as a
    // .glts script does. A second WebGPU runtime beside the host's would take over globals the host's images upload with.
    if (typeof document !== "undefined") return createBakeRenderer();
    return bakeRenderer();
  }

  /** The sessions' renderer is theirs to free (see `session`); a glts host's loader frees its own. */
  protected override releaseBakeRenderer(renderer: WebGPURenderer): void {
    if (typeof document !== "undefined") renderer.dispose();
  }

  protected override async adapterFormat(): Promise<BlockFormat> {
    // As for bakes: a glts host's document has WebGPU of its own; else the adapter @drawcall/webgpu draws on.
    if (typeof document !== "undefined") return adapterFormat();
    const { requestAdapter } = await webgpu();
    const adapter = await requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new Error("CachedLodLoader: @drawcall/webgpu found no adapter");
    return formatOf(adapter);
  }

  protected override inputs(): Input[] {
    // three builds every level, whatever its source imports.
    return [...new Set(["three", ...this.scripts.packages])].sort().map((name) => ({ package: name }));
  }
}

let warnedFallback = false;

/**
 * Warn, once per process, when bakes draw on @drawcall/webgpu's CPU renderer, which it falls back to when Vulkan finds
 * no GPU driver: the levels come out the same, many times slower.
 */
function warnOnFallback(renderer: WebGPURenderer): void {
  if (warnedFallback) return;
  // Three's backend types leave out its device.
  const device: unknown = Reflect.get(renderer.backend, "device");
  if (!(device instanceof GPUDevice) || !device.adapterInfo.isFallbackAdapter) return;
  warnedFallback = true;
  console.warn(
    `CachedLodLoader: baking on the CPU (${device.adapterInfo.description}): WebGPU found no GPU. Install the GPU's Vulkan driver, or point the Vulkan loader at it (VK_ADD_DRIVER_FILES), for bakes on the GPU.`,
  );
}

/**
 * A manager that maps URLs at the placeholder origin to @drawcall/cache's `publicURL` of their path, which reads the public
 * file, and fails any other http(s) URL. Given `base`, it first resolves URLs against it.
 */
function publicManager(base?: string): LoadingManager {
  const manager = new LoadingManager();
  manager.setURLModifier((written) => {
    const url = base ? new URL(written, base).href : written;
    if (url.startsWith(`${placeholderOrigin}/`)) return publicURL(url.slice(placeholderOrigin.length));
    if (/^https?:/i.test(url)) throw new Error(`CachedLodLoader: cannot precompute a load that fetches ${url}, which a stored level cannot be checked against`);
    return url;
  });
  return manager;
}

/**
 * Loads `.glts` sources with a GLTSLoader made at the first load, resolving their packages as the app does, and
 * records the packages each imports.
 */
class ScriptLoader extends Loader<Object3D> {
  /** The installed packages the sources it loaded import. */
  readonly packages = new Set<string>();
  private loader: Promise<GLTSLoader> | undefined;

  override async loadAsync(url: string): Promise<Object3D> {
    // Packages resolve from the public directory, as the app's do.
    this.loader ??= import("@drawcall/glts").then(
      ({ GLTSLoader }) => new GLTSLoader(this.manager, { resolve: (specifier) => resolveImport(specifier, publicFile("/")) }),
    );
    const scene = await (await this.loader).loadAsync(url);
    const { packages, runtimeModules } = scene.source;
    if (runtimeModules.length > 0)
      throw new Error(
        `CachedLodLoader: cannot precompute "${url}": it imports ${runtimeModules.join(", ")} from a CDN at runtime, which a stored level cannot be checked against`,
      );
    for (const name of packages) this.packages.add(name);
    return scene;
  }

  /** Free the GLTSLoader and the scenes it loaded, resolving once freed; the next load makes another. */
  async dispose(): Promise<void> {
    const loader = this.loader;
    this.loader = undefined;
    // A GLTSLoader that failed to load failed the load that made it.
    const made = await loader?.catch(() => undefined);
    made?.dispose();
  }
}

/** @drawcall/webgpu, imported once a load needs it: importing installs WebGPU and page APIs for the rest of the process. */
let imported: Promise<typeof import("@drawcall/webgpu")> | undefined;
const webgpu = () => (imported ??= import("@drawcall/webgpu"));

/**
 * In a process without a document, install the page APIs three's loaders use, such as ProgressEvent and
 * createImageBitmap. A process with a document, such as a glts host's, has its own: a second WebGPU runtime beside the
 * host's would take over globals the host's images upload with.
 */
async function installPage(): Promise<void> {
  if (typeof document === "undefined") await webgpu();
}

let users = 0;
/** What the sessions running share: the canvas and renderer their first bake makes. */
let current: Install | undefined;

interface Install {
  /** The canvas bakes draw on in a process without a document. */
  canvas?: Canvas;
  /**
   * The renderer every bake of the sessions draws with, on the canvas: one device whose pipelines every bake shares,
   * its bakes one at a time (see `inTurn`).
   */
  renderer?: Promise<WebGPURenderer>;
}

/** The bake renderer of the sessions running. */
function bakeRenderer(): Promise<WebGPURenderer> {
  const install = current;
  if (!install) throw new Error("CachedLodLoader: baking outside loadAsync");
  return (install.renderer ??= (async () => {
    const { createCanvas } = await webgpu();
    const canvas = await createCanvas(1, 1);
    install.canvas = canvas;
    // Three's DOM canvas types exclude native canvases; its constructor checks the actual API.
    const renderer: unknown = Reflect.construct(WebGPURenderer, [{ canvas, antialias: false, powerPreference: "high-performance" }]);
    if (!(renderer instanceof WebGPURenderer)) throw new Error("CachedLodLoader: three did not make a WebGPURenderer");
    await setUpBakeRenderer(renderer);
    warnOnFallback(renderer);
    return renderer;
  })());
}

/** Run `run` in a session: sessions running together share one canvas and bake renderer, disposed once the last ends. */
async function session<T>(run: () => Promise<T>): Promise<T> {
  users++;
  const install = (current ??= {});
  try {
    return await run();
  } finally {
    if (--users === 0) {
      current = undefined;
      // A renderer that failed to make failed the bake that made it.
      (await install.renderer?.catch(() => undefined))?.dispose();
      await install.canvas?.dispose();
    }
  }
}
