import { pathToFileURL } from "node:url";
import { resolve } from "node:path";
import type { GLTSLoader } from "@drawcall/glts";
import { resolve as resolveImport } from "import-meta-resolve";
import { Loader, LoadingManager, WebGPURenderer, type Object3D } from "three/webgpu";
import { resolvePublicURL } from "@drawcall/cache";
import { createBakeRenderer } from "../bake.js";
import { bakeWith, type Baker } from "../baker.js";
import type { BlockFormat } from "../blocks/index.js";
import type { decodeLevel } from "../derived/file.js";
import { deviceOf } from "../levels/renderer.js";
import type { LodLevel } from "../levels/index.js";
import { CachedLodLoader as BrowserCachedLodLoader, type CachedLodLoaderOptions } from "./index.js";
import { normalize, type Ladder, type LodRequest, type LodSource } from "./request.js";
import { placeholderOrigin, publicPath } from "./url.js";

/**
 * CachedLodLoader in Node, as the cache plugin and the glts CLI run it: `loadAsync` builds and saves every level of
 * the ladder with the public files it reads. Served paths such as `/trees/oak.glts`, and `file:`
 * URLs in the public directory, as a headless .glts script's manager resolves them to, load at the placeholder origin,
 * which its manager maps to @drawcall/cache's `resolvePublicURL` of the path; a load that requests any other URL through it,
 * or a .glts source that imports a module from a CDN, fails, since no stored level could be checked against it. `.glts`
 * sources load through a GLTSLoader of the load's own; bakes draw on a canvas of the process's document, as a glts host
 * has one, or else on a WebGPU device of @drawcall/webgpu, which every load running shares. In a process without a
 * document, the first load that needs WebGPU or the page APIs three's loaders use, to load a source, bake, pick an
 * impostor's block format or decode a stored level, imports @drawcall/webgpu, which installs them for the rest of the
 * process. The manager only resolves the request's URL.
 *
 * Each `loadAsync` loads with what it makes for itself, which it frees before resolving, so loads may run concurrently;
 * their bakes take turns on the shared device, freed once the last build running ends. The levels it returns load
 * their stored bytes as in browsers, and none holds the source: the source level loads it again when a camera needs it,
 * as the glts CLI's renders of a .glts script that draws a Lod do. Workers a source starts, in any load, run until the
 * source ends them.
 */
export class CachedLodLoader extends BrowserCachedLodLoader {
  constructor(manager?: LoadingManager, options: CachedLodLoaderOptions = {}) {
    super(manager, options);
  }

  override async loadAsync(request: LodRequest): Promise<LodLevel[]> {
    const ladder = normalize(request, this.path, (url) => this.publicPath(this.manager.resolveURL(url)));
    const loader = new SessionLoader(this.options, ladder);
    try {
      return await loader.loadLevels();
    } finally {
      await loader.dispose();
    }
  }

  /**
   * A `file:` URL in the public directory as its served path; others as in browsers, from an app served at the root:
   * paths here, as written or as the cache plugin's `setPath` gives them, leave out Vite's base.
   */
  protected override publicPath(url: string): string {
    if (!url.startsWith("file:")) return publicPath(url, "/");
    const base = publicDirectory(this.options.root);
    if (!url.startsWith(base)) throw new Error(`CachedLodLoader: cannot precompute "${url}", which lies outside the public directory ${base}`);
    return `/${url.slice(base.length)}`;
  }
}

/** One `loadAsync` of the Node loader: builds every level of `ladder` with a GLTSLoader of its own. */
class SessionLoader extends BrowserCachedLodLoader {
  protected override readonly buildsAll = true;
  private readonly scripts: ScriptLoader;

  constructor(
    options: CachedLodLoaderOptions,
    private readonly ladder: Ladder,
  ) {
    // An inline source's relative URLs resolve as on a page at the app's root.
    super(publicManager(`${placeholderOrigin}/`), options);
    // A .glts script resolves its own URLs against itself, after the manager's modifier has seen them as written.
    this.scripts = new ScriptLoader(publicManager(), options.root);
    this.manager.addHandler(/\.glts$/i, this.scripts);
  }

  /** The ladder's levels, loaded from its served path. */
  loadLevels(): Promise<LodLevel[]> {
    return this.loadLadder({ ...this.ladder, url: this.ladder.key });
  }

  dispose(): Promise<void> {
    return this.scripts.dispose();
  }

  protected override async make(inline: LodSource, name: "source" | "low"): Promise<Object3D> {
    await installPage();
    return super.make(inline, name);
  }

  /**
   * Load `url`, a served path, at the placeholder origin, which gives a .glts source a URL its relative imports and
   * resources resolve against.
   */
  protected override async loadAsset(url: string): Promise<Object3D> {
    await installPage();
    return super.loadAsset(placeholderOrigin + url);
  }

  protected override async adapterFormat(): Promise<BlockFormat> {
    await installPage();
    return super.adapterFormat();
  }

  /** Decoding a stored level may need createImageBitmap (WebP maps). */
  protected override async decode(...args: Parameters<typeof decodeLevel>): Promise<Object3D> {
    await installPage();
    return super.decode(...args);
  }
}

/**
 * What bakes draw with here: in a process with a document, which has WebGPU of its own (see `installPage`), a canvas of
 * that document, as a .glts script does; else a canvas of @drawcall/webgpu's.
 */
bakeWith(async (): Promise<Baker> => {
  if (typeof document !== "undefined") {
    const renderer = await createBakeRenderer();
    return { renderer, dispose: async () => renderer.dispose() };
  }
  const { createCanvas } = await webgpu();
  const canvas = await createCanvas(1, 1);
  // Three's DOM canvas types exclude native canvases; its constructor checks the actual API.
  const renderer: unknown = Reflect.construct(WebGPURenderer, [{ canvas, antialias: false, powerPreference: "high-performance" }]);
  if (!(renderer instanceof WebGPURenderer)) throw new Error("CachedLodLoader: three did not make a WebGPURenderer");
  await createBakeRenderer(renderer);
  warnOnFallback(renderer);
  return {
    renderer,
    dispose: async () => {
      renderer.dispose();
      await canvas.dispose();
    },
  };
});

let warnedFallback = false;

/**
 * Warn, once per process, when bakes draw on @drawcall/webgpu's CPU renderer, which it falls back to when Vulkan finds
 * no GPU driver: the levels come out the same, many times slower.
 */
function warnOnFallback(renderer: WebGPURenderer): void {
  if (warnedFallback) return;
  const { adapterInfo } = deviceOf(renderer);
  if (!adapterInfo.isFallbackAdapter) return;
  warnedFallback = true;
  console.warn(
    `CachedLodLoader: baking on the CPU (${adapterInfo.description}): WebGPU found no GPU. Install the GPU's Vulkan driver, or point the Vulkan loader at it (VK_ADD_DRIVER_FILES), for bakes on the GPU.`,
  );
}

/**
 * A manager that maps URLs at the placeholder origin to @drawcall/cache's `resolvePublicURL` of their path, which reads the public
 * file, and fails any other http(s) URL. Given `base`, it first resolves URLs against it.
 */
function publicManager(base?: string): LoadingManager {
  const manager = new LoadingManager();
  manager.setURLModifier((written) => {
    const url = base ? new URL(written, base).href : written;
    if (url.startsWith(`${placeholderOrigin}/`)) return resolvePublicURL(new URL(url).pathname);
    if (/^https?:/i.test(url)) throw new Error(`CachedLodLoader: cannot precompute a load that fetches ${url}, which a stored level cannot be checked against`);
    return url;
  });
  return manager;
}

function publicDirectory(root = process.cwd()) {
  return pathToFileURL(resolve(root, "public") + "/").href;
}

class ScriptLoader extends Loader<Object3D> {
  constructor(
    manager: LoadingManager,
    private readonly root: string | undefined,
  ) {
    super(manager);
  }
  private loader: Promise<GLTSLoader> | undefined;

  override async loadAsync(url: string): Promise<Object3D> {
    // Packages resolve from the public directory, as the app's do.
    this.loader ??= import("@drawcall/glts").then(
      ({ GLTSLoader }) => new GLTSLoader(this.manager, { resolve: (specifier) => resolveImport(specifier, publicDirectory(this.root)) }),
    );
    const scene = await (await this.loader).loadAsync(url);
    const { runtimeModules } = scene.source;
    if (runtimeModules.length > 0)
      throw new Error(
        `CachedLodLoader: cannot precompute "${url}": it imports ${runtimeModules.join(", ")} from a CDN at runtime, which a stored level cannot be checked against`,
      );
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
 * In a process without a document, install WebGPU and the page APIs three's loaders use, such as ProgressEvent and
 * createImageBitmap. A process with a document, such as a glts host's, has its own: a second WebGPU runtime beside the
 * host's would take over globals the host's images upload with.
 */
async function installPage(): Promise<void> {
  if (typeof document === "undefined") await webgpu();
}
