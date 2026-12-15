import { Loader, LoadingManager, Mesh, RGBAFormat, Scene, type Object3D, type Renderer } from "three/webgpu";
import { beforeEach, vi } from "vitest";

import { boundingBox } from "../../src/source/detail.js";
import type { Impostor } from "../../src/impostor/impostor.js";

export const cache = {
  /** Vite's base, below which the page serves public files. */
  base: "/",
  files: new Map<string, Uint8Array>(),
  /** Whether each load() hit. */
  loaded: new Array<boolean>(),
  saved: new Array<string>(),
};

// Simulate warming once and then reading single outputs in the browser tests.
export class CacheEntry<V> {
  private readonly key: string;
  private pending?: Promise<Record<string, Uint8Array>>;
  constructor(
    private readonly options: {
      version: string;
      inputs: unknown;
      resolve(): Promise<V>;
      compute(inputs: unknown, values: V): Promise<Record<string, Uint8Array>>;
    },
  ) {
    this.key = JSON.stringify([options.version, options.inputs]);
  }
  async load(output: string) {
    const bytes = cache.files.get(this.key + output);
    cache.loaded.push(bytes !== undefined);
    if (bytes) return bytes;
    this.pending ??= this.options
      .resolve()
      .then((values) => this.options.compute(this.options.inputs, values))
      .then((files) => {
        cache.saved.push(this.key);
        for (const [name, data] of Object.entries(files)) cache.files.set(this.key + name, data);
        return files;
      });
    return (await this.pending)[output];
  }
}

/** @drawcall/cache's `resolvePublicURL` in browsers, for public file paths: the path below Vite's base. */
export const resolvePublicURL = (path: string) => cache.base + path.replace(/^\//, "");

/** A minimal impostor with the box a real bake of `source` has. */
export function impostorOf(source: Object3D): Impostor {
  const box = boundingBox(source);
  return {
    version: 4,
    layout: "full",
    frames: 2,
    size: 8,
    box: [...box.min.toArray(), ...box.max.toArray()],
    halfSize: 2,
    maps: ["base", "normalDepth", "orm"],
    layers: Array.from({ length: 3 }, () => ({ format: RGBAFormat, mipmaps: [8, 4, 2].map((size) => new Uint8Array(size * size * 4)) })),
  };
}

export const bakeImpostor = vi.fn<(source: Object3D, renderer: Renderer) => Promise<Impostor>>(async (source) => impostorOf(source));

beforeEach(() => {
  cache.base = "/";
  cache.loaded.length = cache.saved.length = 0;
  cache.files.clear();
  bakeImpostor.mockReset().mockImplementation(async (source) => impostorOf(source));
});

export function sourceFixture(make: (url: string) => unknown, extension = /\.(glts|gltf|glb)$/) {
  const manager = new LoadingManager();
  const handler = new Loader<unknown>();
  const load = vi.fn(async (url: string) => make(url));
  handler.loadAsync = load;
  manager.addHandler(extension, handler);
  return { manager, load, handler };
}

/** A scene holding `objects`, as GLTSLoader loads it: with a `dispose` of its own that frees what it holds. */
export function gltsScene(...objects: Object3D[]): Scene {
  // Object3D.add with no object logs an error.
  const scene = new Scene();
  for (const object of objects) scene.add(object);
  const dispose = () =>
    scene.traverse((node) => {
      if (!(node instanceof Mesh)) return;
      node.geometry.dispose();
      for (const material of [node.material].flat()) material.dispose();
    });
  return Object.assign(scene, { source: {}, dispose });
}
