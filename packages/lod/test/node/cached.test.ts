import { AsyncLocalStorage } from "node:async_hooks";
import { execFile } from "node:child_process";
import { readdir, readFile, rm, stat } from "node:fs/promises";
import { join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { promisify } from "node:util";
import { afterAll, beforeAll, expect, it, vi } from "vitest";
// The built package, as the cache plugin loads it.
import { CachedLodLoader, type LodLevelContext, type LodLevelRequest, type LodRequest } from "../../dist/node.js";
import { GLTSLoader } from "@drawcall/glts";
import { LoadingManager, type Mesh } from "three/webgpu";
import { box } from "../box.js";
import { house, room } from "../house.js";

const root = fileURLToPath(new URL(".", import.meta.url));
const directory = join(root, "public/_cache");
// @drawcall/cache's project without its plugin: the working directory, its public directory and cache.
beforeAll(() => void vi.spyOn(process, "cwd").mockReturnValue(root));
afterAll(() => rm(directory, { recursive: true, force: true }));

const saved = async () => {
  const names = (await readdir(directory)).sort();
  return Promise.all(names.map(async (name) => [name, (await stat(join(directory, name))).mtimeMs]));
};

it("builds and saves every level with the packages and, as the cache plugin warms it, the public files the ladder read", { timeout: 120_000 }, async () => {
  const request: LodRequest = {
    url: "/box.glts?size=2",
    levels: [
      { type: "simplify", ratio: 0.5, maxPixels: 100 },
      { type: "impostor", resolution: 64 },
    ],
  };
  // The plugin's global, as it warms a load: publicURL records the public files the load reads.
  const warming = new AsyncLocalStorage<{ inputs: unknown[]; modules: () => unknown[] }>();
  vi.stubGlobal("drawcallCache", { root, publicDir: join(root, "public"), loaded: new Set(), warming });
  const warm = () => warming.run({ inputs: [], modules: () => [] }, () => new CachedLodLoader().loadAsync(request));
  await warm();
  const entries = await saved();
  // The shape, the simplified level, and the impostor once per block format, each one entry file.
  expect(entries).toHaveLength(4);
  for (const [name] of entries) {
    // An entry file starts with its header's length as a little-endian u32, then the header as JSON.
    const file = await readFile(join(directory, String(name)));
    const { inputs } = JSON.parse(file.subarray(4, 4 + file.readUInt32LE(0)).toString("utf8"));
    expect(inputs.map(({ dependency }: { dependency: unknown }) => dependency)).toEqual([
      { path: "public/box.glts" },
      { path: "public/box.ts" },
      { package: "@drawcall/glts" },
      { package: "three" },
    ]);
  }
  await warm();
  expect(await saved()).toEqual(entries);
  vi.unstubAllGlobals();
});

it("runs loads on one loader concurrently, each with its own GLTSLoader, baking in turn on one device", { timeout: 120_000 }, async () => {
  const loader = new CachedLodLoader();
  const ladders = await Promise.all([
    loader.loadAsync({ url: "/box.glts?size=3", levels: [{ type: "simplify", ratio: 0.5, maxPixels: 100 }] }),
    loader.loadAsync({ url: "/box.glts?size=4", levels: [{ type: "impostor", resolution: 32 }] }),
  ]);
  expect(ladders.map((levels) => levels.length)).toEqual([2, 2]);
  // A level a camera needs once loadAsync has resolved loads the source again, through a GLTSLoader freed with the levels.
  const level = ladders[0]?.[0];
  const release = level?.hold?.();
  const source = await level?.load?.();
  expect(source?.getObjectByProperty("isMesh", true)).toBeDefined();
  const dispose = vi.spyOn(GLTSLoader.prototype, "dispose");
  try {
    release?.();
    await vi.waitFor(() => expect(dispose).toHaveBeenCalledOnce());
  } finally {
    dispose.mockRestore();
  }
});

it("fails a load that fetches what it cannot record", { timeout: 120_000 }, async () => {
  // GLTS reports the script's failure, caused by the refused fetch.
  await expect(new CachedLodLoader().loadAsync({ url: "/fetch.glts", levels: [] })).rejects.toMatchObject({
    cause: { message: expect.stringMatching(/cannot precompute/) },
  });
});

it("stores a load under its served path, from a headless .glts script's file: URL", { timeout: 120_000 }, async () => {
  const request = (url: string): LodRequest => ({ url, levels: [{ type: "simplify", ratio: 0.5, maxPixels: 100 }] });
  await new CachedLodLoader().loadAsync(request("/box.glts?size=5"));
  const entries = await saved();
  const manager = new LoadingManager();
  manager.setURLModifier((url) => new URL(url, pathToFileURL(join(root, "public/"))).href);
  await new CachedLodLoader(manager).loadAsync(request("./box.glts?size=5"));
  expect(await saved()).toEqual(entries);
});

it("stores a load under its served path when the process has a document, as a headless GLTS renderer installs", { timeout: 120_000 }, async () => {
  const request: LodRequest = { url: "/box.glts?size=6", levels: [{ type: "simplify", ratio: 0.5, maxPixels: 100 }] };
  await new CachedLodLoader().loadAsync(request);
  const entries = await saved();
  vi.stubGlobal("document", { baseURI: pathToFileURL(join(root, "public/")).href });
  try {
    await new CachedLodLoader().loadAsync(request);
  } finally {
    vi.unstubAllGlobals();
  }
  expect(await saved()).toEqual(entries);
});

it("builds baked levels that pick their rooms from one shared source, which keeps them shown and frees them once", { timeout: 120_000 }, async () => {
  // Inline functions as the cache plugin marks them.
  const inline = <F extends object>(id: string, fn: F): F => Object.defineProperty(fn, Symbol.for("@drawcall/cache.function"), { value: id });
  const rooms: Mesh[] = [];
  const freed = vi.fn();
  const baked = (maxPixels: number): LodLevelRequest => ({
    type: "baked",
    low: inline("low", () => box()),
    interior: inline("rooms", ({ source }: LodLevelContext) => source.children.slice(-1)),
    textureSize: 32,
    maxPixels,
  });
  const source = inline("house", () => {
    const made = room();
    made.geometry.addEventListener("dispose", freed);
    rooms.push(made);
    return house().add(made);
  });
  expect(await new CachedLodLoader().loadAsync({ source, levels: [baked(100), baked(50)] })).toHaveLength(3);
  // Node builds every level from one source, and frees it as loadAsync resolves.
  expect(rooms).toHaveLength(1);
  expect(rooms[0]?.visible).toBe(true);
  expect(freed).toHaveBeenCalledOnce();
});

it("builds a binary glTF's levels, which a fresh process decodes, installing page APIs only to decode", { timeout: 120_000 }, async () => {
  const request: LodRequest = {
    url: "/quad.glb",
    levels: [
      { type: "simplify", ratio: 1, maxPixels: 100 },
      { type: "impostor", resolution: 16 },
    ],
  };
  expect(await new CachedLodLoader().loadAsync(request)).toHaveLength(3);
  // Reading only stored levels installs no page APIs, until a level's WebP maps need createImageBitmap.
  const script = `
    import { CachedLodLoader } from ${JSON.stringify(new URL("../../dist/node.js", import.meta.url).href)};
    const levels = await new CachedLodLoader().loadAsync(${JSON.stringify(request)});
    if ("createImageBitmap" in globalThis) throw new Error("installed page APIs to read stored levels");
    const level = await levels[1].load();
    if (!level.getObjectByProperty("isMesh", true)) throw new Error("no mesh");
  `;
  await promisify(execFile)(process.execPath, ["--input-type=module", "--eval", script], { cwd: root, timeout: 60_000 });
});
