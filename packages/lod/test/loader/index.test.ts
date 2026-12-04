import { bakeImpostor, cache, CacheEntry, gltsScene, publicURL, sourceFixture } from "./fixture.js";
import { describe, expect, it, vi } from "vitest";
import { box } from "../box.js";
import { house, room } from "../house.js";
import {
  BoxGeometry,
  CompressedTexture,
  DataTexture,
  Group,
  Loader,
  LoadingManager,
  Mesh,
  MeshStandardMaterial,
  PerspectiveCamera,
  Scene,
  SphereGeometry,
  Texture,
  WebGPURenderer,
  type Object3D,
} from "three/webgpu";
import { texelPixels } from "../../src/impostor/impostor.js";
import { Lod } from "../../src/lod.js";
import { InteriorMappingMaterial } from "../../src/baked/interior/material.js";
import { ImpostorMesh } from "../../src/impostor/mesh/index.js";
import { CachedLodLoader } from "../../src/loader/index.js";
import { GPU_TIMEOUT, eventually, nextLevel, render, renderLod, renderer } from "../renderer.js";
import { encodeMaps } from "../../src/blocks/swap.js";
import { bakeCopy } from "../../src/bake.js";
import type { LodLevelRequest, LodRequest } from "../../src/loader/request.js";
import { drawnMeshes } from "../instanced/fixture.js";
import { sizeOf } from "../../src/textures.js";
import { must } from "../must.js";

vi.mock("@drawcall/cache", async () => {
  const { CacheEntry, publicURL } = await import("./fixture.js");
  return { CacheEntry, publicURL };
});
vi.mock("../../src/impostor/bake/index.js", async () => ({ bakeImpostor: (await import("./fixture.js")).bakeImpostor }));

describe("CachedLodLoader", () => {
  it("builds from an inline source on a miss and loads it lazily on a cache hit", async () => {
    const manager = new LoadingManager();
    const loader = new CachedLodLoader(manager);
    const make = vi.fn(() => box());
    const request: LodRequest = {
      source: (context) => {
        expect(context.manager).toBe(manager);
        expect(context.loader).toBe(loader);
        return make();
      },
      levels: [
        { type: "simplify", ratio: 0.5, maxPixels: 73 },
        { type: "empty", maxPixels: 1 },
      ],
    };
    const cold = await loader.loadAsync(request);
    expect(make).toHaveBeenCalledTimes(1);
    await cold[1]?.load?.();
    new Lod(cold).dispose();
    make.mockClear();

    const warm = await loader.loadAsync(request);
    expect(make).not.toHaveBeenCalled();
    const [source, simplified] = await Promise.all([warm[0]?.load?.(), warm[1]?.load?.()]);
    expect(source?.isObject3D && simplified?.isObject3D).toBe(true);
    expect(make).toHaveBeenCalledTimes(1);
    new Lod(warm).dispose();

    // The shape is cached, but a different simplification still needs a fresh source to build.
    const changed = await loader.loadAsync({ source: request.source, levels: [{ type: "simplify", ratio: 1, maxPixels: 73 }] });
    expect((await changed[1]?.load?.())?.isObject3D).toBe(true);
    new Lod(changed).dispose();
  });

  it("describes a prebuilt impostor at its measured sharpness before loading it", { timeout: GPU_TIMEOUT }, async () => {
    class BuildLoader extends CachedLodLoader {
      protected override readonly buildsAll = true;
    }
    const { manager } = sourceFixture(() => gltsScene(new Mesh(new BoxGeometry(), new MeshStandardMaterial())));
    const request: LodRequest = { url: "/fitted.glb", levels: [{ type: "impostor" }, { type: "empty", maxPixels: 0.01 }] };
    const built = await new BuildLoader(manager).loadAsync(request);
    const browser = new CachedLodLoader();
    cache.loaded.length = 0;
    const levels = await browser.loadAsync(request);
    expect(cache.loaded).toEqual([true]);
    const mesh = await levels[1]?.load?.();
    if (!(mesh instanceof ImpostorMesh)) throw new Error("Expected impostor");
    expect(levels[1]?.maxPixels).toBe(texelPixels(mesh.impostor));
    expect(built[1]?.maxPixels).toBe(levels[1]?.maxPixels);
    new Lod(levels).dispose();
    new Lod(built).dispose();
  });

  it("loads the baking auxiliaries only on a cache miss, relative to the source as written", async () => {
    const manager = new LoadingManager();
    manager.setURLModifier((url) => {
      if (url.startsWith("resolved/")) throw new Error("URL modifier applied twice");
      return url.replace("models/", "resolved/");
    });
    const handler = new Loader<Object3D>();
    const load = vi.fn(async (url: string) => {
      const scene = url === "models/rooms.glts#bake" ? room() : url === "models/house.glts?part=low" ? box() : house().add(room());
      return gltsScene(...(scene instanceof Group ? [...scene.children] : [scene]));
    });
    handler.loadAsync = load;
    manager.addHandler(/\.glts$/, handler);
    const request: LodRequest = {
      url: "house.glts?variant=2",
      levels: [{ type: "baked", low: "?part=low", interior: "rooms.glts#bake", textureSize: 32, maxPixels: 100 }],
    };
    const loader = new CachedLodLoader(manager).setPath("models/");
    const cold = (await loader.loadAsync(request))[1];
    if (!cold?.load) throw new Error("Expected a lazy baked level");
    await cold.load();
    // The source measured for the shape, which the build reuses, then the low shell and rooms.
    expect(load).toHaveBeenCalledTimes(3);
    const warm = await loader.loadAsync(request);
    const baked = await warm[1]?.load?.();
    expect(load).toHaveBeenCalledTimes(3);
    if (!(baked instanceof Mesh) || !(baked.material instanceof InteriorMappingMaterial)) throw new Error("Expected restored baked windows");
    expect(baked.material.rooms?.boxes).toHaveLength(1);
    const source = warm[0];
    if (!source?.load) throw new Error("Expected deferred GLTS source");
    expect((await source.load()).children).toHaveLength(house().children.length + 1);
    expect(load).toHaveBeenLastCalledWith("models/house.glts?variant=2");
    expect(load).toHaveBeenCalledTimes(4);
  }, 120_000);

  it("bakes onto rooms picked from the source, which it frees once with the source, and frees a fresh shell and room", async () => {
    const freed = vi.fn();
    const watched = <T extends Mesh>(mesh: T, name: string) => {
      mesh.geometry.addEventListener("dispose", () => freed(name));
      return mesh;
    };
    const request: LodRequest = {
      source: () => house().add(watched(room(), "source room")),
      levels: [
        { type: "baked", low: () => watched(box(), "low"), interior: ({ source }) => source.children.slice(-1), textureSize: 32, maxPixels: 100 },
        { type: "baked", low: () => box(), interior: () => [watched(room(), "fresh room")], textureSize: 32, maxPixels: 50 },
      ],
    };
    const levels = await new CachedLodLoader().loadAsync(request);
    for (const level of levels.slice(1)) {
      const baked = await level.load?.();
      if (!(baked instanceof Mesh) || !(baked.material instanceof InteriorMappingMaterial)) throw new Error("Expected baked windows");
      expect(baked.material.rooms?.boxes).toHaveLength(1);
    }
    // Each level builds from a source of its own, freed with its room; the shell and the fresh room are freed after their build.
    expect(freed.mock.calls.flat().sort()).toEqual(["fresh room", "low", "source room", "source room"]);
  }, 120_000);

  it("refuses an inline low that is part of the source", async () => {
    const request: LodRequest = { source: () => house(), levels: [{ type: "baked", low: ({ source }) => must(source.children[0]), maxPixels: 100 }] };
    const levels = await new CachedLodLoader().loadAsync(request);
    await expect(levels[1]?.load?.()).rejects.toThrow(/shell of its own/);
  });

  it("refuses an inline interior that returns a group of rooms, and frees it", async () => {
    const freed = vi.fn();
    const rooms = () => {
      const made = room();
      made.geometry.addEventListener("dispose", freed);
      return new Group().add(made);
    };
    const level: LodLevelRequest = { type: "baked", low: () => box(), interior: () => [], maxPixels: 100 };
    // A group, rather than its rooms in an array, as untyped code may return.
    Reflect.set(level, "interior", rooms);
    const request: LodRequest = { source: () => house(), levels: [level] };
    const levels = await new CachedLodLoader().loadAsync(request);
    await expect(levels[1]?.load?.()).rejects.toThrow(/array of Object3Ds/);
    expect(freed).toHaveBeenCalledOnce();
  });

  it("builds a deferred level only on demand, from a source without onLevel effects, with materials and maps of its own", async () => {
    const { manager, load } = sourceFixture(() => {
      const map = new DataTexture(new Uint8Array([86, 98, 43, 0, 86, 98, 43, 255]), 2, 1);
      map.needsUpdate = true;
      const material = new MeshStandardMaterial({ map, alphaTest: 0.5 });
      return {
        scene: new Group().add(new Mesh(new SphereGeometry(1, 12, 8), material), new Mesh(new SphereGeometry(1, 12, 8), material.clone()).translateX(2)),
      };
    }, /\.glb$/);
    const onLevel = (object: Object3D, index: number) => {
      if (index === 2) return;
      const first = object.children[0];
      if (!(first instanceof Mesh)) throw new Error("Expected mesh source");
      object.traverse((node) => {
        if (node instanceof Mesh) node.material = first.material;
      });
    };
    const loader = new CachedLodLoader(manager, { onLevel }).setPath("/models/");
    const request: LodRequest = { url: "tree.glb?seed=2", levels: [{ type: "simplify", ratio: 0.5, maxPixels: 100 }, { type: "impostor" }] };
    await loader.loadAsync(request);
    expect(load).toHaveBeenCalledExactlyOnceWith("/models/tree.glb?seed=2");
    // Only the shape: the impostor's default threshold needs no build.
    expect(cache.saved).toHaveLength(1);
    const warm = await loader.loadAsync(request);
    expect(load).toHaveBeenCalledOnce();
    const source = warm[0];
    const detail = warm[1];
    if (!source?.load || !detail?.load) throw new Error("Expected deferred mesh levels");
    // The simplified level is built from a source without onLevel effects, and loads without the source.
    const simplified = await detail.load();
    expect(load).toHaveBeenCalledTimes(2);
    expect(cache.saved).toHaveLength(2);
    const original = await source.load();
    expect(load).toHaveBeenCalledTimes(3);
    const released = vi.fn();
    for (let index = 0; index < 2; index++) {
      const sourceMesh = original.children[index];
      const detailMesh = simplified.children[index];
      if (!(sourceMesh instanceof Mesh) || !(detailMesh instanceof Mesh) || !(sourceMesh.material instanceof MeshStandardMaterial))
        throw new Error("Expected original and simplified meshes");
      sourceMesh.geometry.addEventListener("dispose", released);
      if (!(detailMesh.material instanceof MeshStandardMaterial)) throw new Error("Expected a stored standard material");
      expect(detailMesh.material).not.toBe(sourceMesh.material);
      expect([detailMesh.material.alphaTest, sizeOf(must(detailMesh.material.map))]).toEqual([0.5, { width: 2, height: 1 }]);
      if (!(sourceMesh.material.map instanceof DataTexture)) throw new Error("Expected original texture");
      expect(sourceMesh.material.map.image.data).toEqual(new Uint8Array([86, 98, 43, 0, 86, 98, 43, 255]));
    }
    // The last Lod holding the levels frees what the loader loaded, whoever asked for it.
    new Lod(warm).dispose();
    expect(released).toHaveBeenCalledTimes(2);
    const rewarmed = (await loader.loadAsync(request))[1];
    if (!rewarmed?.load) throw new Error("Expected lazy simplified level");
    await rewarmed.load();
    expect(load).toHaveBeenCalledTimes(3);
    expect(cache.saved).toHaveLength(2);
  });

  it("frees what it loaded once the last Lod holding the levels, clones included, is disposed", { timeout: GPU_TIMEOUT }, async () => {
    const { manager } = sourceFixture(() => ({ scene: new Group().add(new Mesh(new SphereGeometry(1, 12, 8), new MeshStandardMaterial())) }), /\.glb$/);
    const levels = await new CachedLodLoader(manager).loadAsync({ url: "/models/shared.glb", levels: [{ type: "simplify", ratio: 0.5, maxPixels: 100 }] });
    const [first, second] = [new Lod(levels), new Lod(levels)];
    const clone = first.clone();
    // Only the simplified level draws.
    for (const lod of [first, second, clone]) lod.forceLevel = 1;
    second.position.z = -4;
    const scene = new Scene().add(second);
    const camera = new PerspectiveCamera(60, 1, 0.1, 100);
    try {
      await nextLevel(second, camera);
      const mesh = second.levels[1]?.object?.children[0];
      if (!(mesh instanceof Mesh)) throw new Error("Expected a simplified mesh");
      const freed = vi.fn();
      mesh.geometry.addEventListener("dispose", freed);
      mesh.material.addEventListener("dispose", freed);
      first.dispose();
      clone.dispose();
      expect(freed).not.toHaveBeenCalled();
      expect((await render(scene, camera)).some((byte) => byte > 0)).toBe(true);
      second.dispose();
      // Once its compiles have finished, the last holder frees the simplified level's geometry and material.
      await eventually(() => expect(freed).toHaveBeenCalledTimes(2));
      // The freed levels are spent.
      expect(() => new Lod(levels)).toThrow("call loadAsync again");
    } finally {
      for (const lod of [first, second, clone]) lod.dispose();
    }
  });

  it("gives a level without maxPixels half its finer neighbour's threshold, without building it", async () => {
    const { manager } = sourceFixture(() => new Mesh(new SphereGeometry(1, 24, 16), new MeshStandardMaterial()), /\.glb$/);
    const levels = await new CachedLodLoader(manager).loadAsync({
      url: "/defaulted.glb",
      levels: [
        { type: "simplify", ratio: 0.2 },
        { type: "impostor", maxPixels: 20 },
      ],
    });
    expect(levels.map((level) => level.maxPixels)).toEqual([Infinity, 512, 20]);
    // The shape alone.
    expect(cache.saved).toHaveLength(1);
  });

  it("rejects a derived level that extends beyond the source's bounds, which every level declares", async () => {
    const { manager } = sourceFixture(
      (url) => new Mesh(url.includes("part=low") ? new BoxGeometry(3, 3, 3) : new BoxGeometry(), new MeshStandardMaterial()),
      /\.glb$/,
    );
    const request: LodRequest = { url: "/shell.glb", levels: [{ type: "baked", low: "?part=low", textureSize: 32, maxPixels: 100 }] };
    const baked = (await new CachedLodLoader(manager).loadAsync(request))[1];
    await expect(baked?.load?.()).rejects.toThrow("extends beyond the source's bounds");
    expect(cache.saved.map(({ options }) => options.dependencies?.level)).toEqual([{ value: { url: "/shell.glb", level: { type: "shape", impostors: [] } } }]);
  });

  it("disposes the source measured for the shape once no level is left to build from it", async () => {
    const sources: Mesh[] = [];
    const { manager, load } = sourceFixture(() => sources[sources.push(new Mesh(new BoxGeometry(), new MeshStandardMaterial())) - 1]);
    const request: LodRequest = { url: "/spare.glb", levels: [{ type: "impostor", maxPixels: 100 }] };
    const loader = new CachedLodLoader(manager);
    await (await loader.loadAsync(request))[1]?.load?.();
    // A cached level and a shape to measure again: the source measured is left over once the level has loaded.
    for (const [key] of cache.files) if (key.includes('"type":"shape"')) cache.files.delete(key);
    const levels = await loader.loadAsync(request);
    expect(load).toHaveBeenCalledTimes(2);
    const disposed = vi.fn();
    sources[1]?.geometry.addEventListener("dispose", disposed);
    await levels[1]?.load?.();
    expect(load).toHaveBeenCalledTimes(2);
    expect(disposed).toHaveBeenCalledOnce();
  });

  it("disposes the source measured for the shape with a Lod disposed before any level loaded", async () => {
    const sources: Mesh[] = [];
    const { manager } = sourceFixture(() => sources[sources.push(new Mesh(new BoxGeometry(), new MeshStandardMaterial())) - 1]);
    const levels = await new CachedLodLoader(manager).loadAsync({ url: "/unused.glb", levels: [{ type: "impostor", maxPixels: 100 }] });
    const disposed = vi.fn();
    sources[0]?.geometry.addEventListener("dispose", disposed);
    new Lod(levels).dispose();
    expect(disposed).toHaveBeenCalledOnce();
  });

  it("loads the source level once however often its load is called while it stays loaded", async () => {
    const { manager, load } = sourceFixture(() => new Mesh(new SphereGeometry(1, 12, 8), new MeshStandardMaterial()));
    const loader = new CachedLodLoader(manager);
    const request: LodRequest = { url: "/direct.glb", levels: [{ type: "simplify", ratio: 0.5, maxPixels: 100 }] };
    await (await loader.loadAsync(request))[1]?.load?.();
    load.mockClear();
    const [source] = await loader.loadAsync(request);
    if (!source?.load) throw new Error("Expected a deferred source level");
    const object = await source.load();
    expect(await source.load()).toBe(object);
    expect(load).toHaveBeenCalledOnce();
  });

  it("draws the source's image maps as blocks, not maps its onLevel adds", { timeout: GPU_TIMEOUT }, async () => {
    const added = new Texture(await createImageBitmap(new ImageData(8, 8)));
    const { manager } = sourceFixture(async () => {
      const map = new Texture(await createImageBitmap(new ImageData(8, 8)));
      return new Mesh(new SphereGeometry(1, 12, 8), new MeshStandardMaterial({ map }));
    });
    const loader = new CachedLodLoader(manager, {
      onLevel: (object, index) => {
        if (index === 0) object.traverse((node) => node instanceof Mesh && Object.assign(node.material, { emissiveMap: added }));
      },
    });
    const lod = new Lod(await loader.loadAsync({ url: "/direct.glb", levels: [{ type: "simplify", ratio: 0.5, maxPixels: 100 }] }));
    lod.forceLevel = 0;
    lod.position.z = -4;
    new Scene().add(lod);
    const camera = new PerspectiveCamera(60, 1, 0.1, 100);
    try {
      // the coarsest level that draws arrives first
      while (!lod.levels[0]?.object) await nextLevel(lod, camera);
      const mesh = lod.levels[0].object.getObjectByProperty("isMesh", true);
      if (!(mesh instanceof Mesh) || !(mesh.material instanceof MeshStandardMaterial)) throw new Error("Expected the source mesh");
      expect([mesh.material.map, mesh.material.emissiveMap].map((map) => map instanceof CompressedTexture)).toEqual([true, false]);
    } finally {
      lod.dispose();
    }
  });

  it("draws a reloaded source's maps as blocks again, and refuses a source that gives its material again", { timeout: GPU_TIMEOUT }, async () => {
    let shared: MeshStandardMaterial | undefined;
    const { manager } = sourceFixture(async (url) => {
      const fresh = async () => new MeshStandardMaterial({ map: new Texture(await createImageBitmap(new ImageData(8, 8))) });
      const material = url.includes("shared") ? (shared ??= await fresh()) : await fresh();
      return new Mesh(new SphereGeometry(1, 12, 8), material);
    });
    const request = (url: string): LodRequest => ({ url, levels: [{ type: "simplify", ratio: 0.5, maxPixels: 100 }] });
    const mapOf = (object: Object3D) => {
      const mesh = object.getObjectByProperty("isMesh", true);
      if (!(mesh instanceof Mesh) || !(mesh.material instanceof MeshStandardMaterial)) throw new Error("Expected the source mesh");
      return mesh.material.map;
    };
    for (const url of ["/fresh.glb", "/shared.glb"]) {
      const [source] = await new CachedLodLoader(manager).loadAsync(request(url));
      if (!source?.load || !source.unload) throw new Error("Expected a deferred source level");
      const first = await source.load();
      await encodeMaps(first, renderer);
      expect(mapOf(first)).toBeInstanceOf(CompressedTexture);
      source.unload(first);
      if (url === "/shared.glb") {
        await expect(source.load()).rejects.toThrow(/anew at each load/);
        continue;
      }
      const second = await source.load();
      await encodeMaps(second, renderer);
      expect(mapOf(second)).toBeInstanceOf(CompressedTexture);
      source.unload(second);
    }
  });

  it("refuses to bake a drawn Lod's source level, which it draws as blocks", { timeout: GPU_TIMEOUT }, async () => {
    const { manager } = sourceFixture(async () => {
      const map = new Texture(await createImageBitmap(new ImageData(8, 8)));
      return new Mesh(new SphereGeometry(1, 12, 8), new MeshStandardMaterial({ map }));
    });
    const levels = await new CachedLodLoader(manager).loadAsync({ url: "/drawn.glb", levels: [{ type: "simplify", ratio: 0.5, maxPixels: 100 }] });
    const [drawn, baked] = [new Lod(levels), new Lod(levels)];
    drawn.forceLevel = 0;
    drawn.position.z = -4;
    new Scene().add(drawn);
    const camera = new PerspectiveCamera(60, 1, 0.1, 100);
    try {
      while (!drawn.levels[0]?.object) await nextLevel(drawn, camera);
      await expect(bakeCopy(new Group().add(baked))).rejects.toThrow(/GPU blocks of its own/);
    } finally {
      for (const lod of [drawn, baked]) lod.dispose();
    }
  });

  it("makes a level anew at the next load after a load of it failed", async () => {
    let offline = false;
    const { manager } = sourceFixture(() => {
      if (offline) throw new Error("offline");
      return new Mesh(new SphereGeometry(1, 12, 8), new MeshStandardMaterial());
    });
    const loader = new CachedLodLoader(manager);
    const request: LodRequest = { url: "/retry.glb", levels: [{ type: "simplify", ratio: 0.5, maxPixels: 100 }] };
    await (await loader.loadAsync(request))[1]?.load?.();
    const [source] = await loader.loadAsync(request);
    if (!source?.load || !source.unload) throw new Error("Expected a deferred source level that unloads");
    offline = true;
    await expect(source.load()).rejects.toThrow("offline");
    offline = false;
    expect((await source.load()).isObject3D).toBe(true);
  });

  it("frees a level once every load of it is unloaded, and loads it again from its stored bytes", async () => {
    const { manager, load } = sourceFixture(() => new Mesh(new SphereGeometry(1, 12, 8), new MeshStandardMaterial()));
    const loader = new CachedLodLoader(manager);
    const request: LodRequest = { url: "/reload.glb", levels: [{ type: "simplify", ratio: 0.5, maxPixels: 100 }] };
    await (await loader.loadAsync(request))[1]?.load?.();
    load.mockClear();
    const { load: loadLevel, unload } = (await loader.loadAsync(request))[1] ?? {};
    if (!loadLevel || !unload) throw new Error("Expected a deferred level that unloads");
    const [first, second] = await Promise.all([loadLevel(), loadLevel()]);
    expect(second).toBe(first);
    const mesh = first.getObjectsByProperty("isMesh", true)[0];
    if (!(mesh instanceof Mesh)) throw new Error("Expected a simplified mesh");
    const freed = vi.fn();
    mesh.geometry.addEventListener("dispose", () => freed("geometry"));
    mesh.material.addEventListener("dispose", () => freed("material"));
    unload(first);
    expect(freed).not.toHaveBeenCalled();
    unload(second);
    expect(freed.mock.calls).toEqual([["geometry"], ["material"]]);
    const again = await loadLevel();
    expect(again).not.toBe(first);
    expect(load).not.toHaveBeenCalled();
    unload(again);
    expect(() => unload(again)).toThrow("unloaded more often than it was loaded");
  });

  it("reads the last level of a ladder that ends drawn alongside the ladder, handing it to the level's load", async () => {
    const { manager } = sourceFixture(() => new Mesh(new SphereGeometry(1, 12, 8), new MeshStandardMaterial()));
    const loader = new CachedLodLoader(manager);
    const levels: LodLevelRequest[] = [
      { type: "simplify", ratio: 0.5, maxPixels: 200 },
      { type: "simplify", ratio: 0.1, maxPixels: 50 },
    ];
    const request: LodRequest = { url: "/coarse.glb", levels };
    const cold = await loader.loadAsync(request);
    await Promise.all(cold.map((level) => level.load?.()));
    cache.loaded.length = 0;
    const [, , coarsest] = await loader.loadAsync(request);
    // Before any camera: the last level, then the shape.
    expect(cache.loaded).toEqual([true, true]);
    await coarsest?.load?.();
    expect(cache.loaded).toEqual([true, true]);
    // Ending empty, a ladder may never draw: only its shape is read.
    cache.loaded.length = 0;
    await loader.loadAsync({ ...request, levels: [...levels, { type: "empty", maxPixels: 1 }] });
    expect(cache.loaded).toEqual([true]);
  });

  it("preloads a placed source when it is the only drawable, on cold and warm loads", async () => {
    const { manager, load } = sourceFixture(() => new Mesh(new BoxGeometry(), new MeshStandardMaterial()).translateX(7), /\.glb$/);
    const request: LodRequest = { url: "/source.glb", levels: [{ type: "empty", maxPixels: 1 }] };
    const loader = new CachedLodLoader(manager);
    for (let run = 0; run < 2; run++) {
      const levels = await loader.loadAsync(request);
      expect(levels[0]?.object?.position.x).toBe(7);
      expect(levels[1]?.object?.children).toEqual([]);
    }
    expect(load).toHaveBeenCalledTimes(2);
  });

  it("bakes with a renderer of its own, freed with the last levels a Lod held, or by dispose", async () => {
    const { manager } = sourceFixture(() => new Mesh(new BoxGeometry(), new MeshStandardMaterial()), /\.glb$/);
    const loader = new CachedLodLoader(manager);
    const bake = async (url: string) => {
      const levels = await loader.loadAsync({ url, levels: [{ type: "impostor", maxPixels: 100 }] });
      await levels[1]?.load?.();
      const renderer = bakeImpostor.mock.calls.at(-1)?.[1];
      if (!(renderer instanceof WebGPURenderer)) throw new Error("Expected the loader's renderer");
      return { levels, disposed: vi.spyOn(renderer, "dispose") };
    };
    const held = await bake("/held.glb");
    new Lod(held.levels).dispose();
    await eventually(() => expect(held.disposed).toHaveBeenCalledOnce());
    const kept = await bake("/kept.glb");
    void loader.dispose();
    await eventually(() => expect(kept.disposed).toHaveBeenCalledOnce());
  });

  it("reuses cached levels when only a switch threshold or draw option changes", async () => {
    const { manager, load } = sourceFixture(() => new Mesh(new BoxGeometry(), new MeshStandardMaterial()), /\.glb$/);
    const loader = new CachedLodLoader(manager);
    const levels = (empty: number, parallax: number) =>
      loader.loadAsync({
        url: "/switch.glb",
        levels: [
          { type: "impostor", maxPixels: 100, draw: { parallax } },
          { type: "empty", maxPixels: empty },
        ],
      });
    const cold = await levels(10, 1);
    const coldImpostor = await cold[1]?.load?.();
    const saved = cache.saved.length;
    const loads = load.mock.calls.length;
    const warm = await levels(20, 0);
    const warmImpostor = await warm[1]?.load?.();
    expect(cache.saved).toHaveLength(saved);
    expect(bakeImpostor).toHaveBeenCalledOnce();
    expect(load).toHaveBeenCalledTimes(loads);
    expect(cold.map((level) => level.maxPixels)).toEqual([Infinity, 100, 10]);
    expect(warm.map((level) => level.maxPixels)).toEqual([Infinity, 100, 20]);
    expect([coldImpostor, warmImpostor].map((object) => (object instanceof ImpostorMesh ? object.options.parallax : undefined))).toEqual([1, 0]);
  });

  it("keys levels of an app served below Vite's base as at the root", async () => {
    const request: LodRequest = { url: "/prefix.glb", levels: [{ type: "simplify", ratio: 0.5, maxPixels: 100 }] };
    const source = () => new Mesh(new BoxGeometry(), new MeshStandardMaterial());
    cache.base = "/app/";
    const prefixed = sourceFixture(source, /\.glb$/).manager;
    prefixed.setURLModifier((url) => (url.startsWith("/") ? publicURL(url) : url));
    const cold = await new CachedLodLoader(prefixed).loadAsync(request);
    await cold[1]?.load?.();
    expect(cache.saved).toHaveLength(2);
    cache.base = "/";
    cache.loaded.length = 0;
    const root = await new CachedLodLoader(sourceFixture(source, /\.glb$/).manager).loadAsync(request);
    await root[1]?.load?.();
    expect(cache.loaded).toEqual([true, true]);
  });

  it("builds a deferred level again when the cache skips saving", async () => {
    const save = vi.spyOn(CacheEntry.prototype, "save").mockResolvedValue();
    try {
      const { manager, load } = sourceFixture(() => new Mesh(new SphereGeometry(1, 12, 8), new MeshStandardMaterial()), /\.glb$/);
      const levels = await new CachedLodLoader(manager).loadAsync({
        url: "/unsaved.glb",
        levels: [{ type: "simplify", ratio: 0.5, maxPixels: 100 }, { type: "impostor" }],
      });
      expect(save).toHaveBeenCalled();
      expect(cache.files.size).toBe(0);
      const simplified = levels[1];
      if (!simplified?.load) throw new Error("Expected lazy simplified level");
      expect(await simplified.load()).toBeInstanceOf(Mesh);
      // Built from the source measured for the shape, and drawn without it.
      expect(load).toHaveBeenCalledOnce();
    } finally {
      save.mockRestore();
    }
  });

  it("finishes the empty level's hook before the first update, which draws nothing before the coarsest level that draws, on cold and warm loads", async () => {
    const { manager, load } = sourceFixture(() => new Mesh(new BoxGeometry(), new MeshStandardMaterial()), /\.glb$/);
    const released = vi.fn();
    const request: LodRequest = {
      url: "/culled.glb",
      levels: [
        { type: "impostor", maxPixels: 100 },
        { type: "empty", maxPixels: 10 },
      ],
    };
    const onLevel = async (object: Object3D, index: number) => {
      if (index !== 2) return;
      await Promise.resolve();
      object.position.set(2, 3, 4);
      Object.assign(object, { dispose: released });
    };
    const camera = new PerspectiveCamera(60, 1, 0.1, 100_000);
    camera.position.z = 10_000;
    camera.updateMatrixWorld();
    const loader = new CachedLodLoader(manager, { onLevel });
    for (let run = 0; run < 2; run++) {
      const levels = await loader.loadAsync(request);
      const lod = new Lod(levels);
      new Scene().add(lod);
      lod.updateMatrixWorld();
      // The first render learns the renderer, the second sorts.
      for (let i = 0; i < 2; i++) renderLod(lod, camera);
      expect(lod.error).toBeUndefined();
      // Far away the empty level would draw, but nothing does before the impostor, the coarsest level that draws.
      expect(drawnMeshes(lod).filter((mesh) => mesh.visible)).toEqual([]);
      expect(levels[2]?.object?.position.toArray()).toEqual([2, 3, 4]);
      // Nothing loaded the impostor before a renderer drew the Lod: the source gave the shape once, which its cache entry then does.
      expect(load).toHaveBeenCalledOnce();
      lod.dispose();
      expect(released).toHaveBeenCalledTimes(run + 1);
    }
  });

  // Cold, the ladder loads its source to measure the shape and preloads its empty level; warm, only the empty level.
  it.each([false, true])("releases what a ladder loaded exactly once when the empty level's hook rejects (warm: %s)", async (warm) => {
    const sources: Array<{ object: Object3D; release: ReturnType<typeof vi.fn> }> = [];
    const { manager } = sourceFixture((url) => {
      const geometry = new BoxGeometry();
      const material = new MeshStandardMaterial();
      const release = vi.fn(() => {
        geometry.dispose();
        material.dispose();
      });
      const object = Object.assign(new Scene().add(new Mesh(geometry, material)), {
        source: { url, dependencyUrls: [], packages: [], moduleHashes: {}, runtimeModules: [] },
        dispose: release,
      });
      sources.push({ object, release });
      return object;
    });
    const loader = new CachedLodLoader(manager);
    const request: LodRequest = {
      url: "/source.glts",
      levels: [
        { type: "simplify", ratio: 0.5, maxPixels: 100 },
        { type: "empty", maxPixels: 1 },
      ],
    };
    if (warm) {
      const levels = await loader.loadAsync(request);
      await levels[1]?.load?.();
      new Lod(levels).dispose();
      sources.length = 0;
    }
    const released = new Map<number, ReturnType<typeof vi.fn>>();
    const failure = new Error("level hook failed");
    const hooked = new CachedLodLoader(manager, {
      onLevel: async (object, level) => {
        if (level === 0) {
          const source = sources.find((source) => source.object === object);
          if (!source) throw new Error("Expected loaded source");
          released.set(level, source.release);
        } else {
          const release = vi.fn();
          released.set(level, release);
          if (level === 2) Object.assign(object, { dispose: release });
          else
            object.traverse((node) => {
              if (node instanceof Mesh) node.geometry.addEventListener("dispose", release);
            });
        }
        await Promise.resolve();
        if (level === 2) throw failure;
      },
    });
    await expect(hooked.loadAsync(request)).rejects.toBe(failure);
    expect(sources).toHaveLength(warm ? 0 : 1);
    for (const source of sources) expect(source.release).toHaveBeenCalledOnce();
    expect([...released.keys()]).toEqual([2]);
    for (const release of released.values()) expect(release).toHaveBeenCalledOnce();
  });
});
