import { GLTSLoader } from "@drawcall/glts";
import { Box3, BoxGeometry, LoadingManager, Mesh, MeshBasicMaterial, Scene, Texture } from "three/webgpu";
import { expect, it, vi } from "vitest";
import { disposeRecursive } from "../src/dispose.js";
import { Lod } from "../src/lod.js";
import { isGLTSScene, isMesh } from "../src/three.js";
import { simplify } from "../src/simplify/index.js";

it("lets a GLTS source release its resources while preserving shared host textures", async () => {
  const texture = new Texture();
  const disposed = vi.spyOn(texture, "dispose");
  const cleanup = vi.fn();
  const fetch = vi.spyOn(globalThis, "fetch").mockResolvedValue(
    new Response(`
    import { scene, onDispose } from "@drawcall/glts";
    import { BoxGeometry, Mesh, MeshBasicMaterial } from "three";
    import { texture, cleanup } from "host";
    const geometry = new BoxGeometry();
    const material = new MeshBasicMaterial({ map: texture });
    scene.add(new Mesh(geometry, material));
    onDispose(() => { geometry.dispose(); material.dispose(); cleanup(); });
  `),
  );
  const loader = new GLTSLoader(new LoadingManager(), { modules: { host: { texture, cleanup } } });
  try {
    const source = await loader.loadAsync("https://assets.test/owned.glts");
    // A clone is a plain Scene: disposing it fires its draw state's release, not the script's.
    expect(isGLTSScene(source)).toBe(true);
    expect(isGLTSScene(source.clone())).toBe(false);
    expect(isGLTSScene(Object.assign(new Scene(), { source: source.source }))).toBe(false);
    const mesh = source.children[0];
    if (!(mesh instanceof Mesh) || Array.isArray(mesh.material)) throw new Error("Missing source mesh");
    const geometryDisposed = vi.fn();
    const materialDisposed = vi.fn();
    mesh.geometry.addEventListener("dispose", geometryDisposed);
    mesh.material.addEventListener("dispose", materialDisposed);
    // A simplified copy draws with its materials: only the source frees them.
    const coarse = await simplify(source);
    disposeRecursive(coarse, { materials: false });
    expect(materialDisposed).not.toHaveBeenCalled();
    disposeRecursive(source);
    expect(cleanup).toHaveBeenCalledOnce();
    expect(geometryDisposed).toHaveBeenCalledOnce();
    expect(materialDisposed).toHaveBeenCalledOnce();
    expect(disposed).not.toHaveBeenCalled();
  } finally {
    loader.dispose();
    fetch.mockRestore();
    disposed.mockRestore();
    texture.dispose();
  }
});

it("frees a template's textures but leaves their ImageBitmap to the copies that still share it", async () => {
  const image = await createImageBitmap(new ImageData(1, 1));
  const map = new Texture(image);
  const disposed = vi.spyOn(map, "dispose");
  const source = new Mesh(new BoxGeometry(), new MeshBasicMaterial({ map }));
  const lod = new Lod([{ object: source }]);
  disposeRecursive(source);
  expect(disposed).toHaveBeenCalled();
  // A closed bitmap has no size: the copy could no longer upload it.
  expect(image.width).toBe(1);
  lod.dispose();
});

it("leaves given objects to whoever made them, and holds each level once per Lod, a copy included, until disposed", () => {
  const source = new Mesh(new BoxGeometry(), new MeshBasicMaterial());
  const freed = vi.fn();
  source.geometry.addEventListener("dispose", freed);
  source.material.addEventListener("dispose", freed);
  const released = vi.fn();
  const hold = vi.fn(() => released);
  const load = vi.fn(async () => new Mesh());
  const levels = [
    { object: source, hold },
    { load, maxPixels: 10, box: new Box3().setFromArray([-1, -1, -1, 1, 1, 1]), hold },
  ];
  const lod = new Lod(levels);
  const copy = lod.clone();
  expect(hold).toHaveBeenCalledTimes(2);
  lod.dispose();
  expect(released).toHaveBeenCalledOnce();
  copy.dispose();
  expect(released).toHaveBeenCalledTimes(2);
  expect(load).not.toHaveBeenCalled();
  expect(freed).not.toHaveBeenCalled();
});

it("frees the draw state of every mesh a Lod draws once, its level meshes' and its sentinel's, of the source and of each copy", () => {
  const geometry = new BoxGeometry();
  const lod = new Lod([{ object: new Mesh(geometry, new MeshBasicMaterial()) }]);
  const copy = lod.clone();
  const meshes = [lod, copy].flatMap((drawn) => drawn.children.filter(isMesh));
  // A level mesh and a sentinel each.
  expect(meshes).toHaveLength(4);
  // Three frees a draw's render object, with its bindings, once its mesh is disposed; its geometry's buffers once that is.
  const freed = new Map<object, number>();
  const count = (target: object) => () => freed.set(target, (freed.get(target) ?? 0) + 1);
  for (const mesh of meshes) {
    mesh.addEventListener("dispose", count(mesh));
    mesh.geometry.addEventListener("dispose", count(mesh.geometry));
  }
  const targets = meshes.flatMap((mesh) => [mesh, mesh.geometry]);
  expect(new Set(targets).size).toBe(targets.length);
  lod.dispose();
  copy.dispose();
  lod.dispose();
  // A level mesh's geometry draws the level's buffers, which another Lod may still draw: it goes once they do.
  const overLevel = new Set<object>(meshes.map((mesh) => mesh.geometry).filter((drawn) => drawn.index === geometry.index));
  expect(overLevel.size).toBe(2);
  expect(targets.map((target) => freed.get(target))).toEqual(targets.map((target) => (overLevel.has(target) ? undefined : 1)));
  geometry.dispose();
  expect(targets.map((target) => freed.get(target))).toEqual(targets.map(() => 1));
});
