import {
  AmbientLight,
  Cache,
  CompressedTexture,
  DataTexture,
  Mesh,
  MeshBasicNodeMaterial,
  PerspectiveCamera,
  PlaneGeometry,
  Scene,
  SRGBColorSpace,
  Texture,
} from "three/webgpu";
import { texture } from "three/tsl";
import { expect, it } from "vitest";
import { drawForBake, encodeMaps, encodeSourceLater } from "../../src/blocks/swap.js";
import { decodeMeshAsync, encodeMeshAsync } from "../../src/codec/mesh.js";
import { disposeRecursive } from "../../src/dispose.js";
import { bakeRenderer, GPU_TIMEOUT, render, renderer } from "../renderer.js";
import { must } from "../must.js";

/** A decoded plane drawing `map`, its colour node sampling the map too. */
async function decoded(map: Texture): Promise<{ mesh: Mesh; material: MeshBasicNodeMaterial }> {
  const mesh = await decodeMeshAsync(await encodeMeshAsync(new Mesh(new PlaneGeometry(2, 2), new MeshBasicNodeMaterial({ map })), { renderer: bakeRenderer }));
  if (!(mesh instanceof Mesh) || !(mesh.material instanceof MeshBasicNodeMaterial)) throw new Error("expected a decoded plane");
  return { mesh, material: mesh.material };
}

it(
  "replaces decoded maps with blocks on the renderer that draws them, in material slots and nodes alike",
  async () => {
    const data = Uint8Array.from({ length: 32 * 32 * 4 }, (_, i) => [((i >> 2) % 32) * 8, (i >> 7) * 8, 128, 255][i % 4] ?? 0);
    const map = new DataTexture(data, 32, 32);
    map.colorSpace = SRGBColorSpace;
    map.needsUpdate = true;
    const { mesh, material } = await decoded(map);
    const node = texture(must(material.map));
    material.colorNode = node;
    const camera = new PerspectiveCamera(40, 1, 0.1, 10);
    camera.position.z = 3;
    const scene = new Scene().add(new AmbientLight(), mesh);
    const before = await render(scene, camera);
    await encodeMaps(mesh, renderer);
    expect([material.map, node.value].map((value) => value instanceof CompressedTexture)).toEqual([true, true]);
    const after = await render(scene, camera);
    let squared = 0;
    for (let i = 0; i < after.length; i++) squared += ((after[i] ?? 0) - (before[i] ?? 0)) ** 2;
    expect(10 * Math.log10((255 ** 2 * after.length) / squared)).toBeGreaterThan(30);
    // The blocks dropped their bytes once uploaded: another renderer cannot draw them.
    await expect(encodeMaps(mesh, bakeRenderer)).rejects.toThrow(/each renderer needs levels of its own/);
    disposeRecursive(mesh);
  },
  GPU_TIMEOUT,
);

it("leaves a map whose sides are not whole blocks as it is", async () => {
  const { mesh, material } = await decoded(new Texture(await createImageBitmap(new ImageData(6, 6))));
  await encodeMaps(mesh, renderer);
  expect(material.map).not.toBeInstanceOf(CompressedTexture);
  disposeRecursive(mesh);
});

/** A plane drawing `map` with an unlit material, and the camera that frames it at `size` pixels. */
function plane(map: Texture): { mesh: Mesh; material: MeshBasicNodeMaterial; scene: Scene; camera: PerspectiveCamera } {
  const material = new MeshBasicNodeMaterial({ map });
  const mesh = new Mesh(new PlaneGeometry(2, 2), material);
  const camera = new PerspectiveCamera(40, 1, 0.1, 10);
  camera.position.z = 3;
  return { mesh, material, scene: new Scene().add(mesh), camera };
}

/** Peak signal-to-noise ratio of `after` against `before`, in dB. */
function psnr(before: Uint8Array, after: Uint8Array): number {
  let squared = 0;
  for (let i = 0; i < after.length; i++) squared += ((after[i] ?? 0) - (before[i] ?? 0)) ** 2;
  return 10 * Math.log10((255 ** 2 * after.length) / squared);
}

/** A 32 px gradient as an image bitmap. */
const gradient = () =>
  createImageBitmap(
    new ImageData(
      Uint8ClampedArray.from({ length: 32 * 32 * 4 }, (_, i) => [((i >> 2) % 32) * 8, (i >> 7) * 8, 128, 255][i % 4] ?? 0),
      32,
      32,
    ),
  );

it.each([false, true])(
  "replaces a source's image maps with blocks of the mips the GPU makes, flipped as the map is (flipY %s)",
  async (flipY) => {
    const map = new Texture(await gradient());
    map.flipY = flipY;
    map.needsUpdate = true;
    const { mesh, material, scene, camera } = plane(map);
    const before = await render(scene, camera);
    encodeSourceLater(mesh);
    await encodeMaps(mesh, renderer);
    expect(material.map).toBeInstanceOf(CompressedTexture);
    expect(material.map?.mipmaps).toHaveLength(6);
    expect(psnr(before, await render(scene, camera))).toBeGreaterThan(30);
    // The blocks dropped their bytes once uploaded: another renderer cannot draw them.
    await expect(encodeMaps(mesh, bakeRenderer)).rejects.toThrow(/each renderer needs levels of its own/);
    disposeRecursive(mesh);
  },
  GPU_TIMEOUT,
);

it.each([false, true])(
  "closes a source's images once encoded, unless three's Cache is enabled (%s)",
  async (cached) => {
    const image = await gradient();
    const { mesh } = plane(new Texture(image));
    encodeSourceLater(mesh);
    Cache.enabled = cached;
    try {
      await encodeMaps(mesh, renderer);
    } finally {
      Cache.enabled = false;
    }
    // A closed image has no size.
    expect(image.width).toBe(cached ? 32 : 0);
    disposeRecursive(mesh);
  },
  GPU_TIMEOUT,
);

it(
  "refuses a source's map, material or image given again",
  async () => {
    const image = await gradient();
    const map = new Texture(image);
    const { mesh, material } = plane(map);
    encodeSourceLater(mesh);
    expect(() => encodeSourceLater(new Mesh(new PlaneGeometry(), new MeshBasicNodeMaterial({ map })))).toThrow(/anew at each load/);
    await encodeMaps(mesh, renderer);
    // the same material, now holding blocks, and the closed image
    expect(() => encodeSourceLater(new Mesh(new PlaneGeometry(), material))).toThrow(/anew at each load/);
    expect(() => encodeSourceLater(plane(new Texture(image)).mesh)).toThrow(/anew at each load/);
    disposeRecursive(mesh);
  },
  GPU_TIMEOUT,
);

it(
  "encodes a source's maps once the bakes drawing them let go",
  async () => {
    const { mesh, material } = plane(new Texture(await gradient()));
    encodeSourceLater(mesh);
    const release = drawForBake(mesh, "plane");
    let encoded = false;
    const encoding = encodeMaps(mesh, renderer).then(() => (encoded = true));
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(encoded).toBe(false);
    release();
    await encoding;
    expect(material.map).toBeInstanceOf(CompressedTexture);
    expect(() => drawForBake(mesh, "plane")).toThrow(/GPU blocks of its own/);
    disposeRecursive(mesh);
  },
  GPU_TIMEOUT,
);

it(
  "closes an image two of a source's maps share once both are encoded",
  async () => {
    const image = await gradient();
    const map = new Texture(image);
    const { mesh, material } = plane(map);
    // as GLTFLoader clones a map for another sampler
    material.alphaMap = map.clone();
    encodeSourceLater(mesh);
    await encodeMaps(mesh, renderer);
    expect([material.map, material.alphaMap].map((each) => each instanceof CompressedTexture)).toEqual([true, true]);
    expect(image.width).toBe(0);
    disposeRecursive(mesh);
  },
  GPU_TIMEOUT,
);

it(
  "leaves a source's map whose sides are not whole blocks as it is, its image open",
  async () => {
    const image = await createImageBitmap(new ImageData(6, 6));
    const { mesh, material } = plane(new Texture(image));
    encodeSourceLater(mesh);
    await encodeMaps(mesh, renderer);
    expect(material.map).not.toBeInstanceOf(CompressedTexture);
    expect(image.width).toBe(6);
    // any renderer draws it, and a bake may
    expect(() => drawForBake(mesh, "plane")()).not.toThrow();
    disposeRecursive(mesh);
  },
  GPU_TIMEOUT,
);

it(
  "averages an sRGB map's mips in linear values, as three's do",
  async () => {
    // one-texel black and white stripes, drawn at an eighth of their size: three's mips show their linear mean
    const pixels = Uint8ClampedArray.from({ length: 64 * 64 * 4 }, (_, i) => (i % 4 === 3 ? 255 : ((i >> 2) % 2) * 255));
    const map = new Texture(await createImageBitmap(new ImageData(pixels, 64, 64)));
    map.colorSpace = SRGBColorSpace;
    map.flipY = false;
    map.needsUpdate = true;
    const { mesh, scene, camera } = plane(map);
    const before = await render(scene, camera, 8);
    encodeSourceLater(mesh);
    await encodeMaps(mesh, renderer);
    expect(psnr(before, await render(scene, camera, 8))).toBeGreaterThan(30);
    disposeRecursive(mesh);
  },
  GPU_TIMEOUT,
);

it(
  "keeps a source's image open while a map the level still draws shares it",
  async () => {
    const image = await createImageBitmap(new ImageData(8, 8));
    const map = new Texture(image);
    const { mesh, material } = plane(map);
    encodeSourceLater(mesh);
    // as onLevel may add a clone of a source's map
    material.alphaMap = map.clone();
    await encodeMaps(mesh, renderer);
    expect(material.map).toBeInstanceOf(CompressedTexture);
    expect(image.width).toBe(8);
    disposeRecursive(mesh);
  },
  GPU_TIMEOUT,
);
