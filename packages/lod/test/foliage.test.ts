import {
  AmbientLight,
  DataTexture,
  DirectionalLight,
  Group,
  LinearMipmapLinearFilter,
  Mesh,
  MeshStandardMaterial,
  OrthographicCamera,
  PlaneGeometry,
  Scene,
} from "three/webgpu";
import { expect, it } from "vitest";
import { Foliage as ScriptFoliage } from "../dist/index.js";
import { Foliage, foliageModel } from "../src/foliage.js";
import { adapterFormat } from "../src/blocks/index.js";
import { bakeImpostor } from "../src/impostor/bake/index.js";
import { impostorFile, readImpostorFile } from "../src/impostor/codec.js";
import { ImpostorMesh } from "../src/impostor/mesh/index.js";
import { GPU_TIMEOUT, bakeRenderer, render } from "./renderer.js";

it("keeps cut-out foliage's alpha threshold and coverage through conversion and cloning", () => {
  const map = new DataTexture(new Uint8Array([90, 120, 40, 255]), 1, 1);
  const source = new MeshStandardMaterial({ map, alphaTest: 0.5 });
  const plant = new Mesh(new PlaneGeometry(), source);
  foliageModel(plant, { translucency: 0.3 });
  expect(plant.material).toBeInstanceOf(Foliage);
  if (!(plant.material instanceof Foliage)) return;
  for (const material of [plant.material, plant.material.clone()]) {
    expect(material.alphaTest).toBe(0.5);
    expect(material.alphaToCoverage).toBe(true);
    expect(material.colorNode).toBeTruthy();
    expect(material.translucency).toBe(0.3);
    material.dispose();
  }
  source.dispose();
  plant.geometry.dispose();
  map.dispose();
});

it("keeps a clone's coverage by the clone's own map", { timeout: GPU_TIMEOUT }, async () => {
  // A quarter of the texels are opaque: minified, only the boost of its own map's mip can pass the threshold.
  const cutOut = (size: number) => {
    const data = new Uint8Array(size * size * 4);
    for (let i = 0; i < size * size; i++) data.set([255, 255, 255, i % 2 && Math.floor(i / size) % 2 ? 255 : 0], i * 4);
    const map = new DataTexture(data, size, size);
    map.minFilter = LinearMipmapLinearFilter;
    map.generateMipmaps = map.needsUpdate = true;
    return map;
  };
  const [small, large] = [cutOut(64), cutOut(1024)];
  const camera = new OrthographicCamera(-1, 1, 1, -1, 0.1, 10);
  camera.position.z = 4;
  const drawn = async (material: Foliage) => {
    const leaf = new Mesh(new PlaneGeometry(2, 2), material);
    const pixels = await render(new Scene().add(leaf, new AmbientLight(0xffffff, 3)), camera, 32);
    leaf.geometry.dispose();
    material.dispose();
    return pixels[(16 * 32 + 16) * 4] ?? 0;
  };
  const source = new Foliage({ map: small, alphaTest: 0.35 });
  const clone = source.clone();
  clone.map = large;
  expect(await drawn(source)).toBe(0);
  expect(await drawn(clone)).toBeGreaterThan(100);
  small.dispose();
  large.dispose();
});

it("matches a cut-out leaf at one pixel per baked texel without MSAA or shadows", { timeout: GPU_TIMEOUT }, async () => {
  // The left half averages just below the alpha threshold. Only the source's mip boost keeps it.
  const data = new Uint8Array(128 * 128 * 4);
  for (let i = 0; i < 128 * 128; i++) {
    const x = i % 128;
    const sample = (x % 4) + 4 * (Math.floor(i / 128) % 4);
    data.set([40, 120, 25, sample < (x < 64 ? 7 : 3) ? 255 : 0], i * 4);
  }
  const map = new DataTexture(data, 128, 128);
  map.minFilter = LinearMipmapLinearFilter;
  map.generateMipmaps = map.needsUpdate = true;
  const leaf = new Mesh(new PlaneGeometry(2, 2), new MeshStandardMaterial({ map, alphaTest: 0.5 }));
  foliageModel(leaf);
  const resolution = 32;
  const atlas = await bakeImpostor(leaf, bakeRenderer, { layout: "hemi", frames: 2, resolution, supersample: 1 });
  const card = new ImpostorMesh(atlas);
  const h = atlas.halfSize;
  const camera = new OrthographicCamera(-h, h, h, -h, 0.1, 10);
  camera.position.z = 4;
  const sun = new DirectionalLight(0xffffff, 2);
  sun.position.set(1, 1, 2);
  const scene = new Scene().add(sun, sun.target, leaf);
  try {
    const source = await render(scene, camera, resolution);
    const pixels = await render(scene.remove(leaf).add(card), camera, resolution);
    expect(source[(16 * resolution + 8) * 4 + 1]).toBeGreaterThan(40);
    expect(source[(16 * resolution + 24) * 4 + 1]).toBe(0);
    // Compare resolved RGB. The source's alpha still carries its coverage for multisampled draws.
    const errors = source.map((value, i) => (i % 4 === 3 ? 0 : Math.abs(value - (pixels[i] ?? 0))));
    expect(Math.max(...errors)).toBeLessThanOrEqual(3);
  } finally {
    card.dispose();
    leaf.geometry.dispose();
    leaf.material.dispose();
    map.dispose();
  }
});

it("bakes the light its leaves pass on, each by its area", { timeout: GPU_TIMEOUT }, async () => {
  const large = new Mesh(new PlaneGeometry(3, 1), new Foliage({ translucency: 1, tint: 0xffffff }));
  const small = new Mesh(new PlaneGeometry(1, 1), new Foliage({ translucency: 0 }));
  small.position.x = 3;
  try {
    const { foliage } = await bakeImpostor(new Group().add(large, small), bakeRenderer, { layout: "hemi", frames: 4, resolution: 16 });
    for (const channel of foliage?.light ?? [0]) expect(channel).toBeCloseTo(0.75);
  } finally {
    for (const mesh of [large, small]) {
      mesh.geometry.dispose();
      mesh.material.dispose();
    }
  }
});

it("recognizes solid blades made by a GLTS script with another copy of the package", { timeout: GPU_TIMEOUT }, async () => {
  const blade = new Mesh(new PlaneGeometry(), new ScriptFoliage());
  try {
    expect(blade.material).not.toBeInstanceOf(Foliage);
    const atlas = await bakeImpostor(blade, bakeRenderer, { layout: "hemi", frames: 4, resolution: 16 });
    expect(atlas.foliage?.layer).toBe("orm");
  } finally {
    blade.geometry.dispose();
    blade.material.dispose();
  }
});

it.each([0, 1])("transmits backlight through leaves alone after compression with metalness %i", { timeout: GPU_TIMEOUT }, async (metalness) => {
  const panel = new PlaneGeometry(1.6, 1.6);
  const surface = new Mesh(panel, new MeshStandardMaterial({ metalness }));
  const fence = new Mesh(panel, new MeshStandardMaterial({ alphaTest: 0.5 }));
  const cutout = new Mesh(panel, new MeshStandardMaterial({ alphaTest: 0.5 }));
  const blade = new Mesh(panel, new Foliage());
  surface.position.x = -3;
  fence.position.x = -1;
  cutout.position.x = 1;
  blade.position.x = 3;
  foliageModel(cutout, { translucency: 0.6 });
  const source = new Group().add(surface, fence, cutout, blade);
  const atlas = await bakeImpostor(source, bakeRenderer, { layout: "hemi", frames: 4, resolution: 64 });
  expect(atlas.maps).toHaveLength(metalness ? 4 : 3);
  const tree = new ImpostorMesh(readImpostorFile(await impostorFile(atlas, bakeRenderer, await adapterFormat())));
  const sun = new DirectionalLight(0xffffff, 1);
  sun.position.set(0, 0.2, -1);
  const camera = new OrthographicCamera(-4, 4, 4, -4, 0.1, 20);
  camera.position.z = 8;
  try {
    const pixels = await render(new Scene().add(tree, sun, sun.target), camera, 96);
    const green = (x: number) => pixels[(48 * 96 + x) * 4 + 1];
    for (const x of [12, 36]) {
      expect(pixels[(48 * 96 + x) * 4 + 3]).toBe(255);
      expect(green(x)).toBeLessThan(5);
    }
    expect(green(60)).toBeGreaterThan(100);
    expect(green(84)).toBeGreaterThan(100);
  } finally {
    tree.dispose();
    panel.dispose();
    for (const mesh of [surface, fence, cutout, blade]) mesh.material.dispose();
  }
});
