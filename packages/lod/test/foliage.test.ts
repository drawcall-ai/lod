import {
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
import { Foliage, foliageLevels, foliageModel } from "../src/foliage.js";
import { adapterFormat } from "../src/blocks/index.js";
import { bakeImpostor } from "../src/impostor/bake/index.js";
import { decodeImpostorAsync, encodeImpostorAsync } from "../src/impostor/codec.js";
import { ImpostorMesh } from "../src/impostor/mesh/index.js";
import { GPU_TIMEOUT, bakeRenderer, render } from "./renderer.js";

it("keeps cut-out foliage's alpha threshold and coverage through conversion and cloning", () => {
  const map = new DataTexture(new Uint8Array([90, 120, 40, 255]), 1, 1);
  const source = new MeshStandardMaterial({ map, alphaTest: 0.5 });
  const plant = new Mesh(new PlaneGeometry(), source);
  foliageModel(plant, { translucency: 0.6 });
  expect(plant.material).toBeInstanceOf(Foliage);
  if (!(plant.material instanceof Foliage)) return;
  for (const material of [plant.material, plant.material.clone()]) {
    expect(material.alphaTest).toBe(0.5);
    expect(material.alphaToCoverage).toBe(true);
    expect(material.opacityNode).toBeTruthy();
    expect(material.colorNode).toBeTruthy();
    expect(material.translucency).toBe(0.6);
    material.dispose();
  }
  source.dispose();
  plant.geometry.dispose();
  map.dispose();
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
  const options = { translucency: 0.6 };
  foliageModel(leaf, options);
  const resolution = 32;
  const atlas = await bakeImpostor(leaf, bakeRenderer, { layout: "hemi", frames: 2, resolution, supersample: 1 });
  const card = new ImpostorMesh(atlas);
  foliageLevels(card, options);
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

it("recognizes solid blades made by a GLTS script with another copy of the package", { timeout: GPU_TIMEOUT }, async () => {
  const blade = new Mesh(new PlaneGeometry(), new ScriptFoliage());
  try {
    expect(blade.material).not.toBeInstanceOf(Foliage);
    const atlas = await bakeImpostor(blade, bakeRenderer, { layout: "hemi", frames: 4, resolution: 16 });
    expect(atlas.foliage).toBe("orm");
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
  const bytes = await encodeImpostorAsync(atlas, bakeRenderer, await adapterFormat());
  const tree = new ImpostorMesh(await decodeImpostorAsync(bytes));
  foliageLevels(tree, { translucency: 0.6 });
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
