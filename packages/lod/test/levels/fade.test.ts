import {
  AmbientLight,
  Color,
  DirectionalLight,
  Matrix4,
  Mesh,
  MeshStandardMaterial,
  OrthographicCamera,
  PerspectiveCamera,
  PlaneGeometry,
  Scene,
  type Object3D,
} from "three/webgpu";
import { describe, expect, it } from "vitest";
import { bakeImpostor } from "../../src/impostor/bake/index.js";
import { ImpostorMesh } from "../../src/impostor/mesh/index.js";
import { isMesh } from "../../src/three.js";
import { Wind } from "../../src/wind/index.js";
import { GPU_TIMEOUT, bakeRenderer, render, renderer } from "../renderer.js";
import { lodOf } from "../instances.js";
import { box } from "../box.js";

// Casters narrower than a texel of a directional light's shadow map draw nothing into
// it. Here the light shines straight down onto a ground the camera sees from above, and
// the casters' meshes are on a layer only the light sees (the LOD itself stays on the
// camera's, which updates it): the ground under a caster is dark where its shadow falls,
// lit where it does not.

/** Light layers only: the camera sees the ground. */
const CASTERS = 1;

/**
 * Centres of shadow texels: the map is 64 texels across 256 units, texels 4 units wide,
 * from -128. A caster there covers a texel centre whatever its size, so only the rule
 * leaves a small one out of the map.
 */
const SMALL = { x: -6, z: 2 };
const LARGE = { x: 6, z: 2 };

/**
 * How dark the ground is (0..1 of fully lit) under `object` at each of `points`, seen
 * from above in a 16-unit square around the origin.
 */
async function shadowAt(object: Object3D, ...points: Array<{ x: number; z: number }>): Promise<number[]> {
  renderer.shadowMap.enabled = true;
  const scene = new Scene();
  const ground = new Mesh(new PlaneGeometry(32, 32).rotateX(-Math.PI / 2), new MeshStandardMaterial({ color: 0xffffff, roughness: 1 }));
  ground.position.y = -4;
  ground.receiveShadow = true;
  const sun = new DirectionalLight(0xffffff, 3);
  sun.position.set(0, 20, 0);
  sun.castShadow = true;
  sun.shadow.mapSize.set(64, 64);
  Object.assign(sun.shadow.camera, { left: -128, right: 128, top: 128, bottom: -128, near: 0, far: 40 });
  sun.shadow.camera.updateProjectionMatrix();
  sun.shadow.camera.layers.enable(CASTERS);
  object.traverse((node) => {
    if (!isMesh(node)) return;
    node.layers.set(CASTERS);
    node.castShadow = true;
  });
  scene.add(ground, sun, sun.target, new AmbientLight(0xffffff, 0.2), object);
  // A camera of its own every time: three renders a shadow map once a frame per camera.
  // Screen up is -z, so x runs left to right and z top to bottom.
  const camera = new OrthographicCamera(-8, 8, 8, -8, 0.1, 100);
  camera.position.set(0, 20, 0);
  camera.up.set(0, 0, -1);
  camera.lookAt(0, 0, 0);
  camera.updateMatrixWorld();
  scene.updateMatrixWorld();
  // A Lod's first render learns its renderer and draws nothing of it; the map redraws in the next frame.
  await render(scene, camera, 64);
  await new Promise(requestAnimationFrame);
  const pixels = await render(scene, camera, 64);
  // Rows run bottom-up: the bottom row is z = 8.
  const red = (x: number, z: number) => pixels[(Math.round(((8 - z) / 16) * 63) * 64 + Math.round(((x + 8) / 16) * 63)) * 4] ?? 0;
  const lit = red(0, -7);
  return points.map(({ x, z }) => 1 - red(x, z) / lit);
}

const at = (point: { x: number; z: number }, scale = 1) => new Matrix4().makeScale(scale, scale, scale).setPosition(point.x, 0, point.z);

describe("casters smaller than a shadow texel", { timeout: GPU_TIMEOUT }, () => {
  it("cast nothing: a Lod's instances, each by its own size", async () => {
    const lod = lodOf([{ object: box() }], [at(SMALL), at(LARGE, 3)]);
    const [small, large] = await shadowAt(lod, SMALL, LARGE);
    expect(small).toBeLessThan(0.1);
    expect(large).toBeGreaterThan(0.15);
  });

  it("cast nothing: a Lod's impostors, each by its own size, the wind's sway included", async () => {
    const impostor = await bakeImpostor(box(), bakeRenderer, { frames: 4, resolution: 16 });
    // The larger one is many texels wide: an impostor minified to about a texel dithers its coverage.
    const cards = lodOf([{ object: new ImpostorMesh(impostor) }], [at(SMALL), at(LARGE, 8)]);
    const [small, large] = await shadowAt(cards, SMALL, LARGE);
    expect(small).toBeLessThan(0.1);
    expect(large).toBeGreaterThan(0.15);
    cards.dispose();
    // The sway envelope widens the smaller one past a texel.
    const lod = lodOf([{ object: new ImpostorMesh(impostor) }], [at(SMALL)]);
    new Wind().apply(lod, { amplitude: 1 });
    expect((await shadowAt(lod, SMALL))[0]).toBeGreaterThan(0.15);
    lod.dispose();
  });
});

describe("instance fades", { timeout: GPU_TIMEOUT }, () => {
  it("carries the transition pattern with an instance during a camera pan", async () => {
    const camera = new PerspectiveCamera(60, 1, 0.1, 100);
    const fine = box();
    fine.material.color.set("red");
    const coarse = box();
    coarse.material.color.set("green");
    // A 38-pixel bounding sphere lies halfway through the 40-pixel transition.
    const distance = (Math.sqrt(3) * 64) / (Math.tan(Math.PI / 6) * 38);
    const lod = lodOf([{ object: fine }, { object: coarse, maxPixels: 40 }], [new Matrix4().makeTranslation(0, 0, -distance)]);
    const scene = new Scene().add(lod);
    try {
      await render(scene, camera);
      const before = await render(scene, camera);
      camera.setViewOffset(64, 64, 3, 0, 64, 64);
      const after = await render(scene, camera);
      const colors = new Set<number>();
      for (let y = 27; y < 37; y++) {
        const start = (y * 64 + 27) * 4;
        const row = before.subarray(start, start + 10 * 4);
        const shifted = start - 3 * 4;
        expect(after.subarray(shifted, shifted + row.length)).toEqual(row);
        for (let i = 0; i < row.length; i += 4) colors.add(row[i] ?? 0);
      }
      expect(colors.size).toBe(2);
    } finally {
      lod.dispose();
      fine.geometry.dispose();
      fine.material.dispose();
      coarse.geometry.dispose();
      coarse.material.dispose();
    }
  });

  it("preserves coverage and instance colors when neighbouring levels split the pixels", async () => {
    const camera = new PerspectiveCamera(60, 1, 0.1, 100);
    const distance = (2 * Math.sqrt(3) * 64) / (2 * Math.tan(Math.PI / 6) * 38);
    const lod = lodOf(
      [{ object: box() }, { object: box() }],
      [new Matrix4().makeTranslation(-1.2, 0, -distance), new Matrix4().makeTranslation(1.2, 0, -distance)],
      { colors: [new Color(1, 0, 0), new Color(0, 1, 0)] },
    );
    const coarse = lod.levels[1];
    if (!coarse) throw new Error("Missing coarse level");
    coarse.maxPixels = 40;
    const scene = new Scene().add(lod);
    try {
      // The first render establishes the viewport; both instances then lie in the fade.
      await render(scene, camera);
      const faded = await render(scene, camera);
      lod.forceLevel = 0;
      expect(await render(scene, camera)).toEqual(faded);
      expect(faded.some((value, i) => i % 4 === 0 && value > 0)).toBe(true);
      expect(faded.some((value, i) => i % 4 === 1 && value > 0)).toBe(true);

      // The coarser level starts at a nonzero slot; changed colors follow the slots.
      lod.setColorAt(0, new Color(0, 0, 1));
      lod.setColorAt(1, new Color(1, 0, 0));
      if (lod.instanceColor) lod.instanceColor.needsUpdate = true;
      const changed = await render(scene, camera);
      lod.forceLevel = 1;
      expect(await render(scene, camera)).toEqual(changed);
      lod.forceLevel = null;
      expect(await render(scene, camera)).toEqual(changed);
    } finally {
      lod.dispose();
    }
  });
});
