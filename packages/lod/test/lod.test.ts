import {
  AmbientLight,
  Box3,
  BoxGeometry,
  DirectionalLight,
  Color,
  Group,
  InstancedBufferAttribute,
  Matrix4,
  Mesh,
  MeshBasicMaterial,
  MeshBasicNodeMaterial,
  MeshStandardMaterial,
  NodeMaterial,
  OrthographicCamera,
  PlaneGeometry,
  PerspectiveCamera,
  Raycaster,
  Scene,
  StorageBufferAttribute,
  StorageInstancedBufferAttribute,
  Vector3,
  RGBAFormat,
  WebGPURenderer,
  type BufferAttribute,
  type Camera,
  type Object3D,
} from "three/webgpu";
import { Fn, float, instanceIndex, mat4, normalWorld, positionGeometry, select, storage, tangentWorld, uniform, vec3 } from "three/tsl";
import { afterEach, describe, expect, it, vi } from "vitest";
import { fadeSourceOf } from "../src/levels/fade.js";
import { ARRIVAL_MS } from "../src/levels/manager.js";
import { checkRenderer } from "../src/levels/renderer.js";
import { Lod } from "../src/lod.js";
import { Wind } from "../src/wind/index.js";
import { opaqueSort } from "../src/index.js";
import { ImpostorMesh } from "../src/impostor/mesh/index.js";
import type { Impostor } from "../src/impostor/impostor.js";
import { GPU_TIMEOUT, drawOutput, eventually, render, renderer, nextLevel, renderLod } from "./renderer.js";
import { drawnSlots, lodOf } from "./instances.js";
import { must } from "./must.js";
import { box } from "./box.js";
import { SIZE, distanceAt, distances, sortedLists, drawnMeshes, instancesOf, onAxis, boxesAtHeights, renderSorted } from "./instanced/fixture.js";

/** A made-up impostor, which the CPU can place without its textures. */
const impostor = (): Impostor => ({
  version: 4,
  layout: "full",
  frames: 4,
  size: 16,
  box: [-1, 0, -1, 1, 2, 1],
  halfSize: 1.5,
  maps: ["base", "normalDepth", "orm"],
  layers: [0, 1, 2].map(() => ({ format: RGBAFormat, mipmaps: [16, 8, 4].map((size) => new Uint8Array(size * size * 4)) })),
});

afterEach(() => {
  Lod.quality = 1;
  vi.restoreAllMocks();
});

/**
 * A scene of `objects` under a sun `height` above (0, 0, `z`), its shadow map `texels` square over `2 * extent` units,
 * over lit ground: a shadow map is drawn only for what receives it. Shadow maps are on until `dispose`.
 */
function sunlit(objects: Object3D[], { z = 0, height, texels, extent }: { z?: number; height: number; texels: number; extent: number }) {
  const sun = new DirectionalLight(0xffffff, 3);
  sun.position.set(0, height, z);
  sun.target.position.set(0, 0, z);
  sun.castShadow = true;
  sun.shadow.mapSize.set(texels, texels);
  Object.assign(sun.shadow.camera, { left: -extent, right: extent, top: extent, bottom: -extent, near: 0.1, far: 2 * height });
  sun.shadow.camera.updateProjectionMatrix();
  const ground = new Mesh(new PlaneGeometry(2 * extent, 2 * extent).rotateX(-Math.PI / 2), new MeshStandardMaterial());
  ground.position.set(0, -2, z);
  ground.receiveShadow = true;
  renderer.shadowMap.enabled = true;
  const dispose = () => {
    renderer.shadowMap.enabled = false;
    sun.dispose();
    ground.geometry.dispose();
    ground.material.dispose();
  };
  return { scene: new Scene().add(...objects, ground, sun, sun.target), sun, dispose };
}

/** The RGBA bytes of the pixel at column `x` of the middle row of a 64 px square render. */
const middlePixel = (pixels: Uint8Array, x: number) => Array.from(pixels.subarray((32 * 64 + x) * 4, (32 * 64 + x + 1) * 4));

describe("Lod", { timeout: GPU_TIMEOUT }, () => {
  it.each([
    { into: "a render target", draw: (scene: Scene, camera: Camera) => render(scene, camera, SIZE * 4) },
    // as a headset's layer is: three draws into the output target with no render target set, and with a linear output
    // through no output pass, whose target would stand in for it
    { into: "the output target", draw: (scene: Scene, camera: Camera) => drawOutput(scene, camera, SIZE * 4) },
  ])("chooses its levels at the height of $into it draws into, in the render that draws it", async ({ draw }) => {
    const lod = lodOf([{ object: box("source") }, { object: new Group() }], onAxis([distanceAt(5)]));
    must(lod.levels[1]).maxPixels = 10;
    const camera = new PerspectiveCamera(60, 1, 0.1, 1e5);
    try {
      // 5 px tall: the empty level, which draws nothing; 20 px on a target four times as tall: the source.
      await renderSorted(lod, camera);
      expect(await distances(lod, camera)).toEqual([[]]);
      await draw(new Scene().add(lod), camera);
      expect(await distances(lod, camera)).toEqual([[Math.round(distanceAt(5))]]);
    } finally {
      lod.dispose();
    }
  });

  it("puts every instance into its level, and into both neighbours inside a fade, splitting its pixels", async () => {
    const heights = [100, 40 * (1 - Lod.fade / 2), 25, 10 * (1 - Lod.fade / 2), 5];
    const { lod, camera } = boxesAtHeights(heights);
    await renderSorted(lod, camera);
    const d = heights.map((h) => Math.round(distanceAt(h)));
    expect(await distances(lod, camera)).toEqual([
      [d[0], d[1]],
      [d[1], d[2], d[3]],
      [d[3], d[4]],
    ]);
    // Half way through the fade: the finer side draws the dither below 0.5, the coarser the rest.
    const [source, simplified] = await sortedLists(lod, camera);
    expect(source?.find((slot) => slot.distance === d[1])?.fade).toBeCloseTo(-0.5, 2);
    expect(simplified?.find((slot) => slot.distance === d[1])?.fade).toBeCloseTo(0.5, 2);
    expect(simplified?.find((slot) => slot.distance === d[2])?.fade).toBe(0);
    lod.dispose();
  });

  it("reports the level drawing most of each instance's pixels, and carries colours with the instances", async () => {
    const heights = [100, 40 * (1 - Lod.fade / 2), 5];
    const lod = lodOf(
      [{ object: box("source") }, { object: box("simplified") }, { object: box("impostor") }],
      onAxis(heights.map((pixels) => distanceAt(pixels))),
      {
        colors: [new Color(1, 1, 1), new Color(1, 1, 1), new Color(1, 0, 0)],
      },
    );
    lod.levels.forEach((level, i) => (level.maxPixels = [Infinity, 40, 10][i] ?? level.maxPixels));
    const camera = new PerspectiveCamera(60, 1, 0.1, 1e5);
    await renderSorted(lod, camera);
    expect([0, 1, 2].map((i) => lod.getLevelAt(i, camera))).toEqual([0, 1, 2]);
    const byValue = (a: number | null, b: number | null) => (a ?? 0) - (b ?? 0);
    const colours = (await sortedLists(lod, camera)).map((level) => level.map((slot) => slot.color).sort(byValue));
    expect(colours).toEqual([[0xffffff, 0xffffff], [0xffffff], [0xff0000]]);
    // A colour set later follows its instance into the level it moves to.
    lod.setColorAt(1, new Color(0, 0, 1));
    must(lod.instanceColor).needsUpdate = true;
    lod.forceLevel = 2;
    await renderSorted(lod, camera);
    expect((await sortedLists(lod, camera))[2]?.map((slot) => slot.color).sort(byValue)).toEqual([0x0000ff, 0xff0000, 0xffffff]);
    lod.dispose();
  });

  it("measures an empty level 0 by the first level that draws, and draws nothing of it", async () => {
    const lod = lodOf([{ object: new Group() }, { object: box("baked") }], onAxis([distanceAt(100), distanceAt(20)]));
    lod.levels.forEach((level, i) => (level.maxPixels = [Infinity, 40][i] ?? level.maxPixels));
    const camera = new PerspectiveCamera(60, 1, 0.1, 1e5);
    await renderSorted(lod, camera);
    expect([0, 1].map((i) => lod.getLevelAt(i, camera))).toEqual([0, 1]);
    expect(await distances(lod, camera)).toEqual([[Math.round(distanceAt(20))]]);
    expect(() => new Lod([{ object: new Group() }])).toThrow(/no level has visible geometry/);
    lod.dispose();
  });

  it("scales heights by Lod.quality, draws only forceLevel, and nothing of an instance at scale 0", async () => {
    const { lod, camera } = boxesAtHeights([14, 100]);
    Lod.quality = 0.5;
    await renderSorted(lod, camera);
    expect((await distances(lod, camera)).map((list) => list.length)).toEqual([1, 0, 1]);
    lod.forceLevel = 1;
    lod.setMatrixAt(1, new Matrix4().makeScale(0, 0, 0));
    lod.instanceMatrix.needsUpdate = true;
    await renderSorted(lod, camera);
    expect((await distances(lod, camera)).map((list) => list.length)).toEqual([0, 1, 0]);
    expect(lod.getLevelAt(1, camera)).toBe(null);
    lod.dispose();
  });

  it("draws a level's geometry as it is, for a material reading its positions, keeping its render order", async () => {
    // Left half black, right half white, by the geometry's own x, placed 2 to the right of the instance.
    const material = new MeshBasicNodeMaterial();
    material.colorNode = select(positionGeometry.x.greaterThan(0), vec3(1), vec3(0));
    const mesh = new Mesh(new PlaneGeometry(4, 4), material);
    mesh.position.x = 2;
    mesh.renderOrder = -1;
    const lod = lodOf([{ object: new Group().add(mesh) }], 1);
    const drawn = must(drawnMeshes(lod)[0]);
    expect(drawn.geometry.getAttribute("position")).toBe(mesh.geometry.getAttribute("position"));
    expect(drawn.renderOrder).toBe(-1);
    const camera = new OrthographicCamera(-4, 4, 4, -4, 0.1, 20);
    camera.position.z = 10;
    const scene = new Scene().add(lod);
    // The first render binds the Lod to the renderer and draws nothing of it.
    await render(scene, camera);
    const pixels = await render(scene, camera);
    // World x 1 and 3, inside the plane's halves.
    expect([middlePixel(pixels, 40), middlePixel(pixels, 56)]).toEqual([
      [0, 0, 0, 255],
      [255, 255, 255, 255],
    ]);
    lod.dispose();
    mesh.geometry.dispose();
    material.dispose();
  });

  it("turns a level's normals and tangents by its placement and its instance", async () => {
    // Normals tilted toward +x and tangents along +x, each turned a quarter about z by both, end up toward -x: red for
    // the normal, green for the tangent; a quarter turn alone leaves either at x 0, black.
    const geometry = new PlaneGeometry(4, 4);
    geometry.computeTangents();
    const normals = geometry.getAttribute("normal");
    for (let i = 0; i < normals.count; i++) normals.setXYZ(i, Math.SQRT1_2, 0, Math.SQRT1_2);
    const material = new MeshBasicNodeMaterial();
    const toward = (direction: typeof normalWorld) => select(direction.x.lessThan(-0.5), float(1), float(0));
    material.colorNode = vec3(toward(normalWorld), toward(tangentWorld), 0);
    const mesh = new Mesh(geometry, material);
    mesh.rotation.z = Math.PI / 2;
    const lod = lodOf([{ object: new Group().add(mesh) }], [new Matrix4().makeRotationZ(Math.PI / 2)]);
    const camera = new OrthographicCamera(-4, 4, 4, -4, 0.1, 20);
    camera.position.z = 10;
    const scene = new Scene().add(lod);
    await render(scene, camera);
    const pixels = await render(scene, camera);
    expect(middlePixel(pixels, 32)).toEqual([255, 255, 0, 255]);
    lod.dispose();
    geometry.dispose();
    material.dispose();
  });

  it("takes in instances placed before its first render without needsUpdate, as an InstancedMesh does", async () => {
    // Placed aside, where the instance's bounds, measured with the identity the Lod starts with, would cull it.
    const lod = new Lod([{ object: box("source") }]);
    lod.setMatrixAt(0, new Matrix4().makeTranslation(100, 0, -distanceAt(100)));
    const camera = new PerspectiveCamera(60, 1, 0.1, 1e5);
    camera.position.x = 100;
    await renderSorted(lod, camera);
    expect(await distances(lod, camera)).toEqual([[Math.round(distanceAt(100))]]);
    lod.dispose();
  });

  it("takes in the instances an app moved in its CPU instanceMatrix once marked, getLevelAt read in between", async () => {
    const { lod, camera } = boxesAtHeights([100, 100]);
    await renderSorted(lod, camera);
    lod.setMatrixAt(0, new Matrix4().makeTranslation(0, 0, -distanceAt(5)));
    // Read from the attribute as it is, the edit not yet drawn.
    expect(lod.getLevelAt(0, camera)).toBe(2);
    await renderSorted(lod, camera);
    expect(await distances(lod, camera)).toEqual([[Math.round(distanceAt(100)), Math.round(distanceAt(100))], [], []]);
    lod.setMatrixAt(1, new Matrix4().makeTranslation(0, 0, -distanceAt(25)));
    lod.instanceMatrix.addUpdateRange(16, 16);
    lod.instanceMatrix.needsUpdate = true;
    await renderSorted(lod, camera);
    // Only the range marked uploaded: the first edit waits for its own.
    expect(await distances(lod, camera)).toEqual([[Math.round(distanceAt(100))], [Math.round(distanceAt(25))], []]);
    expect(lod.instanceMatrix.updateRanges).toEqual([]);
    lod.instanceMatrix.needsUpdate = true;
    await renderSorted(lod, camera);
    expect(await distances(lod, camera)).toEqual([[], [Math.round(distanceAt(25))], [Math.round(distanceAt(5))]]);
    lod.dispose();
  });
});

describe("a Lod in shadow maps", { timeout: GPU_TIMEOUT }, () => {
  it("draws only the instances in each camera, and into a shadow map each at the level its texels resolve", async () => {
    // 50 px tall in camera: the source. Behind the camera, it is in the shadow map only; far aside, in neither.
    const lod = lodOf(
      [{ object: box("source") }, { object: box("simplified") }, { object: box("impostor") }],
      [
        new Matrix4().makeTranslation(0, 0, -distanceAt(50)),
        new Matrix4().makeTranslation(0, 0, distanceAt(50)),
        new Matrix4().makeTranslation(200, 0, -distanceAt(50)),
      ],
    );
    lod.levels.forEach((level, i) => (level.maxPixels = [Infinity, 40, 10][i] ?? level.maxPixels));
    const camera = new PerspectiveCamera(60, 1, 0.1, 1e5);
    lod.traverse((node) => (node.castShadow = true));
    // 64 texels over 32 units: the box, about 3.5 units across, is 7 texels: the coarsest level.
    const peer = lodOf([{ object: box() }], onAxis([6]));
    peer.traverse((node) => (node.castShadow = true));
    peer.cullDistance = { camera, near: 10, far: 20, scaleSurvivors: true };
    const { scene, sun, dispose } = sunlit([lod, peer], { z: -distanceAt(50), height: 50, texels: 64, extent: 16 });
    try {
      await render(scene, camera, SIZE);
      peer.instanceMatrix.needsUpdate = true;
      lod.instanceMatrix.needsUpdate = true;
      const compute = vi.spyOn(renderer, "compute");
      await render(scene, camera, SIZE);
      // One submit per camera, each with both Lods' update and indirect dispatches.
      expect(compute.mock.calls.map(([nodes]) => (Array.isArray(nodes) ? nodes.length : 1))).toEqual([4, 4]);
      expect(await distances(lod, camera)).toEqual([[Math.round(distanceAt(50))], [], []]);
      expect((await distances(lod, sun.shadow.camera)).map((list) => list.length)).toEqual([0, 0, 2]);
      expect(await distances(peer, camera)).toEqual([[6]]);
      expect(await distances(peer, sun.shadow.camera)).toEqual([[6]]);
    } finally {
      dispose();
      lod.dispose();
      peer.dispose();
    }
  });

  it("keeps both visible instances on screen when the first receiver draws a shadow map containing only one", async () => {
    const source = new Mesh(new BoxGeometry(), new MeshStandardMaterial({ emissive: 0xffffff }));
    source.castShadow = source.receiveShadow = true;
    // The receiver starts its camera draw, then renders itself into the map before that draw reaches the GPU.
    source.renderOrder = -1;
    const lod = lodOf(
      [{ object: source }],
      [-3, 3].map((x) => new Matrix4().makeTranslation(x, 0, 0)),
    );
    const camera = new OrthographicCamera(-4, 4, 4, -4, 0.1, 20);
    camera.position.z = 10;
    const { scene, sun, dispose } = sunlit([lod], { height: 10, texels: 64, extent: 2 });
    sun.position.x = sun.target.position.x = -3;
    sun.shadow.autoUpdate = false;
    try {
      sun.shadow.needsUpdate = true;
      await render(scene, camera);
      await render(scene, camera);
      for (const refresh of [false, true, false]) {
        sun.shadow.needsUpdate = refresh;
        const pixels = await render(scene, camera);
        for (const x of [8, 56]) expect(middlePixel(pixels, x)[0], `x=${x}, refresh=${refresh}`).toBeGreaterThan(200);
      }
    } finally {
      dispose();
      lod.dispose();
      source.geometry.dispose();
      source.material.dispose();
    }
  });

  it("holds a shadow map's lists however seldom the map is redrawn, until its target is disposed", async () => {
    const lod = lodOf([{ object: box("source") }], onAxis([distanceAt(50)]));
    const camera = new PerspectiveCamera(60, 1, 0.1, 1e5);
    lod.traverse((node) => (node.castShadow = true));
    const { scene, sun, dispose } = sunlit([lod], { z: -distanceAt(50), height: 50, texels: 64, extent: 16 });
    sun.shadow.autoUpdate = false;
    const mesh = must(drawnMeshes(lod)[0]);
    const listsOf = () => drawnSlots(mesh, sun.shadow.camera).indices;
    try {
      let first: BufferAttribute | null = null;
      for (let frame = 0; frame < 18; frame++) {
        sun.shadow.needsUpdate = frame % 8 === 0;
        await render(scene, camera, SIZE);
        await new Promise(requestAnimationFrame);
        if (frame === 1) first = listsOf();
      }
      expect(first).not.toBeNull();
      expect(listsOf()).toBe(first);
      expect(await distances(lod, sun.shadow.camera)).toEqual([[Math.round(distanceAt(50))]]);
      // Its target disposed, the map draws nothing: the next render gives its lists back. That render leaves out the
      // ground, whose material would sample the destroyed map.
      sun.shadow.dispose();
      await render(new Scene().add(lod), camera, SIZE);
      expect(listsOf).toThrow(/not sorted yet/);
    } finally {
      dispose();
      lod.dispose();
    }
  });

  it("sorts for a shadow map a Lod outside its camera whose shadow falls on the ground in sight", async () => {
    const source = box();
    source.castShadow = true;
    const lod = lodOf([{ object: source }], 1);
    lod.position.set(4, 4, 0);
    // Lit ground under a sun, a world of its own for each render: one shadow map never stands in for another's.
    const made: { dispose(): void }[] = [];
    const world = () => {
      const ground = new Mesh(new PlaneGeometry(24, 24).rotateX(-Math.PI / 2), new MeshStandardMaterial());
      ground.receiveShadow = true;
      const sun = new DirectionalLight(0xffffff, 3);
      sun.position.set(12, 12, 0);
      sun.castShadow = true;
      sun.shadow.mapSize.set(256, 256);
      Object.assign(sun.shadow.camera, { left: -12, right: 12, top: 12, bottom: -12, near: 0.1, far: 50 });
      sun.shadow.camera.updateProjectionMatrix();
      made.push(ground.geometry, ground.material, sun);
      return new Scene().add(ground, sun, sun.target, new AmbientLight(0xffffff, 0.2));
    };
    const camera = new OrthographicCamera(-2, 2, 2, -2, 0.1, 100);
    camera.position.set(0, 20, 0);
    camera.up.set(0, 0, -1);
    camera.lookAt(0, 0, 0);
    renderer.shadowMap.enabled = true;
    try {
      const shadow = await render(world().add(lod), camera);
      const lit = await render(world(), camera.clone());
      expect(middlePixel(shadow, 32)[0]).toBeLessThan((middlePixel(lit, 32)[0] ?? 0) * 0.8);
    } finally {
      renderer.shadowMap.enabled = false;
      lod.dispose();
      for (const each of made) each.dispose();
    }
  });
});

/** Instances `matrices` as a CPU attribute, as an app would make and assign one. */
const matricesOf = (matrices: readonly Matrix4[]) => new InstancedBufferAttribute(new Float32Array(matrices.flatMap((matrix) => matrix.elements)), 16);

describe("a Lod's instances", { timeout: GPU_TIMEOUT }, () => {
  it("starts with an InstancedMesh's fields: identities, no colours, no box, no clusters", () => {
    const lod = new Lod([{ object: box() }], 3);
    try {
      expect(lod.count).toBe(3);
      expect(lod.instanceMatrix.count).toBe(3);
      expect(lod.getMatrixAt(2, new Matrix4()).equals(new Matrix4())).toBe(true);
      expect(lod.instanceColor).toBe(null);
      expect(lod.getColorAt(0, new Color()).getHex()).toBe(0xffffff);
      expect(lod.boundingBox).toBe(null);
      expect(lod.clusters).toBe(undefined);
      lod.setColorAt(1, new Color(1, 0, 0));
      expect(must(lod.instanceColor).itemSize).toBe(3);
      expect(lod.getColorAt(0, new Color()).getHex()).toBe(0xffffff);
      lod.setMatrixAt(2, new Matrix4().makeTranslation(10, 0, 0));
      lod.computeBoundingBox();
      expect(must(lod.boundingBox).containsBox(new Box3(new Vector3(-1, -1, -1), new Vector3(11, 1, 1)))).toBe(true);
    } finally {
      lod.dispose();
    }
  });

  it("draws attributes assigned to it and the first count instances, coloured or white", async () => {
    const lod = new Lod([{ object: box("source") }], 0);
    const camera = new PerspectiveCamera(60, 1, 0.1, 1e5);
    try {
      lod.instanceMatrix = matricesOf(onAxis([10, 20, 30]));
      lod.count = 3;
      await renderSorted(lod, camera);
      expect(await distances(lod, camera)).toEqual([[10, 20, 30]]);
      lod.count = 2;
      lod.instanceColor = new InstancedBufferAttribute(new Float32Array([1, 0, 0, 0, 0, 1, 1, 1, 1]), 3);
      await renderSorted(lod, camera);
      const colours = must((await sortedLists(lod, camera))[0]).map(({ distance, color }): [number, number] => [distance, color]);
      expect(new Map(colours)).toEqual(
        new Map([
          [10, 0xff0000],
          [20, 0x0000ff],
        ]),
      );
      lod.instanceColor = null;
      await renderSorted(lod, camera);
      expect(must((await sortedLists(lod, camera))[0]).map(({ color }) => color)).toEqual([0xffffff, 0xffffff]);
    } finally {
      lod.dispose();
    }
  });

  it("reads a storage instanceMatrix in place, every frame, inside its boundingBox", async () => {
    const matrices = new StorageInstancedBufferAttribute(new Float32Array(3 * 16), 16);
    const offset = uniform(0);
    const written = storage(matrices, "mat4", 3);
    const place = Fn(() => {
      const z = float(instanceIndex.add(1)).mul(10).add(offset).negate();
      written.element(instanceIndex).assign(mat4(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, z, 1));
    })().compute(3);
    const lod = new Lod([{ object: box("source") }], 3);
    lod.instanceMatrix = matrices;
    lod.boundingBox = new Box3(new Vector3(-1, -1, -50), new Vector3(1, 1, 0));
    const camera = new PerspectiveCamera(60, 1, 0.1, 1e5);
    const warned = vi.spyOn(console, "warn");
    try {
      await renderer.computeAsync(place);
      await renderSorted(lod, camera);
      expect(await distances(lod, camera)).toEqual([[10, 20, 30]]);
      expect(instancesOf(must(drawnMeshes(lod)[0])).matrices).toBe(matrices);
      // The GPU moved them; nothing told the Lod.
      offset.value = 5;
      await renderer.computeAsync(place);
      await renderSorted(lod, camera);
      expect(await distances(lod, camera)).toEqual([[15, 25, 35]]);
      expect(warned).not.toHaveBeenCalled();
      expect(() => lod.computeBoundingBox()).toThrow(/cannot read a storage instanceMatrix/);
      expect(() => lod.getLevelAt(0, camera)).toThrow(/cannot read a storage instanceMatrix/);
    } finally {
      lod.dispose();
    }
  });

  it("sorts only the instances of a cluster's live count, which a compute pass writes, at every update", async () => {
    const liveCounts = new StorageBufferAttribute(new Uint32Array(2), 1);
    const live = uniform(2, "uint");
    const write = Fn(() => void storage(liveCounts, "uint", 2).element(1).assign(live))().compute(1);
    const lod = lodOf([{ object: box("source") }], onAxis([10, 20, 30, 40]));
    const boundingBox = new Box3(new Vector3(-1, -1, -41), new Vector3(1, 1, -9));
    lod.clusters = [{ start: 0, count: 4, boundingBox, liveCount: { attribute: liveCounts, index: 1 } }];
    const camera = new PerspectiveCamera(60, 1, 0.1, 1e5);
    try {
      await renderer.computeAsync(write);
      await renderSorted(lod, camera);
      expect(await distances(lod, camera)).toEqual([[10, 20]]);
      live.value = 3;
      await renderer.computeAsync(write);
      await renderSorted(lod, camera);
      expect(await distances(lod, camera)).toEqual([[10, 20, 30]]);
      lod.clusters = [{ start: 0, count: 4, boundingBox, liveCount: { attribute: new StorageBufferAttribute(new Float32Array(1), 1), index: 0 } }];
      const logged = vi.spyOn(console, "error").mockImplementation(() => {});
      await renderSorted(lod, camera);
      expect(lod.error?.message).toMatch(/liveCount.attribute must be a storage attribute of one u32 per item/);
      logged.mockRestore();
    } finally {
      lod.dispose();
    }
  });

  it("waits for a manually updated Lod's draw to read its live count across scenes", async () => {
    const lod = lodOf([{ object: box() }], onAxis([10, 20]));
    const other = lodOf([{ object: box() }], onAxis([5]));
    const count = new StorageBufferAttribute(new Uint32Array([1]), 1);
    const write = Fn(() => void storage(count, "uint", 1).element(0).assign(2))().compute(1);
    const camera = new PerspectiveCamera(60, 1, 0.1, 100);
    const scene = new Scene().add(lod);
    const second = new Scene().add(other);
    lod.clusters = [{ start: 0, count: 2, boundingBox: new Box3(new Vector3(-1, -1, -21), new Vector3(1, 1, -9)), liveCount: { attribute: count, index: 0 } }];
    try {
      await render(scene, camera);
      await render(second, camera);
      lod.autoUpdate = false;
      lod.update(camera);
      await render(second, camera);
      await renderer.computeAsync(write);
      await render(scene, camera);
      expect(await distances(lod, camera)).toEqual([[10, 20]]);
    } finally {
      lod.dispose();
      other.dispose();
      write.dispose();
      count.dispose();
    }
  });

  it("draws an unbounded storage instanceMatrix wherever it is, warning once", async () => {
    const lod = new Lod([{ object: box("source") }], 2);
    lod.instanceMatrix = new StorageInstancedBufferAttribute(new Float32Array(onAxis([10, 20]).flatMap((matrix) => matrix.elements)), 16);
    const camera = new PerspectiveCamera(60, 1, 0.1, 1e5);
    const warned = vi.spyOn(console, "warn").mockImplementation(() => {});
    try {
      await renderSorted(lod, camera);
      await renderSorted(lod, camera);
      expect(await distances(lod, camera)).toEqual([[10, 20]]);
      expect(warned).toHaveBeenCalledOnce();
      expect(warned.mock.calls[0]?.[0]).toMatch(/set boundingBox or clusters/);
    } finally {
      lod.dispose();
    }
  });

  it("culls and shows levels by cluster, drawing only the instances in a cluster", async () => {
    const { lod, camera } = boxesAtHeights([100, 100, 14, 14]);
    const near = distanceAt(100);
    const far = distanceAt(14);
    const around = (distance: number) => new Box3(new Vector3(-1, -1, -distance - 1), new Vector3(1, 1, -distance + 1));
    const nearby = { start: 0, count: 2, boundingBox: around(near) };
    lod.clusters = [{ start: 2, count: 1, boundingBox: around(far) }, nearby];
    try {
      await renderSorted(lod, camera);
      expect(await distances(lod, camera)).toEqual([[Math.round(near), Math.round(near)], [Math.round(far)], []]);
      expect(drawnMeshes(lod).map((mesh) => mesh.visible)).toEqual([true, true, false]);
      // Its box, not its instances, says where a cluster is: one behind the camera draws nothing.
      nearby.boundingBox = around(-near);
      lod.clustersNeedUpdate = true;
      await renderSorted(lod, camera);
      expect(await distances(lod, camera)).toEqual([[], [Math.round(far)], []]);
      expect(drawnMeshes(lod).map((mesh) => mesh.visible)).toEqual([false, true, false]);
      lod.clusters = [nearby, { start: 1, count: 2, boundingBox: around(far) }];
      const logged = vi.spyOn(console, "error").mockImplementation(() => {});
      await renderSorted(lod, camera);
      expect(lod.error?.message).toMatch(/clusters 0 and 1 overlap/);
      logged.mockRestore();
    } finally {
      lod.dispose();
    }
  });

  it("takes clusters in once for all its cameras, and again only once clustersNeedUpdate is set", async () => {
    const { lod, camera } = boxesAtHeights([100, 100]);
    const other = camera.clone();
    let reads = 0;
    let boundingBox = new Box3(new Vector3(-1, -1, -distanceAt(100) - 1), new Vector3(1, 1, -distanceAt(100) + 1));
    const cluster = {
      start: 0,
      count: 2,
      get boundingBox() {
        reads++;
        return boundingBox;
      },
    };
    lod.clusters = [cluster];
    const scene = new Scene().add(lod);
    const frame = async (...cameras: PerspectiveCamera[]) => {
      reads = 0;
      for (const each of cameras) await render(scene, each, SIZE);
      return reads;
    };
    try {
      await renderSorted(lod, camera);
      expect(await frame(camera, other)).toBe(0);
      lod.clustersNeedUpdate = true;
      const once = await frame(camera);
      expect(once).toBeGreaterThan(0);
      lod.clustersNeedUpdate = true;
      expect(await frame(camera, other)).toBe(once);
      // Behind the camera: drawn where it was until the flag is set.
      boundingBox = boundingBox.clone().translate(new Vector3(0, 0, 2 * distanceAt(100)));
      await frame(camera);
      expect(drawnMeshes(lod).map((mesh) => mesh.visible)).toEqual([true, false, false]);
      lod.clustersNeedUpdate = true;
      await frame(camera);
      expect(drawnMeshes(lod).map((mesh) => mesh.visible)).toEqual([false, false, false]);
    } finally {
      lod.dispose();
    }
  });

  it("reports an instanceMatrix larger than the device binds as its error, saying what to change", async () => {
    const lod = lodOf([{ object: box() }], 20);
    const camera = new PerspectiveCamera(60, 1, 0.1, 100);
    const device: unknown = Reflect.get(renderer.backend, "device");
    const limits: unknown = typeof device === "object" && device !== null ? Reflect.get(device, "limits") : null;
    if (typeof limits !== "object" || limits === null) throw new Error("no WebGPU device");
    const logged = vi.spyOn(console, "error").mockImplementation(() => {});
    Object.defineProperty(limits, "maxStorageBufferBindingSize", { value: 1000, configurable: true });
    try {
      await renderSorted(lod, camera);
      expect(lod.error).toBeInstanceOf(RangeError);
      expect(lod.error?.message).toMatch(/1280 bytes.*1000 bytes: split the instances across Lods, or raise maxStorageBufferBindingSize/);
    } finally {
      Reflect.deleteProperty(limits, "maxStorageBufferBindingSize");
      logged.mockRestore();
      lod.dispose();
    }
  });

  it("copies its CPU instances into a clone of their own", () => {
    const lod = lodOf([{ object: box() }], onAxis([5, 6]));
    lod.cullDistance = { camera: camera(), near: 10, far: 20 };
    const clone = lod.clone();
    expect(clone.instanceMatrix).not.toBe(lod.instanceMatrix);
    expect(clone.getMatrixAt(1, new Matrix4()).elements[14]).toBe(-6);
    expect(clone.count).toBe(2);
    expect(clone.cullDistance).toEqual(lod.cullDistance);
    clone.dispose();
    lod.dispose();
  });
});

describe("a Lod's level loads", { timeout: GPU_TIMEOUT }, () => {
  it("sorts a later-arriving fine level before its coarse impostor at equal depth", async () => {
    const coarse = new ImpostorMesh(impostor());
    coarse.name = "coarse";
    const lod = lodOf(
      [
        { load: async () => box("fine"), box: new Box3(new Vector3(-1, -1, -1), new Vector3(1, 1, 1)) },
        { object: coarse, maxPixels: 12 },
      ],
      onAxis([4, 80]),
    );
    const scene = new Scene().add(lod);
    const camera = new PerspectiveCamera(60, 1, 0.1, 200);
    renderer.setOpaqueSort(opaqueSort);
    try {
      await nextLevel(lod, camera);
      const [first, later] = drawnMeshes(lod);
      const far = must(first);
      const fine = must(later);
      expect([far.name, fine.name]).toEqual(["coarse", "fine"]);
      expect(far.geometry.boundingSphere).toBe(fine.geometry.boundingSphere);
      const draws: string[] = [];
      for (const mesh of [far, fine]) {
        const after = mesh.onAfterRender;
        mesh.onAfterRender = (...args) => {
          after.call(mesh, ...args);
          draws.push(mesh.name);
        };
      }
      await render(scene, camera);
      expect(draws).toEqual(["fine", "coarse"]);
      draws.length = 0;
      far.renderOrder = -1;
      await render(scene, camera);
      expect(draws).toEqual(["coarse", "fine"]);
    } finally {
      renderer.setOpaqueSort(null);
      lod.dispose();
      coarse.dispose();
    }
  });

  it("loads shared decoded detail only in Lods near enough to draw it", async () => {
    // Memoized, as a load shared across Lods is to share one object.
    const make = vi.fn(async () => box());
    let made: Promise<Mesh> | undefined;
    const deferred = { load: () => (made ??= make()), maxPixels: Infinity, box: new Box3(new Vector3(-1, -1, -1), new Vector3(1, 1, 1)) };
    const levels = [deferred, { object: box(), maxPixels: 5 }];
    const near = lodOf(levels, onAxis([5]));
    const away = lodOf(levels, onAxis([1000]));
    const camera = new PerspectiveCamera(60, 1, 0.1, 2000);
    const scene = new Scene().add(near, away);
    try {
      const nearLoaded = nextLevel(near, camera);
      await render(scene, camera);
      await nearLoaded;
      expect(drawnMeshes(near)).toHaveLength(2);
      expect(drawnMeshes(away)).toHaveLength(1);
      expect(away.pending).toBe(false);

      camera.position.z = -995;
      camera.updateMatrixWorld();
      const awayLoaded = nextLevel(away, camera);
      await render(scene, camera);
      await awayLoaded;
      expect(drawnMeshes(away)).toHaveLength(2);
      expect(make).toHaveBeenCalledOnce();
    } finally {
      near.dispose();
      away.dispose();
    }
  });

  it("loads the levels its shadow map draws, for casters in camera and behind it", async () => {
    const bounds = new Box3(new Vector3(-1, -1, -1), new Vector3(1, 1, 1));
    const source = box();
    source.castShadow = true;
    const coarse = { load: async () => Object.assign(box(), { castShadow: true }), maxPixels: 20, box: bounds };
    // One in camera, near enough for its source; one behind the camera, casting into its picture.
    const lod = lodOf([{ object: source }, coarse], onAxis([5, -5]));
    lod.traverse((node) => (node.castShadow = true));
    // Too coarse to need the source: about 5 texels a metre.
    const { scene, sun, dispose } = sunlit([lod], { height: 20, texels: 128, extent: 12 });
    const camera = new PerspectiveCamera(60, 1, 0.1, 100);
    try {
      await render(scene, camera);
      await nextLevel(lod, camera);
      // Three draws a shadow map once a frame: renders of the frame the level joined in show the map drawn before it.
      for (let i = 0; i < 3; i++) {
        await new Promise((resolve) => requestAnimationFrame(resolve));
        await render(scene, camera);
      }
      expect(lod.pending).toBe(false);
      expect(await distances(lod, camera)).toEqual([[5], []]);
      expect(await distances(lod, sun.shadow.camera)).toEqual([[], [-5, 5]]);
    } finally {
      dispose();
      lod.dispose();
    }
  });

  it("joins no level in a shadow map rendered after its camera in a frame, so the camera's draws stay", async () => {
    const bounds = new Box3(new Vector3(-1, -1, -1), new Vector3(1, 1, 1));
    const casting = (name: string) => Object.assign(box(), { castShadow: true, name });
    let release = () => {};
    const fine = new Promise<Mesh>((resolve) => (release = () => resolve(casting("fine"))));
    // The coarse level loads first and arrives; the fine one waits for that arrival to fade in, on a clock held still.
    const lod = lodOf(
      [
        { load: () => fine, maxPixels: Infinity, box: bounds },
        { load: async () => casting("coarse"), maxPixels: 5, box: bounds },
      ],
      onAxis([5, 1000]),
    );
    const { scene, sun, dispose } = sunlit([lod], { height: 20, texels: 64, extent: 12 });
    const camera = new PerspectiveCamera(60, 1, 0.1, 2000);
    let now = performance.now();
    vi.spyOn(performance, "now").mockImplementation(() => now);
    // Armed, the shadow map's update finds the fade over: the fine level would join there, after the camera sorted.
    let armed = false;
    const update = lod.update.bind(lod);
    vi.spyOn(lod, "update").mockImplementation((updated) => {
      if (armed && updated === sun.shadow.camera) now += ARRIVAL_MS;
      update(updated);
    });
    const compile = renderer.compileAsync.bind(renderer);
    let fineCompiled = false;
    vi.spyOn(renderer, "compileAsync").mockImplementation(async (object, ...rest) => {
      await compile(object, ...rest);
      if (object.name === "fine") fineCompiled = true;
    });
    try {
      // On the canvas throughout: a target of its own for each render would compile the levels for it again.
      await eventually(() => {
        renderer.render(scene, camera);
        expect(lod.levels[1]?.object).toBeDefined();
      });
      release();
      await eventually(() => {
        renderer.render(scene, camera);
        expect(fineCompiled).toBe(true);
      });
      // The fine level is ready, waiting for the fade.
      expect(lod.levels[0]?.object).toBeUndefined();
      // A frame of its own: shadow maps render once per animation frame.
      await new Promise(requestAnimationFrame);
      armed = true;
      renderer.render(scene, camera);
      armed = false;
      expect(lod.levels[0]?.object).toBeUndefined();
      // The coarse level draws both while the fine one waits.
      expect(await distances(lod, camera)).toEqual([[5, 1000]]);
      // The camera's next update joins it.
      renderer.render(scene, camera);
      expect(lod.levels[0]?.object).toBeDefined();
    } finally {
      dispose();
      lod.dispose();
    }
  });
});

const shear = new Matrix4().set(1, 0.9, 0.9, 0, 0.9, 1, 0.9, 0, 0.9, 0.9, 1, 0, 0, 0, 0, 1);

function camera(): PerspectiveCamera {
  const camera = new PerspectiveCamera(60, 1, 0.1, 1000);
  camera.position.z = 100;
  camera.updateMatrixWorld();
  return camera;
}

/** Whether every level mesh's bounds hold every vertex it draws for an instance at `matrix`, swayed by `sway`. */
function contains(lod: Lod, matrix: Matrix4, sway = 0): void {
  const point = new Vector3();
  for (const mesh of drawnMeshes(lod)) {
    const sphere = must(mesh.geometry.boundingSphere);
    const bounds = sphere.clone().applyMatrix4(lod.matrixWorld);
    const vertices = mesh.geometry.getAttribute("position");
    // A plain level mesh draws its template's vertices as they are, placed in the shader; an impostor's cards place themselves.
    const placement = fadeSourceOf(mesh)?.level?.placement ?? new Matrix4();
    for (let i = 0; i < vertices.count; i++) {
      for (const direction of [-1, 1]) {
        point.fromBufferAttribute(vertices, i).applyMatrix4(placement);
        point.x += direction * point.y * sway;
        point.applyMatrix4(matrix).applyMatrix4(lod.matrixWorld);
        expect(bounds.containsPoint(point)).toBe(true);
      }
    }
  }
}

describe("a Lod's bounds", { timeout: GPU_TIMEOUT }, () => {
  it("is bounded, for three's Box3.setFromObject, around every instance at every level, an impostor card's level too", () => {
    const tall = Object.assign(new Mesh(new BoxGeometry(2, 10, 2), new MeshBasicMaterial()), { name: "tall" });
    tall.position.y = 5;
    const spots = [new Matrix4().makeTranslation(-30, 0, 0), new Matrix4().makeScale(2, 2, 2).setPosition(30, 0, 5)];
    const lod = lodOf([{ object: box("source") }, { object: tall }, { object: new ImpostorMesh(impostor()) }], spots);
    lod.position.set(0, 100, 0);
    lod.updateMatrixWorld(true);
    const bounds = new Box3().setFromObject(lod);
    expect([...bounds.min.toArray(), ...bounds.max.toArray()].every(Number.isFinite)).toBe(true);
    // Each instance's every level, where the Lod stands.
    for (const spot of spots) {
      const placed = spot.clone().premultiply(lod.matrixWorld);
      expect(bounds.containsBox(new Box3().setFromObject(tall).applyMatrix4(placed))).toBe(true);
      expect(bounds.containsBox(new Box3(new Vector3(-1, -1, -1), new Vector3(1, 1, 1)).applyMatrix4(placed))).toBe(true);
    }
    lod.dispose();
  });

  it("is bounded around every instance before any level loads, for Box3.setFromObject's precise mode too", () => {
    const box = new Box3(new Vector3(-1, 0, -1), new Vector3(1, 10, 1));
    const spots = [new Matrix4().makeTranslation(-30, 0, 0), new Matrix4().makeTranslation(30, 0, 5)];
    const lod = lodOf([{ load: () => new Promise<Object3D>(() => {}), box }], spots);
    lod.updateMatrixWorld(true);
    const bounds = new Box3().setFromObject(lod, true);
    for (const spot of spots) expect(bounds.containsBox(box.clone().applyMatrix4(spot))).toBe(true);
    lod.dispose();
  });

  it("bounds every placed level and a sheared template, still choosing levels by the source's sphere", () => {
    const material = new MeshBasicMaterial();
    const source = new Mesh(new BoxGeometry(2, 2, 2), material);
    source.matrixAutoUpdate = false;
    source.matrix.copy(shear);
    source.updateMatrixWorld(true);
    const coarse = new Mesh(new BoxGeometry(20, 10, 2), material);
    coarse.position.set(30, 10, 0);
    const lod = lodOf([{ object: source }, { object: coarse }], 1);
    must(lod.levels[1]).maxPixels = 70;
    renderLod(lod, camera());
    // The source's max-axis sphere gives ~52px. Using the full geometry envelope would choose level zero here.
    expect(lod.getLevelAt(0, camera())).toBe(1);
    contains(lod, new Matrix4());
    lod.dispose();

    const sheared = lodOf([{ object: source }, { object: coarse }], [shear]);
    sheared.matrixAutoUpdate = false;
    sheared.matrix.copy(shear);
    sheared.updateMatrixWorld(true);
    contains(sheared, shear);
    sheared.dispose();
  });

  it("bounds the sway of a taller coarse level, in a clone too", () => {
    const material = new MeshBasicMaterial();
    const source = new Mesh(new BoxGeometry(2, 0, 2), material);
    const coarse = new Mesh(new BoxGeometry(2, 100, 2), material);
    coarse.position.y = 50;
    const lod = lodOf([{ object: source }, { object: coarse }], [shear]);
    const wind = new Wind();
    wind.apply(lod, { amplitude: 1, baseY: 0, height: 1 });
    lod.matrixAutoUpdate = false;
    lod.matrix.copy(shear);
    lod.updateMatrixWorld(true);
    // Source is flat at the wind base, but the coarse top can move 100 units.
    contains(lod, shear, 1);
    const clone = lod.clone();
    clone.updateMatrixWorld(true);
    contains(clone, shear, 1);
    clone.dispose();
    lod.dispose();
  });
});

describe("a Lod's shaders", { timeout: GPU_TIMEOUT }, () => {
  it("builds the same shaders for Lods made apart from alike materials, so that they share programs", async () => {
    const first = lodOf([{ object: box() }], 1, { colors: [new Color("red")] });
    const scene = new Scene().add(first);
    const camera = new PerspectiveCamera(60, 1, 0.1, 100);
    camera.position.z = 5;
    await render(scene, camera);
    const draw = must(drawnMeshes(first)[0]);
    const before = await renderer.debug.getShaderAsync(scene, camera, draw);
    // Unrelated asynchronous asset arrivals allocate nodes between equivalent Lods.
    for (let i = 0; i < 23; i++) uniform(i);
    const second = lodOf([{ object: box() }], 17);
    scene.add(second);
    try {
      await render(scene, camera);
      const after = await renderer.debug.getShaderAsync(scene, camera, must(drawnMeshes(second)[0]));
      expect(before.vertexShader).toContain("lodInstanceMatrices");
      expect(after.vertexShader).toBe(before.vertexShader);
      expect(after.fragmentShader).toBe(before.fragmentShader);
    } finally {
      first.dispose();
      second.dispose();
    }
  });

  it("draws colours set after its first draws without building its shaders again", async () => {
    const lod = lodOf([{ object: box() }], 1, { colors: [new Color(1, 1, 1)] });
    const scene = new Scene().add(lod);
    const camera = new PerspectiveCamera(60, 1, 0.1, 100);
    camera.position.z = 5;
    try {
      await render(scene, camera);
      await render(scene, camera);
      lod.setColorAt(0, new Color(1, 0, 0));
      must(lod.instanceColor).needsUpdate = true;
      const builds = vi.spyOn(NodeMaterial.prototype, "setup");
      const pixels = await render(scene, camera);
      expect(builds).not.toHaveBeenCalled();
      expect(middlePixel(pixels, 32)).toEqual([255, 0, 0, 255]);
    } finally {
      lod.dispose();
    }
  });
});

describe("a Lod's layers", { timeout: GPU_TIMEOUT }, () => {
  it("draws for cameras on its layers, and only raycasters on them hit it, as itself", async () => {
    const lod = lodOf([{ object: box() }], 1);
    lod.layers.set(1);
    const scene = new Scene().add(lod);
    const camera = new PerspectiveCamera(60, 1, 0.1, 100);
    camera.position.z = 5;
    camera.layers.set(1);
    try {
      await eventually(async () => expect((await render(scene, camera)).some((value) => value > 0)).toBe(true));
      const ray = new Raycaster(new Vector3(0, 0, 5), new Vector3(0, 0, -1));
      expect(ray.intersectObject(scene)).toEqual([]);
      ray.layers.set(1);
      const hits = ray.intersectObject(scene);
      expect(hits.length).toBeGreaterThan(0);
      expect(hits.every(({ object }) => object === lod)).toBe(true);
    } finally {
      lod.dispose();
    }
  });
});

describe("renderers", { timeout: GPU_TIMEOUT }, () => {
  const lit = (pixels: Uint8Array) => pixels.some((value) => value > 0);

  it("learns its renderer in the first frame, drawing nothing, then draws", async () => {
    const lod = lodOf([{ object: box() }], 1);
    const scene = new Scene().add(lod);
    const camera = new PerspectiveCamera(60, 1, 0.1, 100);
    camera.position.z = 5;
    try {
      expect(() => lod.getLevelAt(0, camera)).toThrow(/render the Lod first/);
      expect(lit(await render(scene, camera))).toBe(false);
      await eventually(async () => expect(lit(await render(scene, camera))).toBe(true));
      expect(lod.getLevelAt(0, camera)).toBe(0);
      expect(lod.error).toBeUndefined();
    } finally {
      lod.dispose();
    }
  });

  it("reports another renderer than the first that drew it as its error, and goes on drawing with the first", async () => {
    const other = new WebGPURenderer({ antialias: false });
    await other.init();
    const lod = lodOf([{ object: box() }], 1);
    const scene = new Scene().add(lod);
    const camera = new PerspectiveCamera(60, 1, 0.1, 100);
    camera.position.z = 5;
    const failed = vi.fn();
    lod.addEventListener("levelserror", ({ error }) => failed(error));
    const logged = vi.spyOn(console, "error").mockImplementation(() => {});
    try {
      for (let i = 0; i < 2; i++) await render(scene, camera);
      expect(lod.error).toBeUndefined();
      other.render(scene, camera);
      expect(lod.error?.message).toMatch(/another renderer than the first that drew it drew it/);
      expect(failed).toHaveBeenCalledWith(lod.error);
      expect(lit(await render(scene, camera))).toBe(true);
    } finally {
      logged.mockRestore();
      lod.dispose();
      other.dispose();
    }
  });

  it("refuses a renderer on the WebGL backend", () => {
    // Forced to WebGL, a renderer has its backend before init(), so no WebGL context is needed.
    const webgl = new WebGPURenderer({ antialias: false, forceWebGL: true });
    expect(() => checkRenderer(webgl, "Lod")).toThrow(/draws with WebGPU only/);
  });
});
