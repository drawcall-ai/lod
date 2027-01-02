/// <reference types="@webgpu/types" />
import {
  Box3,
  Color,
  DirectionalLight,
  Group,
  InstancedBufferAttribute,
  Mesh,
  MeshStandardMaterial,
  PerspectiveCamera,
  PlaneGeometry,
  RenderTarget,
  Scene,
  type Object3D,
} from "three/webgpu";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Lod } from "../../src/lod.js";
import { GPU_TIMEOUT, eventually, render, renderer } from "../renderer.js";
import { freshBox, holdPipelines } from "./fixture.js";

const nextFrame = () => new Promise((resolve) => requestAnimationFrame(resolve));

/** A Lod 5 units ahead of a default camera, whose deferred `fine` level the camera wants and whose given one draws meanwhile. */
function arriving(fine: Object3D = freshBox("fine")): Lod {
  const coarse = freshBox("coarse");
  coarse.castShadow = fine.castShadow;
  const lod = new Lod([
    { load: async () => fine, maxPixels: Infinity, box: new Box3().setFromArray([-1, -1, -1, 1, 1, 1]) },
    { object: coarse, maxPixels: 4 },
  ]);
  lod.position.z = -5;
  return lod;
}
const viewer = () => new PerspectiveCamera(60, 1, 0.1, 100);
const warming = (lod: Lod) => lod.children.some(({ name }) => name === "fine");

describe("a level being warmed", { timeout: GPU_TIMEOUT }, () => {
  afterEach(() => {
    vi.restoreAllMocks();
    renderer.setRenderTarget(null);
    renderer.shadowMap.enabled = false;
  });

  it("joins once the pipelines of every camera and shadow map are ready, none of them made as it joins", async () => {
    const { made, release } = holdPipelines();
    renderer.shadowMap.enabled = true;
    const fine = freshBox("fine");
    fine.castShadow = fine.receiveShadow = true;
    const lod = arriving(fine);
    const sun = new DirectionalLight();
    sun.position.set(0, 9, 0);
    sun.castShadow = true;
    const ground = new Mesh(new PlaneGeometry(9, 9).rotateX(-Math.PI / 2), new MeshStandardMaterial());
    ground.receiveShadow = true;
    ground.position.set(0, -2, -5);
    const scene = new Scene().add(lod, sun, ground);
    const [main, second] = [viewer(), viewer()];
    const target = new RenderTarget(32, 32, { samples: 4 });
    const draw = () => {
      renderer.render(scene, main);
      renderer.setRenderTarget(target);
      renderer.render(scene, second);
      renderer.setRenderTarget(null);
    };
    try {
      // Settled and fading instances on the canvas and on the multisampled target.
      await eventually(async () => {
        draw();
        await nextFrame();
        expect(made.mock.calls.length).toBeGreaterThanOrEqual(4);
      });
      for (let frame = 0; frame < 5; frame++) {
        draw();
        await nextFrame();
      }
      expect(lod.levels[0]?.object).toBeUndefined();
      expect(lod.pending).toBe(true);
      const synchronous = vi.spyOn(GPUDevice.prototype, "createRenderPipeline");
      release();
      await eventually(() => {
        draw();
        expect(lod.pending).toBe(false);
      });
      expect(lod.levels[0]?.object).toBeDefined();
      // three labels a material's pipelines, not those it copies targets with.
      expect(synchronous.mock.calls.filter(([{ label }]) => label)).toEqual([]);
    } finally {
      release();
      lod.dispose();
      target.dispose();
      sun.dispose();
      ground.geometry.dispose();
      ground.material.dispose();
    }
  });

  it("joins only once the pipelines of every target that one camera draws into are ready", async () => {
    const { release } = holdPipelines(({ multisample }) => multisample?.count === 4);
    const lod = arriving();
    const scene = new Scene().add(lod);
    const camera = viewer();
    const targets = [new RenderTarget(32, 32), new RenderTarget(32, 32, { samples: 4 })];
    const draw = async () => {
      for (const target of targets) {
        renderer.setRenderTarget(target);
        renderer.render(scene, camera);
      }
      renderer.setRenderTarget(null);
      await nextFrame();
    };
    try {
      for (let frame = 0; frame < 60; frame++) await draw();
      expect(lod.levels[0]?.object).toBeUndefined();
      release();
      await eventually(async () => {
        await draw();
        expect(lod.levels[0]?.object).toBeDefined();
      });
    } finally {
      release();
      lod.dispose();
      for (const target of targets) target.dispose();
    }
  });

  it("joins though its draws, all built, take longer than a frame may build for", async () => {
    const lod = arriving(new Group().add(freshBox("fine"), freshBox("fine"), freshBox("fine")));
    const scene = new Scene().add(lod);
    const camera = viewer();
    let now = performance.now();
    vi.spyOn(performance, "now").mockImplementation(() => (now += 10));
    try {
      for (let frame = 0; frame < 120 && !lod.levels[0]?.object; frame++) {
        renderer.render(scene, camera);
        await nextFrame();
      }
      expect(lod.levels[0]?.object).toBeDefined();
    } finally {
      lod.dispose();
    }
  });

  it("goes on loading when a target it builds for is disposed", async () => {
    const { made, release } = holdPipelines();
    const lod = arriving();
    const scene = new Scene().add(lod);
    const camera = viewer();
    const target = new RenderTarget(32, 32, { samples: 4 });
    try {
      await eventually(() => {
        renderer.setRenderTarget(target);
        renderer.render(scene, camera);
        renderer.setRenderTarget(null);
        expect(made).toHaveBeenCalled();
      });
      target.dispose();
      release();
      await eventually(() => {
        renderer.render(scene, camera);
        expect(lod.pending).toBe(false);
      });
      expect(lod.error).toBeUndefined();
      expect(lod.levels[0]?.object).toBeDefined();
    } finally {
      release();
      lod.dispose();
      target.dispose();
    }
  });

  it("draws the instance colours assigned meanwhile", async () => {
    const { made, release } = holdPipelines();
    const lod = arriving(
      new Mesh(
        freshBox("").geometry,
        Object.assign(freshBox("").material, { emissiveNode: null, color: new Color(1, 1, 1), emissive: new Color(0.5, 0.5, 0.5) }),
      ),
    );
    const scene = new Scene().add(lod);
    const camera = viewer();
    try {
      await eventually(() => {
        renderer.render(scene, camera);
        expect(made).toHaveBeenCalled();
      });
      lod.instanceColor = new InstancedBufferAttribute(new Float32Array([1, 0, 0]), 3);
      release();
      await eventually(() => {
        renderer.render(scene, camera);
        expect(lod.pending).toBe(false);
      });
      const meshes = lod.children.filter((child) => child instanceof Mesh && child.visible);
      expect(meshes).not.toHaveLength(0);
      for (const mesh of meshes) expect(Reflect.get(mesh, "instanceColor")).not.toBeNull();
    } finally {
      release();
      lod.dispose();
    }
  });

  it("leaves the Lod, freed, when the Lod is disposed", async () => {
    const { release } = holdPipelines();
    const lod = arriving();
    const scene = new Scene().add(lod);
    const camera = viewer();
    try {
      await eventually(() => {
        renderer.render(scene, camera);
        expect(warming(lod)).toBe(true);
      });
      lod.dispose();
      expect(warming(lod)).toBe(false);
      release();
      await nextFrame();
      expect((await render(scene, camera)).some((byte) => byte > 0)).toBe(false);
    } finally {
      release();
      lod.dispose();
    }
  });
});
