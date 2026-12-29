import {
  AmbientLight,
  BoxGeometry,
  Color,
  Group,
  Mesh,
  MeshStandardMaterial,
  Matrix4,
  PerspectiveCamera,
  OrthographicCamera,
  Scene,
  SphereGeometry,
  StorageInstancedBufferAttribute,
} from "three/webgpu";
import { Fn, storage, vec4 } from "three/tsl";
import { it, expect, vi } from "vitest";
import { Lod } from "../../src/lod.js";
import { bakeMesh } from "../../src/baked/index.js";
import { ImpostorMesh } from "../../src/impostor/mesh/index.js";
import { bakeImpostor } from "../../src/impostor/bake/index.js";
import { Wind } from "../../src/wind/index.js";
import { GPU_TIMEOUT, bakeRenderer, renderer, render } from "../renderer.js";

for (const kind of ["cards", "baked"]) {
  it(
    "groups " + kind + " across siblings with the pixels of individual draws",
    async () => {
      const make = async (right: boolean) => {
        const model = new Mesh(
          right ? new SphereGeometry(0.85, 12, 8) : new BoxGeometry(1.5, 1.5, 1.5),
          new MeshStandardMaterial({ color: right ? 0x33bbff : 0xff7733 }),
        );
        const object =
          kind === "cards"
            ? new ImpostorMesh(await bakeImpostor(model, bakeRenderer, { frames: 4, resolution: 32 }))
            : await bakeMesh(model, { renderer: bakeRenderer, textureSize: 64, low: model });
        const lod = new Lod([{ object }]);
        lod.position.x = right ? 1 : -1;
        lod.setColorAt(0, new Color(1, 0.8, 1));
        return lod;
      };
      const left = await make(false),
        right = await make(true);
      const scene = new Scene().add(new AmbientLight(0xffffff, 2), left, new Group().add(right));
      const camera = new OrthographicCamera(-2, 2, 2, -2, 0.1, 15);
      camera.position.z = 5;
      await render(scene, camera);
      const single = await render(scene, camera);
      expect(single.some((x) => x > 0)).toBe(true);
      scene.add(right);
      const draws = vi.spyOn(renderer, "renderObject");
      const compute = vi.spyOn(renderer, "compute");
      left.instanceMatrix.needsUpdate = right.instanceMatrix.needsUpdate = true;
      const pixels = await render(scene, camera);
      expect(compute).toHaveBeenCalledTimes(1);
      expect(left.error ?? right.error).toBeUndefined();
      expect(draws.mock.calls.length).toBe(1);
      draws.mockRestore();
      const diff = pixels.filter((x, i) => Math.abs(x - (single[i] ?? 0)) > 1);
      expect(diff.length).toBe(0);
      compute.mockClear();
      await render(scene, camera);
      expect(compute).not.toHaveBeenCalled();
      compute.mockRestore();
      left.autoUpdate = false;
      expect(await render(scene, camera)).toEqual(pixels);
      left.autoUpdate = true;
      const other = camera.clone();
      other.position.x = 2;
      expect(await render(scene, other)).not.toEqual(pixels);
      expect(await render(scene, camera)).toEqual(pixels);
      right.layers.set(1);
      expect(await render(scene, camera)).not.toEqual(pixels);
      right.layers.set(0);
      expect(await render(scene, camera)).toEqual(pixels);
      left.position.y = 1;
      const colors = new StorageInstancedBufferAttribute(new Float32Array([1, 1, 1, 1]), 4);
      right.instanceColor = colors;
      const lit = await render(scene, camera);
      const black = Fn(() => {
        storage(colors, "vec4", 0)
          .element(0)
          .assign(vec4(0, 0, 0, 1));
      })().compute(1);
      renderer.compute(black);
      const moved = await render(scene, camera);
      expect(moved).not.toEqual(lit);
      scene.add(new Group().add(right));
      const reference = await render(scene, camera);
      expect(moved.filter((x, i) => Math.abs(x - (reference[i] ?? 0)) > 1).length).toBe(0);
      left.dispose();
      right.dispose();
      colors.dispose();
      black.dispose();
    },
    GPU_TIMEOUT,
  );
}

it(
  "keeps the fade aligned across grouped and individual levels and excludes wind and tinted cards",
  async () => {
    const model = new Mesh(new BoxGeometry(2, 2, 2), new MeshStandardMaterial({ color: 0x88aa33 }));
    const data = await bakeImpostor(model, bakeRenderer, { frames: 4, resolution: 32 });
    const make = () => {
      const lod = new Lod([{ object: model }, { object: new ImpostorMesh(data), maxPixels: 20 }], 2);
      lod.setMatrixAt(0, new Matrix4().makeTranslation(0, 1.3, -10.1));
      lod.setMatrixAt(1, new Matrix4().makeTranslation(0, -1.3, -10.1));
      return lod;
    };
    const left = make(),
      right = make();
    left.position.x = -1.3;
    right.position.x = 1.3;
    const scene = new Scene().add(new AmbientLight(0xffffff, 2), left, new Group().add(right));
    const camera = new PerspectiveCamera(60, 1, 0.1, 100);
    await render(scene, camera);
    const single = await render(scene, camera);
    scene.add(right);
    const draws = vi.spyOn(renderer, "renderObject");
    const pixels = await render(scene, camera);
    expect(draws).toHaveBeenCalledTimes(3);
    expect(pixels.filter((x, i) => Math.abs(x - (single[i] ?? 0)) > 1).length).toBe(0);
    const extra = make();
    scene.add(extra);
    new Wind().apply(extra, { amplitude: 0.1 });
    await render(scene, camera);
    draws.mockClear();
    await render(scene, camera);
    expect(draws).toHaveBeenCalledTimes(5);
    const card = right.children.find((node) => node instanceof ImpostorMesh);
    if (!card) throw new Error("expected an impostor");
    card.material.color.setRGB(1, 0, 0);
    draws.mockClear();
    await render(scene, camera);
    expect(draws).toHaveBeenCalledTimes(6);
    draws.mockRestore();
    for (const lod of [left, right, extra]) lod.dispose();
  },
  GPU_TIMEOUT,
);

it(
  "draws clones of one bake together and keeps the queued draw when a sibling is freed",
  async () => {
    const model = new Mesh(new BoxGeometry(), new MeshStandardMaterial());
    const baked = await bakeMesh(model, { renderer: bakeRenderer, textureSize: 32, low: model });
    const left = new Lod([{ object: baked }]);
    const right = left.clone();
    left.position.x = -1;
    right.position.x = 1;
    const scene = new Scene().add(new AmbientLight(0xffffff, 2), left, right);
    const camera = new OrthographicCamera(-2, 2, 2, -2, 0.1, 15);
    camera.position.z = 5;
    await render(scene, camera);
    const draw = vi.spyOn(renderer, "renderObject");
    const both = await render(scene, camera);
    expect(draw).toHaveBeenCalledOnce();
    const geometry = draw.mock.calls[0]?.[3];
    expect(geometry?.indirectOffset).toBe(0);
    draw.mockRestore();
    vi.spyOn(right, "update").mockImplementationOnce(() => right.dispose());
    const remaining = await render(scene, camera);
    expect(remaining.some((x) => x > 0)).toBe(true);
    expect(remaining).not.toEqual(both);
    expect(remaining).toEqual(await render(scene, camera));
    left.dispose();
  },
  GPU_TIMEOUT,
);
