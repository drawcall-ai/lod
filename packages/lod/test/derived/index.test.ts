import { BoxGeometry, Mesh, MeshStandardMaterial, PerspectiveCamera, Scene, AmbientLight, SphereGeometry } from "three/webgpu";
import { describe, expect, it } from "vitest";
import { buildLevel, decodeLevel, encodeLevel, Lod, type DerivedLevel } from "../../src/index.js";
import { isImpostorMesh } from "../../src/three.js";
import { GPU_TIMEOUT, eventually, render } from "../renderer.js";

function ball(): Mesh {
  const mesh = new Mesh(new SphereGeometry(1, 24, 16), new MeshStandardMaterial({ color: 0x40c060 }));
  mesh.position.set(0.5, 0.25, 0);
  mesh.castShadow = true;
  return mesh;
}

const lit = (pixels: Uint8Array) => pixels.reduce((sum, value, i) => sum + (i % 4 === 3 && value > 127 ? 1 : 0), 0);

describe("a level built without a loader", { timeout: GPU_TIMEOUT }, () => {
  it.each<DerivedLevel>([
    { type: "simplify", ratio: 0.5 },
    { type: "baked", ratio: 0.5, textureSize: 32 },
    { type: "baked", low: new Mesh(new BoxGeometry(2, 2, 2)), textureSize: 32 },
    { type: "impostor", frames: 4, resolution: 32, layout: "full" },
  ])("draws in a Lod as its source stands, and the same from its file: $type", async (level) => {
    const source = ball();
    const built = await buildLevel(source, level);
    const stored = await decodeLevel(await encodeLevel(built));
    expect(stored.position.toArray()).toEqual(source.position.toArray());
    expect([built.castShadow, stored.castShadow]).toEqual([true, true]);
    const camera = new PerspectiveCamera(40, 1, 0.1, 50);
    camera.position.set(0, 0, 6);
    const counts: number[] = [];
    for (const object of [source, built, stored]) {
      const lod = new Lod([{ object }]);
      const scene = new Scene().add(new AmbientLight(0xffffff, 3), lod);
      await eventually(async () => {
        await render(scene, camera);
        expect(lod.pending).toBe(false);
        expect(lit(await render(scene, camera))).toBeGreaterThan(100);
      });
      expect(lod.error).toBeUndefined();
      counts.push(lit(await render(scene, camera)));
      lod.dispose();
    }
    const [drawn = 0, own = 0, read = 0] = counts;
    expect(Math.abs(read - own) / own).toBeLessThan(0.05);
    // The box shell is larger than the ball.
    if (!("low" in level)) expect(Math.abs(own - drawn) / drawn).toBeLessThan(0.15);
    if (isImpostorMesh(stored)) await expect(encodeLevel(stored)).rejects.toThrow(/encode a baked impostor/);
  });

  it("refuses bytes that hold no level", async () => {
    await expect(decodeLevel(new Uint8Array(64))).rejects.toThrow(/Invalid mesh file/);
    await expect(decodeLevel(new Uint8Array([0xab, 0x4b, 0x54, 0x58, 0, 0, 0, 0]))).rejects.toThrow(/Invalid impostor file/);
  });
});
