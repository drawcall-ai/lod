import { AmbientLight, Mesh, MeshStandardMaterial, OrthographicCamera, Scene, BoxGeometry } from "three/webgpu";
import { describe, expect, it, vi } from "vitest";
import { drawRangesOf } from "../../src/instanced/draws.js";
import { Lod } from "../../src/lod.js";
import { GPU_TIMEOUT, render, renderer } from "../renderer.js";

const camera = new OrthographicCamera(-2, 2, 2, -2, 0.1, 10);
camera.position.z = 5;

/** A Lod of one box at `x`, and whether `pixels` show it. */
const boxAt = (x: number) => {
  const lod = new Lod([{ object: new Mesh(new BoxGeometry(0.5, 0.5, 0.5), new MeshStandardMaterial()) }]);
  lod.position.x = x;
  return lod;
};
const shows = (pixels: Uint8Array, x: number) => (pixels[(32 * 64 + 32 + x * 16) * 4 + 3] ?? 0) > 0;

describe("the draws Lods share", { timeout: GPU_TIMEOUT }, () => {
  it("keep what other Lods sorted as Lods come, sort again and go", async () => {
    const [left, middle, right] = [boxAt(-1), boxAt(0), boxAt(1)];
    const scene = new Scene().add(new AmbientLight(), left, middle);
    const drawn = async () => {
      const pixels = await render(scene, camera);
      return [-1, 0, 1].map((x) => shows(pixels, x));
    };
    await drawn();
    expect(await drawn()).toEqual([true, true, false]);
    const compute = vi.spyOn(renderer, "compute");
    middle.instanceMatrix.needsUpdate = true;
    expect(await drawn()).toEqual([true, true, false]);
    // The left one drew what it had sorted before.
    expect(compute.mock.calls.map(([nodes]) => (Array.isArray(nodes) ? nodes.length : 1))).toEqual([1]);
    compute.mockRestore();
    middle.removeFromParent();
    middle.dispose();
    scene.add(right);
    await drawn();
    expect(await drawn()).toEqual([true, false, true]);
    left.dispose();
    right.dispose();
  });

  it("are sorted for the others when one Lod's sort fails, which that Lod alone reports", async () => {
    const [broken, whole] = [boxAt(-1), boxAt(1)];
    const scene = new Scene().add(new AmbientLight(), broken, whole);
    await render(scene, camera);
    const report = vi.spyOn(console, "error").mockImplementation(() => {});
    const compute = renderer.compute.bind(renderer);
    let failures = 0;
    // Fails them together, then the first on its own.
    const failing = vi.spyOn(renderer, "compute").mockImplementation((nodes, ...rest) => {
      if (failures++ < 2) throw new Error("test sort failure");
      return compute(nodes, ...rest);
    });
    try {
      const pixels = await render(scene, camera);
      expect(shows(pixels, 1)).toBe(true);
      expect(broken.error?.message).toBe("test sort failure");
      expect(whole.error).toBeUndefined();
    } finally {
      failing.mockRestore();
      report.mockRestore();
      broken.dispose();
      whole.dispose();
    }
  });

  it("are not taken over within the render that frees them", async () => {
    const ranges = drawRangesOf(renderer);
    const range = ranges.take(7);
    ranges.give(range);
    expect(ranges.take(7)).not.toBe(range);
    await Promise.resolve();
    expect(ranges.take(7)).toBe(range);
  });

  it("never overlap, however many a Lod has", () => {
    const ranges = drawRangesOf(renderer);
    const taken = [600, 600, 3000, 1].map((count) => ranges.take(count));
    for (const { args, first, count } of taken) {
      expect((first + count) * 5).toBeLessThanOrEqual(args.count);
      const others = taken.filter((other) => other.args === args && other.first !== first);
      expect(others.every((other) => other.first >= first + count || other.first + other.count <= first)).toBe(true);
    }
    expect(new Set(taken).size).toBe(4);
  });
});
