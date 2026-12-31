import { Box3, Group, Matrix4, Raycaster, Scene, Vector3 } from "three/webgpu";
import { describe, expect, it } from "vitest";
import { boxesAtHeights } from "./fixture.js";
import { box } from "../box.js";
import { lodOf } from "../instances.js";
import { GPU_TIMEOUT, renderLod } from "../renderer.js";

/** What a ray down -z at `x`, `y` hits of `lod` in a scene: the instances and where. */
function hitsAt(lod: ReturnType<typeof lodOf>, x: number, y: number) {
  const scene = lod.parent ?? new Scene().add(lod);
  scene.updateMatrixWorld(true);
  return new Raycaster(new Vector3(x, y, 100), new Vector3(0, 0, -1)).intersectObject(scene).map(({ object, instanceId, point }) => {
    expect(object).toBe(lod);
    return [instanceId, Math.round(point.z * 1e6) / 1e6];
  });
}

describe("a Lod's raycast", { timeout: GPU_TIMEOUT }, () => {
  it("hits the first count instances once each, wherever the Lod and its template stand, front to back", () => {
    const template = box();
    template.position.y = 5;
    const lod = lodOf(
      [{ object: template }],
      [new Matrix4(), new Matrix4().makeTranslation(0, 0, 10), new Matrix4().makeTranslation(50, 0, 0), new Matrix4().makeScale(0, 0, 0)],
    );
    lod.position.x = 3;
    expect(hitsAt(lod, 3.3, 5.5)).toEqual([
      [1, 11],
      [0, 1],
    ]);
    expect(hitsAt(lod, 3.3, 0)).toEqual([]);
    lod.count = 1;
    expect(hitsAt(lod, 3.3, 5.5)).toEqual([[0, 1]]);
    lod.dispose();
  });

  it("hits the finest level loaded that draws something", () => {
    const small = box();
    small.scale.setScalar(0.5);
    const empty = lodOf([{ object: new Group() }, { object: small }], 1);
    expect(hitsAt(empty, 0.1, 0.2)).toEqual([[0, 0.5]]);
    empty.dispose();
    const bounds = new Box3(new Vector3(-1, -1, -1), new Vector3(1, 1, 1));
    const waiting = lodOf([{ load: async () => box(), box: bounds, maxPixels: Infinity }, { object: small }], 1);
    expect(hitsAt(waiting, 0.1, 0.2)).toEqual([[0, 0.5]]);
    waiting.dispose();
  });

  it("hits nothing but instances, before it has drawn or after", () => {
    const { lod, camera } = boxesAtHeights([100, 50]);
    // Inside the instances' bounds, whose corners a mesh of the Lod's own holds, beside the instances.
    for (let i = 0; i < 3; i++) {
      renderLod(lod, camera);
      expect(hitsAt(lod, 0.3, -0.5)).toHaveLength(2);
      expect(hitsAt(lod, 5, 5)).toEqual([]);
    }
    lod.dispose();
  });
});
