import assert from "node:assert/strict";
import { test } from "node:test";
import { MeshBasicMaterial, PerspectiveCamera } from "three/webgpu";
import { plan } from "../../src/world/plan.ts";
import { CELL, CELLS, EXTENT } from "../../src/world/terrain.ts";
import { TerrainMesh } from "../../src/world/terrain-mesh.ts";

test("no level of the ground rises above the heights things stand on", () => {
  const { terrain } = plan(7);
  const mesh = new TerrainMesh(terrain, new MeshBasicMaterial());
  // its coarsest levels as built, then the levels cameras low and high over the town choose
  assertBelow(mesh);
  const coarsest = mesh.geometry.drawRange.count;
  const drawn: number[] = [];
  for (const height of [2, 60, 600]) {
    const camera = new PerspectiveCamera(60, 1, 0.1, 50000);
    camera.position.set(0, terrain.height(0, 0) + height, 0);
    camera.updateMatrixWorld();
    mesh.update(camera, 1000);
    assertBelow(mesh);
    drawn.push(mesh.geometry.drawRange.count);
  }
  // a camera low over the ground draws finer levels than one high above it, or none
  const [low = 0, , high = 0] = drawn;
  assert.ok(low > high && high > coarsest, `the ground draws ${drawn.join(", ")} indices from 2, 60 and 600 m, ${coarsest} as built`);

  /**
   * Asserts that the levels `mesh` draws cover every cell of the grid once, and lie at or below the ground at every grid
   * point their triangles cover.
   */
  function assertBelow({ geometry }: TerrainMesh): void {
    const position = geometry.getAttribute("position");
    const index = geometry.getIndex();
    if (!index) throw new Error("the ground has no index");
    const corner = (k: number) => {
      const v = index.getX(k);
      return [position.getX(v), position.getY(v), position.getZ(v)] as const;
    };
    // how many triangles hold a point inside each cell, off every edge a level's triangles have
    const covers = new Map<number, number>();
    for (let t = geometry.drawRange.start; t + 2 < Math.min(index.count, geometry.drawRange.start + geometry.drawRange.count); t += 3) {
      const [[x0, y0, z0], [x1, y1, z1], [x2, y2, z2]] = [corner(t), corner(t + 1), corner(t + 2)];
      const area = (x1 - x0) * (z2 - z0) - (x2 - x0) * (z1 - z0);
      // skirts stand upright, and the ring lies outside the grid
      if (Math.abs(area) < 1e-6 || Math.max(Math.abs(x0), Math.abs(x1), Math.abs(x2), Math.abs(z0), Math.abs(z1), Math.abs(z2)) > EXTENT) continue;
      const cells = (a: number, b: number, c: number): [number, number] => [
        Math.ceil((Math.min(a, b, c) + EXTENT) / CELL),
        Math.floor((Math.max(a, b, c) + EXTENT) / CELL),
      ];
      const [i0, i1] = cells(x0, x1, x2);
      const [j0, j1] = cells(z0, z1, z2);
      // barycentric weights of corners 0 and 1 at (x, z), or null outside the triangle
      const covered = (x: number, z: number) => {
        const u = ((x1 - x) * (z2 - z) - (x2 - x) * (z1 - z)) / area;
        const v = ((x2 - x) * (z0 - z) - (x0 - x) * (z2 - z)) / area;
        return u >= -1e-9 && v >= -1e-9 && u + v <= 1 + 1e-9 ? { u, v } : null;
      };
      for (let j = j0; j <= j1; j++)
        for (let i = i0; i <= i1; i++) {
          if (i < CELLS && j < CELLS && covered(-EXTENT + (i + 0.25) * CELL, -EXTENT + (j + 0.25) * CELL))
            covers.set(j * CELLS + i, (covers.get(j * CELLS + i) ?? 0) + 1);
          const [x, z] = [-EXTENT + i * CELL, -EXTENT + j * CELL];
          const at = covered(x, z);
          if (!at) continue;
          const y = at.u * y0 + at.v * y1 + (1 - at.u - at.v) * y2;
          assert.ok(y <= terrain.height(x, z) + 1e-3, `the ground at (${x}, ${z}) lies ${y - terrain.height(x, z)} m above the grid`);
        }
    }
    for (let k = 0; k < CELLS * CELLS; k++)
      assert.equal(covers.get(k), 1, `grid cell ${k % CELLS}, ${Math.floor(k / CELLS)} is covered ${covers.get(k) ?? 0} times`);
  }
});
