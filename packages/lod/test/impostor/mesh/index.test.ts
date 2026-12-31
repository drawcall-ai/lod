import { Raycaster, RGBAFormat, Vector3 } from "three/webgpu";
import { describe, expect, it } from "vitest";
import type { Impostor } from "../../../src/impostor/impostor.js";
import { ImpostorMesh } from "../../../src/impostor/mesh/index.js";
import { GPU_TIMEOUT } from "../../renderer.js";

const make = (): Impostor => ({
  layout: "full",
  frames: 4,
  size: 16,
  box: [-1, 0, -1, 1, 2, 1],
  halfSize: 1.5,
  maps: ["base", "normalDepth", "orm"],
  layers: [0, 1, 2].map(() => ({ format: RGBAFormat, mipmaps: [16, 8, 4].map((size) => new Uint8Array(size * size * 4)) })),
});

describe("ImpostorMesh", { timeout: GPU_TIMEOUT }, () => {
  it("shares its material's textures with its clones until the last is disposed", () => {
    const a = new ImpostorMesh(make());
    const clone = a.clone();
    const [texture] = a.material.textures;
    let disposed = 0;
    texture?.addEventListener("dispose", () => disposed++);
    a.dispose();
    a.dispose();
    expect(disposed).toBe(0);
    clone.dispose();
    expect(disposed).toBe(1);
  });

  it("raycasts the source's box where it stands", () => {
    const mesh = new ImpostorMesh(make());
    mesh.position.x = 10;
    mesh.updateMatrixWorld();
    const hits: Parameters<ImpostorMesh["raycast"]>[1] = [];
    mesh.raycast(new Raycaster(new Vector3(10, 1, 10), new Vector3(0, 0, -1)), hits);
    expect(hits.map((hit) => hit.distance)).toEqual([9]);
  });
});
