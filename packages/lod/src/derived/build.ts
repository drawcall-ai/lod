import type { Object3D } from "three/webgpu";
import { withBaker } from "../baker.js";
import type { BakeImpostorOptions } from "../impostor/bake/index.js";
import type { ImpostorMeshOptions } from "../impostor/mesh/index.js";
import type { SimplifyOptions } from "../simplify/index.js";
import { placeLike } from "../three.js";

/**
 * A level derived from a source:
 *
 * - `simplify`: its geometry decimated, drawn with its own materials (see `simplify`).
 * - `baked`: its look baked onto a low-poly mesh, `low` or one simplified from it (see `bakeMesh`).
 * - `impostor`: its look from every direction on a card (see `bakeImpostor`), drawn as `draw` says.
 */
export type DerivedLevel =
  | ({ type: "simplify" } & SimplifyOptions)
  | ({ type: "baked"; textureSize?: number } & ({ low: Object3D; ratio?: never } | { low?: never; ratio?: number }))
  | ({ type: "impostor"; draw?: ImpostorMeshOptions } & BakeImpostorOptions);

/**
 * Build `level` from `source`, placed like it: an object to give a Lod as a level's. Bakes draw on a
 * WebGPU device of their own, which builds running together share. The object is yours to dispose: a simplified one
 * shares the source's materials, while a baked mesh or an impostor has a material and maps of its own.
 */
export async function buildLevel(source: Object3D, level: DerivedLevel): Promise<Object3D> {
  // Pages that only draw stored levels never load what builds them.
  switch (level.type) {
    case "simplify": {
      const { simplify } = await import("../simplify/index.js");
      return simplify(source, level);
    }
    case "baked": {
      const { bakeMesh } = await import("../baked/index.js");
      const { type: _, ...options } = level;
      return withBaker(async (renderer) => bakeMesh(source, { ...options, renderer: await renderer() }));
    }
    case "impostor": {
      const { bakeImpostor } = await import("../impostor/bake/index.js");
      const { ImpostorMesh } = await import("../impostor/mesh/index.js");
      const { type: _, draw, ...options } = level;
      const impostor = await withBaker(async (renderer) => bakeImpostor(source, await renderer(), options));
      const mesh = new ImpostorMesh(impostor, draw);
      mesh.name = `${source.name || "object"} impostor`;
      placeLike(mesh, source);
      return mesh;
    }
  }
}
