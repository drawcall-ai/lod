import type { Object3D, Renderer } from "three/webgpu";
import { bakeMesh } from "../baked/index.js";
import { bakeImpostor } from "../impostor/bake/index.js";
import { ImpostorMesh } from "../impostor/mesh/index.js";
import { simplify } from "../simplify/index.js";
import { placeLike } from "../three.js";
import type { Derived } from "./level.js";

/** What a baked level bakes beside its source: its low shell and its interior's rooms, where it names them. */
export interface BakedParts {
  low?: Object3D;
  interior?: readonly Object3D[];
}

/**
 * Build the level `request` asks for from `source`, with the baked level's `low` shell and `interior` rooms if it names
 * them. `renderer` answers the renderer to bake with, asked for only by a bake that draws.
 */
export async function buildLevel(source: Object3D, request: Derived, { low, interior }: BakedParts, renderer: () => Promise<Renderer>): Promise<Object3D> {
  switch (request.type) {
    case "simplify":
      return simplify(source, { ratio: request.ratio });
    case "impostor": {
      const { type: _, draw: __, ...options } = request;
      const object = new ImpostorMesh(await bakeImpostor(source, await renderer(), options));
      object.name = `${source.name || "object"} impostor`;
      placeLike(object, source);
      return object;
    }
    case "baked": {
      const shell = low ? { low } : { ratio: request.ratio };
      return bakeMesh(source, { textureSize: request.textureSize, renderer: await renderer(), interior, ...shell });
    }
  }
}
