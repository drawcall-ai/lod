import { foliageLevels } from "@drawcall/lod";
import { DoubleSide, Mesh, type Object3D } from "three/webgpu";

export const leaves = { translucency: 0.6 };

/** Light the leaves on both meshes and impostors. Only taller plants cast shadows. */
export function plantLevel(object: Object3D, castShadow: boolean): void {
  foliageLevels(object, leaves);
  object.traverse((node) => {
    node.castShadow = castShadow;
    node.receiveShadow = true;
    if (castShadow && node instanceof Mesh) for (const material of [node.material].flat()) material.shadowSide = DoubleSide;
  });
}
