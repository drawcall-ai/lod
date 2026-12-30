import { DoubleSide, Mesh, type Object3D } from "three/webgpu";

/** Set how a plant's level takes part in shadows: only taller plants cast them. */
export function plantLevel(object: Object3D, castShadow: boolean): void {
  object.traverse((node) => {
    node.castShadow = castShadow;
    node.receiveShadow = true;
    if (castShadow && node instanceof Mesh) for (const material of [node.material].flat()) material.shadowSide = DoubleSide;
  });
}
