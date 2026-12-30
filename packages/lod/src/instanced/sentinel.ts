import { Float32BufferAttribute, InstancedBufferGeometry, Mesh, MeshBasicNodeMaterial, type Box3, type Layers, type Sphere } from "three/webgpu";

const MATERIAL = new MeshBasicNodeMaterial();

/**
 * What a Lod draws until a renderer has drawn it, to learn which: three tells a mesh its renderer, but not a LOD. It
 * draws no instances, on the Lod's layers, and casts, so that a Lod that only casts learns its renderer in a shadow pass.
 * It bounds the instances for Box3.setFromObject, as the level meshes do once there are some: its box is theirs, and its
 * vertices that box's corners, which the precise form reads.
 */
export class Sentinel extends Mesh<InstancedBufferGeometry> {
  constructor(
    private readonly bounds: { readonly sphere: Sphere; readonly box: Box3 },
    layers: Layers,
    see: (renderer: unknown) => void,
  ) {
    const geometry = new InstancedBufferGeometry().setAttribute("position", new Float32BufferAttribute(new Float32Array(24), 3));
    geometry.instanceCount = 0;
    geometry.boundingBox = bounds.box;
    geometry.boundingSphere = bounds.sphere;
    super(geometry, MATERIAL);
    this.frustumCulled = false;
    this.layers = layers;
    this.castShadow = true;
    this.onBeforeRender = see;
  }

  /** Only the Lod's raycast hits its instances: three tests a mesh even while it is not visible. */
  override raycast(): void {}

  /** Put its vertices at the corners of the bounds as they are now; at the origin while nothing bounds the instances. */
  place(): void {
    const { box } = this.bounds;
    const position = this.geometry.getAttribute("position");
    const empty = box.isEmpty();
    let moved = false;
    for (let i = 0; i < 8; i++) {
      const x = empty ? 0 : i & 1 ? box.max.x : box.min.x;
      const y = empty ? 0 : i & 2 ? box.max.y : box.min.y;
      const z = empty ? 0 : i & 4 ? box.max.z : box.min.z;
      if (position.getX(i) === x && position.getY(i) === y && position.getZ(i) === z) continue;
      position.setXYZ(i, x, y, z);
      moved = true;
    }
    if (moved) position.needsUpdate = true;
  }
}
