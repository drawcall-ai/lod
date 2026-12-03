import * as THREE from "three/webgpu";
import { ImpostorMesh, Lod } from "@drawcall/lod";

/**
 * The scene's shadow casters by size, so a cascade draws only those whose shadow is at
 * least a few of its texels across: grass and plants only into the fine maps near the
 * camera, props into the middle ones, houses and trees into all. A caster's size is its
 * own mesh's bounding diameter in the world: a house's gutter counts as small even where
 * its walls are large, and a Lod's level mesh measures one instance (at scale 1), not
 * all the instances its bounds cover.
 *
 * Casters draw both sides of their faces into the maps (see castBothSides).
 */
export class Casters {
  /** Meshes that cast, with their size in metres. */
  private meshes: { mesh: THREE.Mesh; size: number }[] = [];

  private readonly seen = new WeakSet<THREE.Mesh>();

  /** Takes over every mesh under `root` that casts a shadow now. */
  constructor(root: THREE.Object3D) {
    this.add(root);
  }

  /**
   * Register only new draws beneath `root`, such as a Lod whose level arrived, and forget those taken out of the scene,
   * such as an unloaded level's.
   */
  add(root: THREE.Object3D): void {
    this.meshes = this.meshes.filter(({ mesh }) => mesh.parent !== null);
    root.updateMatrixWorld(true);
    root.traverse((node) => {
      if (!(node instanceof THREE.Mesh) || this.seen.has(node)) return;
      this.seen.add(node);
      if (!node.castShadow) return;
      castBothSides(node);
      const scale = node.matrixWorld.getMaxScaleOnAxis();
      this.meshes.push({ mesh: node, size: 2 * ownSphere(node).radius * scale });
    });
  }

  /** Lets only casters at least `size` metres across cast; returns how many of those draw now. */
  castFrom(size: number): number {
    let drawn = 0;
    for (const { mesh, size: own } of this.meshes) {
      mesh.castShadow = own >= size;
      if (mesh.castShadow && shown(mesh)) drawn++;
    }
    return drawn;
  }
}

/**
 * The bounding sphere of `mesh`'s geometry alone. A Lod bounds its level meshes' geometry by all their instances (an
 * impostor's cards keep their own), so those are measured from their vertices, which hold one instance.
 */
function ownSphere(mesh: THREE.Mesh): THREE.Sphere {
  const geometry: THREE.BufferGeometry = mesh.geometry;
  if (mesh.parent instanceof Lod && !(mesh instanceof ImpostorMesh)) {
    // (CPU only: never drawn, so it holds no GPU buffers to dispose)
    const vertices = new THREE.BufferGeometry().setAttribute("position", geometry.getAttribute("position"));
    vertices.computeBoundingSphere();
    if (!vertices.boundingSphere) throw new Error(`${mesh.name}: no vertices to bound`);
    return vertices.boundingSphere;
  }
  if (!geometry.boundingSphere) geometry.computeBoundingSphere();
  if (!geometry.boundingSphere) throw new Error(`${mesh.name}: no bounding sphere`);
  return geometry.boundingSphere;
}

/** Whether `mesh` draws at all now: it and its parents visible, and an instanced mesh with instances. */
function shown(mesh: THREE.Mesh): boolean {
  if (mesh instanceof THREE.InstancedMesh && mesh.count === 0) return false;
  for (let node: THREE.Object3D | null = mesh; node; node = node.parent) if (!node.visible) return false;
  return true;
}

/**
 * Draw both sides of `root`'s faces into the shadow maps. three's default, back faces
 * only, leaks light wherever a model is open: under eaves, through window reveals into
 * the rooms, as thin lit lines across the shadows of houses. A LOD level gets it as it
 * arrives (see loading.ts), before its shadow draws compile: they depend on it.
 */
export function castBothSides(root: THREE.Object3D): void {
  root.traverse((node) => {
    if (node instanceof THREE.Mesh) for (const material of [node.material].flat()) material.shadowSide = THREE.DoubleSide;
  });
}
