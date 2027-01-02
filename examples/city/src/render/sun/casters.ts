import * as THREE from "three/webgpu";
import { Lod } from "@drawcall/lod";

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
      if (!(node instanceof THREE.Mesh) || !node.castShadow || this.seen.has(node)) return;
      const radius = ownRadius(node);
      if (radius === undefined) return;
      this.seen.add(node);
      castBothSides(node);
      const scale = node.matrixWorld.getMaxScaleOnAxis();
      this.meshes.push({ mesh: node, size: 2 * radius * scale });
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
 * The bounding radius of `mesh`'s geometry alone: for a Lod's level mesh, in an instance's space, else in its own. A Lod
 * bounds its level meshes' geometry by all their instances (an impostor's cards keep their own), so those are measured
 * from the vertices they share with a level object's mesh, scaled by the largest placement of such a mesh in an
 * instance. Undefined for a mesh of a level still arriving, which no level object shares yet.
 */
function ownRadius(mesh: THREE.Mesh): number | undefined {
  const { parent } = mesh;
  if (!(parent instanceof Lod) || "isImpostorMesh" in mesh) return sphereOf(mesh.geometry, mesh.name).radius;
  // The Lod's sentinel, the one mesh of its own not drawing a level, bounds all the instances: measured as it is.
  if (mesh.geometry instanceof THREE.InstancedBufferGeometry) return sphereOf(mesh.geometry, mesh.name).radius;
  const position = mesh.geometry.getAttribute("position");
  let scale = 0;
  for (const { object } of parent.levels) {
    if (!object) continue;
    object.updateWorldMatrix(true, true);
    const outside = object.parent ? object.parent.matrixWorld.clone().invert() : new THREE.Matrix4();
    object.traverse((node) => {
      if (!(node instanceof THREE.Mesh) || node.geometry.getAttribute("position") !== position) return;
      scale = Math.max(scale, outside.clone().multiply(node.matrixWorld).getMaxScaleOnAxis());
    });
  }
  if (scale === 0) return undefined;
  // (CPU only: never drawn, so it holds no GPU buffers to dispose)
  return sphereOf(new THREE.BufferGeometry().setAttribute("position", position), mesh.name).radius * scale;
}

function sphereOf(geometry: THREE.BufferGeometry, name: string): THREE.Sphere {
  if (!geometry.boundingSphere) geometry.computeBoundingSphere();
  if (!geometry.boundingSphere) throw new Error(`${name}: no bounding sphere`);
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
