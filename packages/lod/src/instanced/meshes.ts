import {
  type Box3,
  BufferGeometry,
  type Camera,
  type Color,
  IndirectStorageBufferAttribute,
  type Layers,
  Matrix4,
  Mesh,
  type Object3D,
  type Sphere,
} from "three/webgpu";
import { setFadeSource, type DrawnInstances, type InstanceSlots } from "../levels/fade.js";
import { levelMaterial } from "../levels/material.js";
import { impostorInstances, type ImpostorMesh } from "../impostor/mesh/index.js";
import { isImpostorMesh, isInstancedMesh, isLOD, isLine, isMesh, isPoints, isSprite, rejectSkinned } from "../three.js";
import { register, leave } from "./group.js";
import { at } from "../at.js";
import { DRAW_BYTES, type IndirectDraw } from "./rows.js";

// The meshes that draw a Lod's level: one plain three Mesh per mesh and material group of its object, or an
// ImpostorMesh for an impostor, each drawing every instance in its level's list for a camera with one indirect draw.

/** One indirect draw of nothing: what a level mesh draws before its Lod's first sort for a camera. */
const NOTHING = new IndirectStorageBufferAttribute(new Uint32Array(DRAW_BYTES / 4), 1);

/** A mesh of a level's object and one of its material groups, with where it sits in the instance's space. */
export interface Part {
  template: Mesh;
  placement: Matrix4;
  group: number;
  draw: IndirectDraw;
}

/** What every level mesh of one Lod draws from. */
export interface MeshInputs {
  /** The instances, which a mesh made later draws too. */
  readonly instances: DrawnInstances;
  /**
   * Around every instance, in the Lod's space: what its meshes are culled by, and their box, which three's
   * Box3.setFromObject reads.
   */
  readonly bounds: Sphere;
  readonly box: Box3;
  /** Per camera, the instances in each level's list and where its indirect draws lie. */
  readonly slots: (camera: Camera) => InstanceSlots | null;
  /** One instance's bounding radius in its own space, which shadow casters are cut off at. */
  readonly radius: number;
  /** The Lod's layers, which its meshes are on. */
  readonly layers: Layers;
  /**
   * Where `camera`'s indirect draws lie as `renderer` draws a mesh for it, its lists sorted: the camera's due sort runs
   * now; null before the Lod's first sort for it. Never throws: three is rendering.
   */
  readonly drawFor: (renderer: unknown, camera: Camera) => InstanceSlots["args"] | null;
}

/** `object`'s meshes and material groups, each with where it sits in the instance's space, for level `level`. */
export function partsOf(object: Object3D, level: number): Part[] {
  rejectSkinned(object, "Lod");
  object.updateWorldMatrix(true, true);
  const outside = object.parent ? object.parent.matrixWorld.clone().invert() : new Matrix4();
  const found: Part[] = [];
  object.traverse((node) => {
    if (isLOD(node)) throw new Error(`Lod: levels cannot contain a LOD ("${node.name}")`);
    if (isInstancedMesh(node) && !isImpostorMesh(node)) throw new Error(`Lod: levels cannot contain an InstancedMesh ("${node.name}")`);
    if (isLine(node) || isPoints(node) || isSprite(node)) throw new Error(`Lod: levels draw meshes, not the line, points or sprite "${node.name}"`);
    if (!isMesh(node)) return;
    const placement = outside.clone().multiply(node.matrixWorld);
    ranges(node).forEach((range, group) => found.push({ template: node, placement, group, draw: { level, ...range } }));
  });
  return found;
}

/** The index (or vertex) ranges `mesh` draws, clipped to its draw range, in group order, empty draws included. */
function ranges(mesh: Mesh): Array<{ count: number; start: number; indexed: boolean }> {
  const { geometry } = mesh;
  const indexed = geometry.index !== null;
  const total = geometry.index?.count ?? geometry.getAttribute("position").count;
  const groups = Array.isArray(mesh.material) ? geometry.groups : [{ start: 0, count: total }];
  return groups.map(({ start, count }) => {
    const first = Math.min(total, Math.max(0, start, geometry.drawRange.start));
    const end = Math.min(total, start + count, geometry.drawRange.start + geometry.drawRange.count);
    return { count: Math.max(0, end - first), start: first, indexed };
  });
}

/** A level's meshes, which draw once their indirect draws lie among a camera's (see `drawFrom`). */
export interface LevelMeshes {
  readonly meshes: Mesh[];
  /** The meshes' indirect draws, in order. */
  readonly draws: IndirectDraw[];
  /** Draw from the camera's draw `first` on, where its Lod laid `draws` (see `InstanceSlots.args`). */
  drawFrom(first: number): void;
  register(): void;
}

/** The meshes drawing `parts`, tinted by `tint`. */
export function levelMeshes(parts: readonly Part[], tint: Color, inputs: MeshInputs): LevelMeshes {
  let first: number | null = null;
  const offset = (i: number) => (first === null ? null : (first + i) * DRAW_BYTES);
  const meshes = parts.map((part, i) => levelMesh(part, () => offset(i), tint, inputs));
  return {
    meshes,
    register: () => meshes.forEach((mesh, i) => register(mesh, inputs, () => offset(i), at(parts, i))),
    draws: parts.map((part) => part.draw),
    drawFrom: (start) => void (first = start),
  };
}

/**
 * Release `mesh`, a mesh of a Lod's own, which may never have been added, and what three keeps to draw it. A plain level
 * mesh's geometry becomes a spare: disposing it would destroy buffers other meshes draw.
 */
export function freeMesh(mesh: Mesh): void {
  leave(mesh);
  // ImpostorMesh.dispose also destroys its instance buffers, which are the Lod's.
  if (isImpostorMesh(mesh)) mesh.material.release();
  // A geometry of its own, or one over buffers already disposed, goes now.
  const shared = sharedOf.get(mesh.geometry);
  const pool = shared && spares.get(shared);
  if (pool) pool.push(mesh.geometry);
  else mesh.geometry.dispose();
  // What Object3D's dispose fires: three frees a mesh's render objects, and their bindings, only once it hears it.
  mesh.dispatchEvent({ type: "dispose" });
}

/** Point every mesh of `meshes` at `instances`, which changed: survivors scale or no longer do, or the attributes were replaced. */
export function drawInstances(meshes: readonly Mesh[], instances: DrawnInstances): void {
  for (const mesh of meshes) {
    if (isImpostorMesh(mesh)) mesh.instanceMatrix = instances.matrices;
    Object.assign(mesh, { instanceColor: instances.colors });
  }
}

/**
 * Material group `group` of `template` drawn for every instance in level `level`'s list, from byte `offset()` of a
 * camera's draws, once there is one, on the Lod's layers. Only the Lod's raycast hits its instances.
 */
function levelMesh({ template, placement, group }: Part, offset: () => number | null, tint: Color, inputs: MeshInputs): Mesh {
  const { instances, bounds, box, slots, radius, layers, drawFor } = inputs;
  // Both are placed in the instance's space in the shader: an impostor's card, and any other mesh's geometry as it is.
  const mesh = isImpostorMesh(template) ? card(template, placement, inputs) : plain(template, group, inputs);
  setFadeSource(mesh, { slots, radius, tint, level: isImpostorMesh(template) ? undefined : { instances, placement } });
  mesh.name = template.name;
  // A mesh drawn first, such as a depth pre-pass, stays first.
  mesh.renderOrder = template.renderOrder;
  mesh.castShadow = template.castShadow;
  mesh.receiveShadow = template.receiveShadow;
  mesh.layers = layers;
  mesh.raycast = () => {};
  // Three sorts by the geometry's sphere, including for instanced impostors.
  mesh.geometry.boundingSphere = bounds;
  mesh.geometry.boundingBox = box;
  // Three can draw this same mesh into a shadow map between onBeforeRender and the camera's GPU draw, so each render
  // pushes what it bound, null for nothing, and the end of a nested one binds the outer render's draw again.
  type Bound = { args: InstanceSlots["args"] | null; start: number };
  const active: (Bound | null)[] = [];
  const bind = ({ args, start }: Bound) => mesh.geometry.setIndirect(args ?? NOTHING, args ? start : 0);
  const before = mesh.onBeforeRender;
  const after = mesh.onAfterRender;
  // Each camera draws the instances in its own lists. A level compiling to join draws nothing yet: its pipelines do not
  // depend on the indirect draw.
  mesh.onBeforeRender = (renderer, scene, camera, geometry, material, drawn) => {
    before.call(mesh, renderer, scene, camera, geometry, material, drawn);
    const start = offset();
    const bound = start === null ? null : { args: drawFor(renderer, camera), start };
    active.push(bound);
    if (bound) bind(bound);
  };
  mesh.onAfterRender = (renderer, scene, camera, geometry, material, drawn) => {
    after.call(mesh, renderer, scene, camera, geometry, material, drawn);
    active.pop();
    const outer = active.at(-1);
    if (outer) bind(outer);
  };
  return mesh;
}

/**
 * A plain mesh drawing `template`'s geometry, with a geometry of its own, which its draws point at their camera's
 * indirect draws, over the template's buffers.
 */
function plain(template: Mesh, group: number, { instances }: MeshInputs): Mesh {
  const geometry = over(template.geometry);
  // three's NodeMaterial multiplies a draw's colour by its varying instanceColor wherever its object has an
  // instanceColor attribute; placeInstances (see fade.ts) writes it.
  return Object.assign(new Mesh(geometry, groupMaterial(template, group)), { instanceColor: instances.colors });
}

/** An impostor's cards for the instances in a level's list. */
function card(template: ImpostorMesh, placement: Matrix4, { instances, bounds }: MeshInputs): ImpostorMesh {
  const mesh = impostorInstances(template, 0, placement);
  // Indirect draws give the count. Three otherwise keys a card's shader by its count, one per object.
  mesh.count = 1;
  mesh.instanceMatrix = instances.matrices;
  mesh.instanceColor = instances.colors;
  mesh.boundingSphere = bounds;
  return mesh;
}

/** The level material of `mesh`'s material group `group`. */
function groupMaterial(mesh: Mesh, group: number) {
  if (!Array.isArray(mesh.material)) return levelMaterial(mesh.material);
  const index = mesh.geometry.groups[group]?.materialIndex ?? 0;
  const material = mesh.material[index];
  if (!material) throw new Error(`Lod: "${mesh.name}" has no material ${index}`);
  return levelMaterial(material);
}

/**
 * Per geometry a plain level mesh draws the buffers of, its geometries over them that no mesh draws, which the next such
 * mesh takes. three destroys a geometry's buffers once any geometry over them is disposed, and keeps every geometry it
 * drew, with the first mesh that drew it, until it is disposed; so they are disposed only with the geometry.
 */
const spares = new WeakMap<BufferGeometry, BufferGeometry[]>();
/** Each geometry `over` made, to the geometry whose buffers it shares. */
const sharedOf = new WeakMap<BufferGeometry, BufferGeometry>();

/** A geometry over `shared`'s buffers that no mesh draws: a spare, else a new one. */
function over(shared: BufferGeometry): BufferGeometry {
  const spare = sparesOf(shared).pop();
  // The draw its last mesh pointed it at may be another Lod's.
  if (spare) return spare.setIndirect(NOTHING);
  const geometry = new BufferGeometry();
  geometry.index = shared.index;
  for (const [name, attribute] of Object.entries(shared.attributes)) geometry.setAttribute(name, attribute);
  geometry.morphAttributes = shared.morphAttributes;
  sharedOf.set(geometry, shared);
  return geometry;
}

/** The spares over `shared`'s buffers, which are disposed with it. */
function sparesOf(shared: BufferGeometry): BufferGeometry[] {
  const known = spares.get(shared);
  if (known) return known;
  const made: BufferGeometry[] = [];
  spares.set(shared, made);
  const drop = () => {
    shared.removeEventListener("dispose", drop);
    spares.delete(shared);
    for (const geometry of made) geometry.dispose();
  };
  shared.addEventListener("dispose", drop);
  return made;
}
