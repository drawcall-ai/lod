import {
  type Box3,
  BufferGeometry,
  type Camera,
  IndirectStorageBufferAttribute,
  type Layers,
  Matrix4,
  Mesh,
  ObjectSpaceNormalMap,
  type Material,
  type Object3D,
  type Sphere,
} from "three/webgpu";
import { setFadeSource, type DrawnInstances, type InstanceSlots } from "../levels/fade.js";
import { levelMaterial } from "../levels/material.js";
import { ImpostorMesh } from "../impostor/mesh/index.js";
import { isImpostorMesh, isInstancedMesh, isLOD, isLine, isMesh, isNode, isPoints, isSprite, rejectSkinned } from "../three.js";
import { impostorSway, setSway, type Sway } from "../wind/sway.js";
import { DRAW_BYTES, DRAW_WORDS, type DrawRange } from "./draws.js";
import type { IndirectDraw } from "./sort.js";

// The meshes that draw a Lod's level: one plain three Mesh per mesh and material group of its object, or an
// ImpostorMesh for an impostor. Each has two indirect draws: of its level's settled instances for a camera, and of its
// fading ones. A plain mesh draws them as two geometry groups, both of its whole geometry, so that the settled instances'
// material discards nothing for a fade; the other group is left out where no instance can fade. An impostor always
// discards: its one material draws both.

/** One indirect draw of nothing: what a level mesh draws before its Lod's first sort for a camera. */
const NOTHING = new IndirectStorageBufferAttribute(new Uint32Array(DRAW_WORDS), 1);

const SETTLED = { start: 0, count: Infinity, materialIndex: 0 };
const FADING = { start: 0, count: Infinity, materialIndex: 1 };
const SETTLED_ONLY = [SETTLED];
const SETTLED_AND_FADING = [SETTLED, FADING];

/** How much later than the next finer level's a level's meshes draw: too little to reorder an app's own render orders. */
const LEVEL_ORDER = 1e-6;

/** A mesh of a level's object and one of its material groups, with where it sits in the instance's space. */
export interface Part {
  template: Mesh;
  placement: Matrix4;
  group: number;
  level: number;
  range: { count: number; start: number; indexed: boolean };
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
  /** How they sway, if they do. */
  readonly sway: Sway | null;
  /** The Lod's layers, which its meshes are on. */
  readonly layers: Layers;
  /** The Lod's world matrix, which is its meshes' too. */
  readonly matrixWorld: Matrix4;
  /**
   * Where `camera`'s indirect draws lie as `renderer` draws a mesh for it, its lists sorted: the camera's due sort runs
   * now; null before the Lod's first sort for it. Never throws: three is rendering.
   */
  readonly drawFor: (renderer: unknown, camera: Camera) => DrawRange | null;
}

/** `object`'s meshes and material groups, each with where it sits in the instance's space, for level `level`. */
export function partsOf(object: Object3D, level: number): Part[] {
  rejectSkinned(object, "Lod");
  object.updateWorldMatrix(true, true);
  const outside = object.parent ? object.parent.matrixWorld.clone().invert() : new Matrix4();
  const found: Part[] = [];
  object.traverse((node) => {
    if (isLOD(node)) throw new Error(`Lod: levels cannot contain a LOD ("${node.name}")`);
    if (isInstancedMesh(node)) throw new Error(`Lod: levels cannot contain an InstancedMesh ("${node.name}")`);
    if (isLine(node) || isPoints(node) || isSprite(node)) throw new Error(`Lod: levels draw meshes, not the line, points or sprite "${node.name}"`);
    if (!isMesh(node)) return;
    const placement = outside.clone().multiply(node.matrixWorld);
    ranges(node).forEach((range, group) => found.push({ template: node, placement, group, level, range }));
  });
  return found;
}

/** The index (or vertex) ranges `mesh` draws, clipped to its draw range, in group order, empty draws included. */
function ranges(mesh: Mesh): Array<Part["range"]> {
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
  readonly parts: readonly Part[];
  readonly meshes: Mesh[];
  /** The meshes' indirect draws, in order: each one's of settled instances, then each one's of fading ones. */
  readonly draws: IndirectDraw[];
  /** Draw from the camera's draw `first` on, where its Lod laid `draws` (see `InstanceSlots.draws`). */
  drawFrom(first: number): void;
}

/** The meshes drawing `parts`, a level's. */
export function levelMeshes(parts: readonly Part[], inputs: MeshInputs): LevelMeshes {
  let first: number | null = null;
  const meshes = parts.map((part, i) => levelMesh(part, () => (first === null ? null : [first + i, first + parts.length + i]), inputs));
  return {
    parts,
    meshes,
    draws: [0, 1].flatMap((fading) => parts.map(({ level, range }) => ({ list: level * 2 + fading, ...range }))),
    drawFrom: (start) => void (first = start),
  };
}

/** Show `mesh`, a level mesh, or hide it, `fading` telling whether instances of it can fade. */
export function showMesh(mesh: Mesh, shown: boolean, fading: boolean): void {
  mesh.visible = shown;
  mesh.geometry.groups = fading ? SETTLED_AND_FADING : SETTLED_ONLY;
}

/**
 * Release `mesh`, a mesh of a Lod's own, which may never have been added, and what three keeps to draw it. A plain level
 * mesh's geometry becomes a spare: disposing it would destroy buffers other meshes draw.
 */
export function freeMesh(mesh: Mesh): void {
  if (isImpostorMesh(mesh)) mesh.material.release();
  // A geometry of its own, or one over buffers already disposed, goes now.
  const shared = sharedOf.get(mesh.geometry);
  const pool = shared && spares.get(shared);
  if (pool) pool.push(mesh.geometry);
  else mesh.geometry.dispose();
  // What Object3D's dispose fires: three frees a mesh's render objects, and their bindings, only once it hears it.
  mesh.dispatchEvent({ type: "dispose" });
}

/** Point every mesh of `meshes` at `instances`, which changed: the attributes were replaced. */
export function drawInstances(meshes: readonly Mesh[], instances: DrawnInstances): void {
  for (const mesh of meshes) if (!isImpostorMesh(mesh)) Object.assign(mesh, { instanceColor: instances.colors });
}

/**
 * Material group `group` of `template` drawn for every instance in its level's lists, on the Lod's layers, with the draws
 * `own()` of a camera's, once it has them: of settled and of fading instances. Only the Lod's raycast hits its instances.
 */
function levelMesh({ template, placement, group, level }: Part, own: () => readonly number[] | null, inputs: MeshInputs): Mesh {
  const { instances, bounds, box, slots, radius, layers, matrixWorld, sway, drawFor } = inputs;
  // Both are placed in the instance's space in the shader: an impostor's card, and any other mesh's geometry as it is.
  const mesh = isImpostorMesh(template)
    ? new ImpostorMesh(template.impostor, template.options, template.material)
    : plain(template, materialOf(template, group), inputs);
  setFadeSource(mesh, { slots, radius, instances, placement });
  if (sway) setSway(mesh, sway);
  // Its still copies share the material, and keep the shader they have: a new version would build it anew for each.
  if (sway && isImpostorMesh(mesh)) mesh.material.deformNode = impostorSway;
  mesh.name = template.name;
  // Near levels hide far ones, and what is hidden is cheapest drawn last. A mesh drawn first, such as a depth pre-pass,
  // stays first, and blended ones keep three's order, back to front.
  mesh.renderOrder = template.renderOrder + (drawsBlended(materialOf(template, group)) ? 0 : level * LEVEL_ORDER);
  mesh.castShadow = template.castShadow;
  mesh.receiveShadow = template.receiveShadow;
  mesh.layers = layers;
  // It stands where its Lod does: sharing the matrix spares three working it out for every mesh of every level.
  mesh.matrixWorld = matrixWorld;
  mesh.matrixAutoUpdate = mesh.matrixWorldAutoUpdate = false;
  mesh.raycast = () => {};
  // Three sorts by the geometry's sphere, including for instanced impostors.
  mesh.geometry.boundingSphere = bounds;
  mesh.geometry.boundingBox = box;
  // Three can draw this same mesh into a shadow map between onBeforeRender and the camera's GPU draw, so each render
  // pushes what it bound, and the end of a nested one binds the outer render's draw again.
  type Bound = { args: DrawRange["args"]; offsets: number[] };
  const active: Bound[] = [];
  const bind = ({ args, offsets }: Bound) => mesh.geometry.setIndirect(args, offsets);
  const before = mesh.onBeforeRender;
  const after = mesh.onAfterRender;
  // Each camera draws the instances in its own lists. A level being warmed draws nothing yet: its pipelines do not depend
  // on the indirect draw.
  mesh.onBeforeRender = (renderer, scene, camera, geometry, material, drawn) => {
    before.call(mesh, renderer, scene, camera, geometry, material, drawn);
    const draws = own();
    const range = draws && drawFor(renderer, camera);
    // three names the geometry group it draws of a mesh with several materials.
    const named = draws?.filter((_, fading) => !drawn || Object.is(drawn, SETTLED_AND_FADING[fading]));
    const bound = range && named ? { args: range.args, offsets: named.map((draw) => (range.first + draw) * DRAW_BYTES) } : { args: NOTHING, offsets: [0] };
    active.push(bound);
    bind(bound);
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
 * A plain mesh drawing `template`'s geometry with the level's copies of `material`, with a geometry of its own, which its
 * draws point at their camera's indirect draws, over the template's buffers.
 */
function plain(template: Mesh, material: Material, { instances, sway }: MeshInputs): Mesh {
  const swaying = sway !== null;
  if (swaying && "normalMap" in material && material.normalMap && "normalMapType" in material && material.normalMapType === ObjectSpaceNormalMap)
    throw new Error("Wind: use tangent-space normal maps");
  const geometry = over(template.geometry);
  geometry.groups = SETTLED_AND_FADING;
  const materials = [levelMaterial(material, { settled: true, swaying }), levelMaterial(material, { settled: false, swaying })];
  // three's NodeMaterial multiplies a draw's colour by its varying instanceColor wherever its object has an
  // instanceColor attribute; placeInstances (see fade.ts) writes it.
  return Object.assign(new Mesh(geometry, materials), { instanceColor: instances.colors });
}

/** Whether three r187 draws `material` among the transparent objects, back to front (see its RenderList). */
function drawsBlended(material: Material): boolean {
  if (material.transparent || ("transmission" in material && Number(material.transmission) > 0)) return true;
  return ["transmissionNode", "backdropNode"].some((key) => isNode(Reflect.get(material, key)));
}

/** The material of `mesh`'s material group `group`. */
function materialOf(mesh: Mesh, group: number): Material {
  if (!Array.isArray(mesh.material)) return mesh.material;
  const index = mesh.geometry.groups[group]?.materialIndex ?? 0;
  const material = mesh.material[index];
  if (!material) throw new Error(`Lod: "${mesh.name}" has no material ${index}`);
  return material;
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
