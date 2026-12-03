import { BufferAttribute, BufferGeometry, Group, Matrix3, Matrix4, Mesh, Vector3, type InstancedMesh, type Object3D } from "three/webgpu";
import { arrays, containers } from "../codec/mesh.js";
import { detailed } from "../source/detail.js";
import { isInstancedMesh, isLine, isLOD, isMesh, isPoints, isSprite, isStorageInstanced } from "../three.js";

// A simplified copy made storable as a level: instanced meshes merged into meshes, and nodes of a kind the codec stores
// none of, such as lights, made groups.

/**
 * `root` made storable as a level. An InstancedMesh drawn at full detail, itself included, becomes a mesh of one geometry
 * holding every instance; any other, and any node that is no mesh, line, points, sprite, LOD or container (group, scene or
 * plain Object3D), such as a light or a camera, a group of its children, so the level lights nothing. Lines, points,
 * sprites and LODs stay, for the codec to refuse.
 */
export function storable(root: Object3D): Object3D {
  const full = new Set<Object3D>();
  const visit = (node: Object3D): void => {
    full.add(node);
    detailed(node).forEach(visit);
  };
  visit(root);
  const kept = (node: Object3D) => isMesh(node) || isLine(node) || isPoints(node) || isSprite(node) || isLOD(node) || Object.hasOwn(containers, node.type);
  const replaced = new Map<Object3D, Object3D>();
  root.traverse((node) => {
    const instanced = isInstancedMesh(node);
    if (instanced && full.has(node)) replaced.set(node, merged(node));
    else if (instanced || !kept(node)) replaced.set(node, new Group().copy(node, false));
  });
  let result = root;
  for (const [node, replacement] of replaced) {
    if (node.children.length > 0) replacement.add(...node.children);
    const parent = node.parent;
    if (!parent) {
      result = replacement;
      continue;
    }
    // In its place, so the parent draws its children in the same order.
    parent.children[parent.children.indexOf(node)] = replacement;
    replacement.parent = parent;
    node.parent = null;
  }
  return result;
}

/** A mesh of the simplified geometry of `instances` once per instance, placed by its matrix. */
function merged(instances: InstancedMesh): Mesh {
  if (isStorageInstanced(instances.instanceMatrix)) throw new Error(`simplify: cannot read the instances of "${instances.name}", which the GPU holds`);
  if (instances.instanceColor) throw new Error(`simplify: cannot merge the instance colours of "${instances.name}"`);
  const { geometry, count } = instances;
  const vertices = geometry.getAttribute("position").count;
  const out = new BufferGeometry();
  const attributes = Object.entries(geometry.attributes).map(([name, from]) => {
    // Placed attributes take floats; the others keep their encoding.
    const placed = name === "position" || name === "normal" || name === "tangent";
    const length = count * vertices * from.itemSize;
    const to = new BufferAttribute(placed ? new Float32Array(length) : sized(from.array, length), from.itemSize, !placed && from.normalized);
    out.setAttribute(name, to);
    return { name, from, to };
  });
  const matrix = new Matrix4();
  const normalMatrix = new Matrix3();
  const v = new Vector3();
  for (let i = 0; i < count; i++) {
    instances.getMatrixAt(i, matrix);
    normalMatrix.getNormalMatrix(matrix);
    for (const { name, from, to } of attributes) {
      for (let j = 0; j < vertices; j++) {
        const k = i * vertices + j;
        for (let c = 0; c < from.itemSize; c++) to.setComponent(k, c, from.getComponent(j, c));
        if (name === "position") v.fromBufferAttribute(from, j).applyMatrix4(matrix);
        else if (name === "normal") v.fromBufferAttribute(from, j).applyMatrix3(normalMatrix).normalize();
        else if (name === "tangent") v.fromBufferAttribute(from, j).transformDirection(matrix);
        else continue;
        to.setXYZ(k, v.x, v.y, v.z);
      }
    }
  }
  const index = geometry.index;
  if (!index) throw new Error(`simplify: expected the simplified geometry of "${instances.name}" to be indexed`);
  const corners = index.count;
  const groups = geometry.groups.length > 0 ? geometry.groups : [{ start: 0, count: corners, materialIndex: 0 }];
  const indices = new Uint32Array(count * groups.reduce((n, g) => n + Math.min(g.count, corners - g.start), 0));
  let offset = 0;
  // A group of each material holding every instance, so the mesh draws once per material.
  for (const group of groups) {
    const start = offset;
    const end = Math.min(group.start + group.count, corners);
    for (let i = 0; i < count; i++) for (let j = group.start; j < end; j++) indices[offset++] = index.getX(j) + i * vertices;
    if (geometry.groups.length > 0) out.addGroup(start, offset - start, group.materialIndex);
  }
  out.setIndex(new BufferAttribute(indices, 1));
  out.computeBoundingBox();
  out.computeBoundingSphere();
  const mesh = new Mesh().copy(instances, false);
  mesh.geometry = out;
  return mesh;
}

/** A zeroed array of `length` elements of the type of `like`. */
function sized(like: ArrayLike<number>, length: number) {
  const Typed = arrays[like.constructor.name];
  if (!Typed) throw new Error(`simplify: cannot merge an attribute of ${like.constructor.name}`);
  return new Typed(length);
}
