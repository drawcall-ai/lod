import { Box3, Color, Matrix4, Mesh, MeshStandardNodeMaterial, Sphere, StorageBufferAttribute, type Object3D, type Renderer, type Texture } from "three/webgpu";
import { uniform, normalMap, storage, texture, uv } from "three/tsl";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { at } from "../at.js";
import { isBaked } from "../baked/material.js";
import { boundingRadius, boxCentre, boxExtent } from "../impostor/impostor.js";
import { ImpostorMesh } from "../impostor/mesh/index.js";
import { ImpostorMaterial } from "../impostor/mesh/material.js";
import { setFadeSource, textureLayer, type DrawnInstances } from "../levels/fade.js";
import { levelMaterial, originalOf } from "../levels/material.js";
import { deviceOf } from "../levels/renderer.js";
import { isImpostorMesh, isStandardNode } from "../three.js";
import { arraysOf } from "./arrays.js";
import type { Batch } from "./batch.js";
import type { MeshInputs, Part } from "./meshes.js";
import { pack } from "./pack.js";

export interface Member {
  mesh: Mesh;
  inputs: MeshInputs;
  offset: () => number | null;
  capacity: number;
  maps: readonly Texture[];
  placement: Matrix4;
  asset: string;
  matches: () => boolean;
}

const white = new Color(1, 1, 1);
const black = new Color(0, 0, 0);

/** Only generated materials whose shader we own. All layers share a sampler and a mip layout. */
function describe(mesh: Mesh) {
  const m = mesh.material;
  if (Array.isArray(m) || !isStandardNode(m) || !mesh.geometry.index) return;
  const { version, side, alphaTest, emissiveIntensity, map, normalMap, aoMap, emissiveMap } = m;
  const scale = m.normalScale.clone();
  const bias = isImpostorMesh(mesh) ? mesh.material.mipBias.value : null;
  const matches = () =>
    mesh.material === m &&
    m.version === version &&
    m.visible &&
    !m.transparent &&
    m.opacity === 1 &&
    m.side === side &&
    m.alphaTest === alphaTest &&
    m.color.equals(white) &&
    m.emissive.equals(emissiveMap ? white : black) &&
    m.emissiveIntensity === emissiveIntensity &&
    !m.envMap &&
    m.envMapIntensity === 1 &&
    m.aoMapIntensity === 1 &&
    m.normalScale.equals(scale) &&
    m.map === map &&
    m.normalMap === normalMap &&
    m.aoMap === aoMap &&
    m.emissiveMap === emissiveMap &&
    m.roughness === 1 &&
    m.metalness === 1 &&
    (!isImpostorMesh(mesh) || (!mesh.material.deformNode && !mesh.material.directTerm && mesh.material.mipBias.value === bias));
  if (!matches()) return;
  if (isImpostorMesh(mesh)) {
    const { impostor, material } = mesh;
    return {
      matches,
      asset: material.uuid,
      maps: material.textures,
      key: ["card", impostor.layout, impostor.frames, impostor.maps, impostor.foliage, impostor.specular, material.shading, material.mipBias.value],
    };
  }
  const original = originalOf(m);
  if (!isBaked(original) || levelMaterial(original) !== m || !m.map || !m.normalMap || !m.aoMap) return;
  const { geometry } = mesh;
  if (geometry.drawRange.start || geometry.drawRange.count < (geometry.index?.count ?? 0)) return;
  const attributes = Object.entries(geometry.attributes)
    .map(([name, a]) => [name, a.array.constructor.name, a.itemSize, a.normalized])
    .sort();
  return {
    matches,
    asset: m.uuid,
    maps: [m.map, m.normalMap, m.aoMap, ...(m.emissiveMap ? [m.emissiveMap] : [])],
    key: ["baked", attributes, m.normalScale, m.emissiveIntensity, m.alphaTest, m.side],
  };
}

const siblings = new WeakMap<Object3D, Map<string, Group>>();
const registered = new WeakMap<Mesh, { group: Group; member: Member; remove: () => void }>();

/** Register once when a level and its Lod are attached. A changed set gets fresh arrays on its next draw. */
export function register(mesh: Mesh, inputs: MeshInputs, offset: Member["offset"], { placement, template }: Part) {
  const parent = mesh.parent?.parent;
  if (!parent || registered.has(mesh)) return;
  const description = describe(mesh);
  if (!description) return;
  const { maps, key } = description;
  const layout = maps.map((t) => [
    [t.width, t.height, t.format, t.type, t.colorSpace, t.mipmaps.length, t.generateMipmaps],
    [t.wrapS, t.wrapT, t.minFilter, t.magFilter, t.anisotropy],
  ]);
  const name = JSON.stringify([key, layout, placement.elements, mesh.layers.mask, mesh.renderOrder, mesh.receiveShadow]);
  const groups = siblings.get(parent) ?? new Map<string, Group>();
  siblings.set(parent, groups);
  const group = groups.get(name) ?? new Group();
  groups.set(name, group);
  const { renderOrder, receiveShadow } = mesh;
  const mask = mesh.layers.mask;
  const matches = () => mesh.renderOrder === renderOrder && mesh.receiveShadow === receiveShadow && mesh.layers.mask === mask && description.matches();
  const asset = isImpostorMesh(mesh) ? description.asset : template.geometry.uuid + description.asset;
  const member = { mesh, inputs, offset, placement, maps, asset, capacity: inputs.instances.matrices.count, matches };
  group.members.add(member);
  registered.set(mesh, {
    group,
    member,
    remove() {
      group.members.delete(member);
      if (!group.members.size) groups.delete(name);
      // A sibling may have projected this draw before a later Lod unloaded a level.
      if (group.draw) queueMicrotask(group.draw.dispose);
      group.draw = undefined;
    },
  });
}

export function leave(mesh: Mesh) {
  registered.get(mesh)?.remove();
  registered.delete(mesh);
}

export type GroupDraw = ReturnType<typeof makeDraw>;
export class Group {
  readonly members = new Set<Member>();
  draw?: GroupDraw;

  forRenderer(renderer: Renderer, example: Member) {
    if (this.draw?.passes.size === this.members.size) return this.draw;

    // Clones share both their texture layer and their indexed draw.
    const assets = new Map<string, Member[]>();
    let capacity = 0;
    for (const member of this.members) {
      if (!member.capacity) return;
      const copies = assets.get(member.asset) ?? [];
      copies.push(member);
      assets.set(member.asset, copies);
      capacity += member.capacity;
    }
    const { limits } = deviceOf(renderer);
    if (capacity * 64 > limits.maxStorageBufferBindingSize || assets.size > limits.maxTextureArrayLayers) return;
    this.draw?.dispose();
    return (this.draw = makeDraw(renderer, [...assets.values()], example));
  }
}

/** Add the shared mesh once, when Three is about to project its first visible owner. */
export function project(mesh: Mesh, batch: Batch) {
  const entry = registered.get(mesh);
  if (!entry || entry.group.members.size < 2 || !mesh.parent || mesh.matrixWorld.determinant() < 0) return;
  const { group, member } = entry;
  if (!member.matches() || member.inputs.instances.matrices.count !== member.capacity) return;
  let active = batch.groups.get(group);
  if (!active) {
    const draw = group.forRenderer(batch.renderer, member);
    if (!draw) return;
    active = { draw, visible: new Set() };
    batch.groups.set(group, active);
    draw.proxy.onBeforeRender = (renderer, _, camera) => void member.inputs.drawFor(renderer, camera);
    mesh.parent.add(draw.proxy);
  }
  // Levels joining later during projection enter the group next frame.
  if (!active.draw.passes.has(member)) return;
  active.visible.add(member);
  mesh.visible = false;
}

function makeDraw(renderer: Renderer, assets: Member[][], { mesh, placement }: Member) {
  const members = assets.map((copies) => at(copies, 0));
  const cards = isImpostorMesh(mesh);
  const buffers = pack(assets, cards);
  const arrays = arraysOf(
    renderer,
    members.map((m) => m.maps),
  );
  const { instances, args, offsets } = buffers;
  const { proxy, release } = cards ? cardGroup(mesh, members, arrays, instances) : bakedGroup(mesh, members, arrays, instances);
  proxy.geometry.setIndirect(args, offsets);
  proxy.geometry.boundingBox = new Box3();
  proxy.geometry.boundingSphere = new Sphere();
  proxy.matrixWorldAutoUpdate = false;
  proxy.frustumCulled = false;
  proxy.layers.mask = mesh.layers.mask;
  proxy.receiveShadow = mesh.receiveShadow;
  proxy.renderOrder = mesh.renderOrder;
  proxy.raycast = () => {};
  setFadeSource(proxy, { slots: null, grouped: true, radius: 0, tint: new Color(1, 1, 1), level: { instances, placement } });
  return {
    proxy,
    passes: buffers.passes,
    prepare: buffers.prepare,
    submitted: buffers.submitted,
    dispose() {
      proxy.removeFromParent();
      buffers.dispose();
      release();
    },
  };
}

function cardGroup(mesh: ImpostorMesh, members: Member[], textures: Texture[], instances: DrawnInstances) {
  const data = new StorageBufferAttribute(
    new Float32Array(
      members.flatMap(({ mesh }) => {
        if (!isImpostorMesh(mesh)) throw new Error("Lod: expected an impostor");
        const { box, halfSize } = mesh.impostor;
        return [...boxCentre(box), halfSize, ...boxExtent(box), boundingRadius(box)];
      }),
    ),
    4,
  );
  const table = storage(data, "vec4", 0).toReadOnly();
  const centre = table.element(textureLayer.mul(2));
  const extent = table.element(textureLayer.mul(2).add(1));
  const material = new ImpostorMaterial(mesh.impostor, mesh.material.shading, {
    textures,
    layer: textureLayer,
    centre: centre.xyz,
    extent: extent.xyz,
    halfSize: centre.w,
    radius: extent.w,
  });
  material.mipBias.value = mesh.material.mipBias.value;
  const proxy = new ImpostorMesh(mesh.impostor, 0, mesh.options, material);
  proxy.placement.copy(mesh.placement);
  proxy.count = 1;
  proxy.instanceMatrix = instances.matrices;
  proxy.instanceColor = instances.colors;
  return {
    proxy,
    release() {
      data.dispose();
      proxy.dispose();
    },
  };
}

function bakedGroup(mesh: Mesh, members: Member[], maps: Texture[], instances: DrawnInstances) {
  const m = mesh.material;
  if (Array.isArray(m) || !isStandardNode(m)) throw new Error("Lod: expected a baked material");
  const read = (i: number) => texture(at(maps, i), uv()).depth(textureLayer);
  const material = new MeshStandardNodeMaterial({ side: m.side, alphaTest: m.alphaTest });
  material.colorNode = read(0);
  material.normalNode = normalMap(read(1).xyz, uniform(m.normalScale));
  const orm = read(2);
  material.aoNode = orm.r;
  material.roughnessNode = orm.g;
  material.metalnessNode = orm.b;
  if (maps[3]) material.emissiveNode = read(3).rgb.mul(m.emissiveIntensity);
  const geometry = mergeGeometries(members.map(({ mesh }) => mesh.geometry));
  const proxy = Object.assign(new Mesh(geometry, levelMaterial(material)), { instanceColor: instances.colors });
  return {
    proxy,
    release() {
      proxy.dispose();
      geometry.dispose();
      instances.matrices.dispose();
      instances.colors.dispose();
      material.dispose();
      for (const map of maps) map.dispose();
    },
  };
}
