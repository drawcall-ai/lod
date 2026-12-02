import type { Material, Object3D, Texture } from "three/webgpu";
import { isMesh, isNode, isTexture } from "./three.js";

// Where the materials of a tree's meshes bind textures.

/** Where a material binds a texture: `holder[key]`, a material's property, a node's value or an entry of what they hold. */
export interface TextureSlot {
  holder: object;
  key: string;
  texture: Texture;
}

/**
 * Every slot of a texture the materials of `object`'s meshes bind: their properties, the values of their nodes and of
 * the nodes' children, and the entries of the plain objects and arrays a material keeps for nodes it makes while it
 * builds (an impostor's atlases, a baked mesh's rooms). A texture bound in several slots is in each.
 */
export function textureSlots(object: Object3D): TextureSlot[] {
  const slots: TextureSlot[] = [];
  const visited = new Set<unknown>();
  const entry = (holder: object, key: string, value: unknown) => {
    if (isTexture(value)) slots.push({ holder, key, texture: value });
    else visit(value);
  };
  const visit = (value: unknown) => {
    if (typeof value !== "object" || value === null || visited.has(value)) return;
    visited.add(value);
    if (isNode(value)) {
      entry(value, "value", Reflect.get(value, "value"));
      for (const child of value.getChildren()) visit(child);
    } else if (Array.isArray(value)) value.forEach((item, i) => entry(value, String(i), item));
    else if ([Object.prototype, null].includes(Object.getPrototypeOf(value)))
      for (const [key, item] of Object.entries(value)) if (key !== "userData") entry(value, key, item);
  };
  object.traverse((node) => {
    if (!isMesh(node)) return;
    // userData is the application's, not what a material binds.
    for (const material of [node.material].flat()) for (const [key, value] of Object.entries(material)) if (key !== "userData") entry(material, key, value);
  });
  return slots;
}

/** `texture`'s image size. */
export function sizeOf(texture: Texture): { width: number; height: number } {
  const image: unknown = texture.image;
  // An ImageBitmap's sizes are accessors, not fields of its own.
  const [width, height]: unknown[] = typeof image === "object" && image !== null ? [Reflect.get(image, "width"), Reflect.get(image, "height")] : [];
  if (typeof width !== "number" || typeof height !== "number" || !(width > 0 && height > 0))
    throw new Error(`@drawcall/lod: the map "${texture.name}" has no image to store`);
  return { width, height };
}

/** The textures `material` holds as properties, its maps. */
export const materialMaps = (material: Material): Set<Texture> =>
  new Set(Object.entries(material).flatMap(([key, value]) => (key !== "userData" && isTexture(value) ? [value] : [])));

/** The maps of the materials of `object`'s meshes. */
export function mapsOf(object: Object3D): Set<Texture> {
  const maps = new Set<Texture>();
  object.traverse((node) => {
    if (isMesh(node)) for (const material of [node.material].flat()) for (const map of materialMaps(material)) maps.add(map);
  });
  return maps;
}
