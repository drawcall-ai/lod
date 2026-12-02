import {
  MeshBasicMaterial,
  MeshBasicNodeMaterial,
  MeshLambertMaterial,
  MeshLambertNodeMaterial,
  MeshPhongMaterial,
  MeshPhongNodeMaterial,
  MeshPhysicalMaterial,
  MeshPhysicalNodeMaterial,
  MeshStandardMaterial,
  MeshStandardNodeMaterial,
  type Material,
  type Texture,
} from "three/webgpu";
import { InteriorMappingMaterial } from "../baked/interior/material.js";
import { Foliage, foliage } from "../foliage.js";
import { isNode, isTexture } from "../three.js";
import { fail, integer, list, record, refuse, string } from "./fields.js";
import { readRooms, writeRooms } from "./rooms.js";

// A mesh file's materials: each as its class and the values it sets, its maps by index (see maps.ts), and a baked
// interior's rooms.

/**
 * The materials a mesh file stores, by name: three's lit and unlit mesh materials, plain or as node materials, as a
 * source's loader makes them, a baked level's, and foliage.
 */
const CLASSES: Record<string, new () => Material> = {
  MeshBasicMaterial,
  MeshLambertMaterial,
  MeshPhongMaterial,
  MeshStandardMaterial,
  MeshPhysicalMaterial,
  MeshBasicNodeMaterial,
  MeshLambertNodeMaterial,
  MeshPhongNodeMaterial,
  MeshStandardNodeMaterial,
  MeshPhysicalNodeMaterial,
  InteriorMappingMaterial,
  Foliage,
};

/** What identifies a material rather than how it draws. */
const SKIPPED = new Set(["uuid", "id", "version"]);

/** What a class makes for itself from values stored: an interior's rooms, stored apart, and foliage's nodes (see `foliage`). */
const MADE: Record<string, Set<string>> = {
  InteriorMappingMaterial: new Set(["rooms", "bounds"]),
  Foliage: new Set(["colorNode", "opacityNode"]),
};

/**
 * `material` as metadata, its maps by their index in `maps`, which it adds them to, and an interior's room textures
 * added to `files`. Every value it sets that a fresh material of its class does not is kept: numbers, strings and
 * booleans, colours and vectors, and its user data as JSON; its nodes are left out if `dropNodes`. A material of another
 * class, or setting anything else, such as a node or a shader hook, fails with what it is.
 */
export function writeMaterial(material: Material, maps: Texture[], files: Uint8Array[], dropNodes: boolean) {
  const found = Object.entries(CLASSES).find(([, Class]) => Object.getPrototypeOf(material) === Class.prototype);
  if (!found) refuse(`"${material.name}", a ${material.type} of a class of its own; a stored level draws three's mesh materials`);
  const [type, Class] = found;
  const fresh = new Class();
  const values: Record<string, unknown> = {};
  const textures: Record<string, number> = {};
  for (const own of Object.keys(material)) {
    // three keeps some values behind accessors, such as alphaTest's in _alphaTest; other "_" keys are its own state.
    const key = own.startsWith("_") && accessor(material, own.slice(1)) ? own.slice(1) : own;
    if (key.startsWith("_") || SKIPPED.has(key) || MADE[type]?.has(key)) continue;
    if (!(key in fresh)) refuse(`"${material.name}"'s ${key}, which its class does not have`);
    const value: unknown = Reflect.get(material, key);
    if (isTexture(value)) {
      if (!maps.includes(value)) maps.push(value);
      textures[key] = maps.indexOf(value);
      continue;
    }
    if (isNode(value)) {
      if (dropNodes) continue;
      refuse(`"${material.name}"'s node ${key}; store it without its nodes with dropNodes, and add them back in onLevel`);
    }
    const initial: unknown = Reflect.get(fresh, key);
    if (same(value, initial)) continue;
    values[key] = plain(value, key, material);
  }
  const rooms = material instanceof InteriorMappingMaterial ? writeRooms(material.rooms ?? refuse("an interior material without rooms"), files) : null;
  return { type, values, maps: textures, rooms };
}

/** The material `writeMaterial` wrote as `value`, drawing with `maps`. */
export function readMaterial(value: unknown, maps: readonly Texture[], files: readonly Uint8Array[]): Material {
  const meta = record(value);
  const Class = CLASSES[string(meta.type)] ?? fail("unknown material class");
  const material = new Class();
  for (const [key, stored] of Object.entries(record(meta.values))) {
    if (!(key in material)) fail(`unknown material value ${key}`);
    const initial: unknown = Reflect.get(material, key);
    if (hasFromArray(initial)) initial.fromArray(list(stored));
    else if (initial !== null && typeof initial !== "object" && typeof stored !== typeof initial) fail(`invalid material value ${key}`);
    else Reflect.set(material, key, stored);
  }
  for (const [key, index] of Object.entries(record(meta.maps))) {
    if (!(key in material)) fail(`unknown material map ${key}`);
    Reflect.set(material, key, maps[integer(index)] ?? fail("missing map"));
  }
  if (material instanceof InteriorMappingMaterial) material.furnish(readRooms(meta.rooms, files));
  if (material instanceof Foliage) foliage(material, { translucency: material.translucency, tint: material.tint });
  return material;
}

/** Whether `object` or its prototypes define `key` with a getter. */
function accessor(object: object, key: string): boolean {
  for (let prototype = Object.getPrototypeOf(object); prototype; prototype = Object.getPrototypeOf(prototype))
    if (Object.getOwnPropertyDescriptor(prototype, key)?.get) return true;
  return false;
}

function same(value: unknown, initial: unknown): boolean {
  if (value === initial) return true;
  if (hasEquals(value)) return value.equals(initial);
  return typeof value === "object" && JSON.stringify(value) === JSON.stringify(initial);
}

/** `value`, the material's `key`, as it is stored. */
function plain(value: unknown, key: string, material: Material): unknown {
  if (hasFromArray(value) && "toArray" in value && typeof value.toArray === "function") return value.toArray();
  return isJSON(value) ? value : refuse(`"${material.name}"'s ${key}, which JSON does not hold`);
}

/** Whether JSON holds `value` as it is. */
function isJSON(value: unknown): boolean {
  if (value === null || typeof value === "string" || typeof value === "boolean") return true;
  if (typeof value === "number") return Number.isFinite(value);
  if (Array.isArray(value)) return value.every(isJSON);
  return typeof value === "object" && Object.getPrototypeOf(value) === Object.prototype && Object.values(value).every(isJSON);
}

interface ArrayValue {
  fromArray(values: unknown[]): unknown;
}
const hasFromArray = (value: unknown): value is ArrayValue =>
  typeof value === "object" && value !== null && "fromArray" in value && typeof value.fromArray === "function";
const hasEquals = (value: unknown): value is { equals(other: unknown): boolean } =>
  typeof value === "object" && value !== null && "equals" in value && typeof value.equals === "function";
