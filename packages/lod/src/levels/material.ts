import type { Material, Node, NodeBuilder, NodeMaterial } from "three/webgpu";
import { Fn, positionLocal } from "three/tsl";
import { castPosition, keepsPixel, placeInstances } from "./fade.js";
import { toNodeMaterial } from "../three.js";
import { isNodeOf } from "../tsl.js";
import { sway } from "../wind/sway.js";

// Side tables, as three's Material has no typed place for a package's state (userData is the app's).
/** Copy → the material it copies. */
const originals = new WeakMap<Material, Material>();
/** Original → its copies: a level's, still and swaying. */
const copies = new WeakMap<Material, { level?: NodeMaterial; swayingLevel?: NodeMaterial }>();

/** A slot the original set, as the type it builds to. */
function slot<T extends "bool" | "vec3">(node: Node, type: T, builder: NodeBuilder): Node<T> {
  if (!isNodeOf(node, type, builder)) throw new Error(`@drawcall/lod: a material's ${type} slot builds to ${node.getNodeType(builder)}`);
  return node;
}

const mask = keepsPixel();

function positionsFor(positionNode: Node | null, swaying: boolean) {
  const position = (builder: NodeBuilder) => {
    placeInstances(builder);
    const own = positionNode ? slot(positionNode, "vec3", builder) : positionLocal;
    return swaying ? sway(own) : own;
  };
  return { camera: Fn(position)(), shadow: Fn((builder) => castPosition(position(builder)))() };
}

const stillPositions = positionsFor(null, false);
const swayingPositions = positionsFor(null, true);

/**
 * The copy of `material` (or of the material it copies) a level of a Lod draws with: it keeps only the pixels of its
 * draw (see fade.ts), casts nothing into shadow maps too coarse for it and, `swaying`, sways in the
 * wind of whatever object draws it (see Wind). Made once per original, still and swaying, and shared by every level
 * drawing it: what differs per object is read while it renders. Freed with the original.
 */
export function levelMaterial(material: Material, swaying = false): NodeMaterial {
  return copyOf(material, swaying ? "swayingLevel" : "level", (copy) => {
    const { maskNode, positionNode, castShadowPositionNode } = copy;
    copy.maskNode = maskNode ? Fn((builder) => slot(maskNode, "bool", builder).and(mask))() : mask;
    const defaults = swaying ? swayingPositions : stillPositions;
    const positions = positionNode ? positionsFor(positionNode, swaying) : defaults;
    copy.positionNode = positions.camera;
    copy.castShadowPositionNode = castShadowPositionNode
      ? Fn((builder) => {
          placeInstances(builder);
          return castPosition(slot(castShadowPositionNode, "vec3", builder));
        })()
      : positions.shadow;
  });
}

/** The `kind` copy of `material`'s original, made by `setup` on first use. */
function copyOf(material: Material, kind: "level" | "swayingLevel", setup: (copy: NodeMaterial) => void): NodeMaterial {
  const original = originalOf(material);
  let known = copies.get(original);
  if (!known) copies.set(original, (known = {}));
  const existing = known[kind];
  if (existing) return existing;
  const copy = toNodeMaterial(original);
  setup(copy);
  known[kind] = copy;
  originals.set(copy, original);
  original.addEventListener("dispose", () => copy.dispose());
  return copy;
}

/** The material a copy was made from, or `material` itself. */
export const originalOf = (material: Material): Material => originals.get(material) ?? material;
