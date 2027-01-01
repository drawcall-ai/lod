import type { Material, Node, NodeBuilder, NodeMaterial } from "three/webgpu";
import { Fn, positionLocal } from "three/tsl";
import { castPosition, keepsPixel, placeInstances } from "./fade.js";
import { toNodeMaterial } from "../three.js";
import { isNodeOf } from "../tsl.js";
import { sway } from "../wind/sway.js";

// Side tables, as three's Material has no typed place for a package's state (userData is the app's).
/** Copy → the material it copies. */
const originals = new WeakMap<Material, Material>();
/** Original → its copies, by what they draw (see `LevelDraw`). */
const copies = new WeakMap<Material, Map<string, NodeMaterial>>();

/** What a level draws with a copy of a material. */
export interface LevelDraw {
  /** Only instances that are not fading, whole: without a discard, a GPU can skip shading what a solid surface hides. */
  settled: boolean;
  /** In the wind of whatever object draws it (see Wind). */
  swaying: boolean;
}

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
 * draw (see fade.ts) and casts nothing into shadow maps too coarse for it. Made once per original and `LevelDraw`, and
 * shared by every level drawing it: what differs per object is read while it renders. Freed with the original.
 */
export function levelMaterial(material: Material, { settled, swaying }: LevelDraw): NodeMaterial {
  const original = originalOf(material);
  const known = copies.get(original) ?? new Map<string, NodeMaterial>();
  copies.set(original, known);
  const key = `${settled} ${swaying}`;
  const existing = known.get(key);
  if (existing) return existing;
  const copy = toNodeMaterial(original);
  const { maskNode, positionNode, castShadowPositionNode } = copy;
  if (!settled) copy.maskNode = maskNode ? Fn((builder) => slot(maskNode, "bool", builder).and(mask))() : mask;
  const defaults = swaying ? swayingPositions : stillPositions;
  const positions = positionNode ? positionsFor(positionNode, swaying) : defaults;
  copy.positionNode = positions.camera;
  copy.castShadowPositionNode = castShadowPositionNode
    ? Fn((builder) => {
        placeInstances(builder);
        return castPosition(slot(castShadowPositionNode, "vec3", builder));
      })()
    : positions.shadow;
  known.set(key, copy);
  originals.set(copy, original);
  original.addEventListener("dispose", () => copy.dispose());
  return copy;
}

/** The material a copy was made from, or `material` itself. */
export const originalOf = (material: Material): Material => originals.get(material) ?? material;
