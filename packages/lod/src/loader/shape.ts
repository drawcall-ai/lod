import { Box3, Matrix4, Vector3, type Object3D } from "three/webgpu";
import { boundingBox } from "../source/detail.js";

/**
 * The source's full-detail bounds in its own space and its placement. Every drawable level declares these bounds,
 * so a ladder is described before its finer levels are built; each derived level must fit inside them.
 */
export interface Shape {
  box: Box3;
  matrix: Matrix4;
  /** Screen heights inferred from baked impostors, in request order. */
  texels?: number[];
}

export function shapeOf(source: Object3D): Shape {
  if (source.matrixAutoUpdate) source.updateMatrix();
  const box = boundingBox(source);
  if (box.isEmpty()) throw new Error("CachedLodLoader: the source has no visible geometry to measure");
  return { box, matrix: source.matrix.clone() };
}

/** `shape` on its own, as its cache entry holds it. */
export const encodeShape = (shape: Shape): Uint8Array => new TextEncoder().encode(JSON.stringify(shapeFields(shape)));

export const readShape = (bytes: Uint8Array): Shape => parseShape(object(JSON.parse(new TextDecoder().decode(bytes))));

const shapeFields = ({ box, matrix, texels }: Shape) => ({
  ...(texels && { texels }),
  box: [...box.min.toArray(), ...box.max.toArray()],
  placement: matrix.toArray(),
});

function parseShape(meta: Record<string, unknown>): Shape {
  const texels = meta.texels;
  if (texels !== undefined && (!Array.isArray(texels) || texels.some((n) => typeof n !== "number" || !Number.isFinite(n) || n <= 0)))
    fail("invalid impostor heights");
  return { box: new Box3().setFromArray(numbers(meta.box, 6)), matrix: new Matrix4().fromArray(numbers(meta.placement, 16)), texels };
}

/** The bounds every drawable level declares, in the space of the Lod that holds it. */
export const placedBox = ({ box, matrix }: Shape): Box3 => box.clone().applyMatrix4(matrix);

/** Throw if `object`, the level `kind` built from a source of `shape`, extends beyond the bounds every level declares. */
export function requireInside(object: Object3D, kind: string, shape: Shape): void {
  if (object.matrixAutoUpdate) object.updateMatrix();
  const box = boundingBox(object).applyMatrix4(object.matrix);
  if (box.isEmpty()) throw new Error(`CachedLodLoader: the ${kind} level draws nothing`);
  const bounds = placedBox(shape);
  // Rounding in welds and bakes may move a vertex by a hair.
  bounds.expandByScalar(bounds.getSize(new Vector3()).length() * 1e-4);
  if (!bounds.containsBox(box))
    throw new Error(`CachedLodLoader: the ${kind} level extends beyond the source's bounds; derived shapes, such as a low shell, must stay inside the source`);
}

function object(value: unknown): Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) fail("expected metadata object");
  return Object.fromEntries(Object.entries(value));
}
function finite(value: unknown): number {
  if (typeof value !== "number" || !Number.isFinite(value)) fail("expected finite number");
  return value;
}
function numbers(value: unknown, count: number): number[] {
  if (!Array.isArray(value) || value.length !== count) fail(`expected ${count} numbers`);
  return value.map(finite);
}
function fail(reason: string, cause?: unknown): never {
  throw new Error(`CachedLodLoader: invalid cache (${reason})`, { cause });
}
