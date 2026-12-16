import { Box3, Matrix4, Mesh, type Object3D, type Renderer } from "three/webgpu";
import { decodeBakedAsync, encodeBakedAsync } from "../baked/codec.js";
import { readKtx2, writeKtx2 } from "../codec/ktx2.js";
import type { BlockFormat } from "../blocks/index.js";
import { boundingBox } from "../source/detail.js";
import { impostorFile, readImpostorFile } from "../impostor/codec.js";
import { ImpostorMesh, type ImpostorMeshOptions } from "../impostor/mesh/index.js";
import { isImpostorMesh } from "../three.js";
import { mapsOf } from "../textures.js";
import { decodeMeshAsync, encodeMeshAsync } from "../codec/mesh.js";
import type { LodLevelRequest } from "./request.js";

// A cached level, placed as it was built: an impostor as a KTX2 file, a baked level as a GLB, a simplified one as a mesh
// file.

/** A level the loader builds from the source and caches. */
export type Derived = Exclude<LodLevelRequest, { type: "empty" }>;
type Kind = Derived["type"];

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
  return { box: boundingBox(source), matrix: source.matrix.clone() };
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
  const box = new Box3().setFromArray(numbers(meta.box, 6));
  if (box.isEmpty()) fail("empty source box");
  const texels = meta.texels;
  if (texels !== undefined && (!Array.isArray(texels) || texels.some((n) => typeof n !== "number" || !Number.isFinite(n) || n <= 0)))
    fail("invalid impostor heights");
  return { box, matrix: new Matrix4().fromArray(numbers(meta.placement, 16)), texels };
}

/** The bounds every drawable level declares, in the space of the Lod that holds it. */
export const placedBox = ({ box, matrix }: Shape): Box3 => box.clone().applyMatrix4(matrix);

/** An impostor level's shadow flags; a mesh level's file holds them itself. */
const LEVEL = "drawcall.level";

/**
 * `object`, the level `request` asks for, built from a source of `shape`, encoded with `renderer`, a bake renderer: an
 * impostor as a KTX2 file of its maps as blocks of `format`, which it needs (see `encodeImpostorAsync`), a baked or
 * simplified level with its maps as the images its `maxPixels` shows (see `encodeBakedAsync` and `encodeMeshAsync`).
 */
export async function encodeLevel(
  object: Object3D,
  request: Derived,
  shape: Shape,
  format: BlockFormat | null,
  renderer: () => Promise<Renderer>,
): Promise<Uint8Array> {
  const kind = request.type;
  if (object.matrixAutoUpdate) object.updateMatrix();
  const box = boundingBox(object).applyMatrix4(object.matrix);
  if (box.isEmpty()) throw new Error(`CachedLodLoader: the ${kind} level draws nothing`);
  const bounds = placedBox(shape);
  // Rounding in welds and bakes may move a vertex by a hair.
  if (
    !bounds
      .clone()
      .expandByScalar(bounds.getSize(box.min.clone()).length() * 1e-4)
      .containsBox(box)
  )
    throw new Error(`CachedLodLoader: the ${kind} level extends beyond the source's bounds; derived shapes, such as a low shell, must stay inside the source`);
  if (request.type === "baked") {
    if (!(object instanceof Mesh)) throw new Error("CachedLodLoader: baked level is not a mesh");
    return encodeBakedAsync(object, { renderer: await renderer(), maxPixels: request.maxPixels });
  }
  if (request.type === "simplify")
    return encodeMeshAsync(object, {
      // Only maps need one: a renderer is a WebGPU device of its own.
      renderer: mapsOf(object).size ? await renderer() : undefined,
      maxPixels: request.maxPixels,
      dropNodes: request.dropNodes ?? false,
    });
  if (!format) throw new Error("CachedLodLoader: an impostor level's maps need a block format");
  if (!isImpostorMesh(object)) throw new Error("CachedLodLoader: impostor level is not an ImpostorMesh");
  const file = await impostorFile(object.impostor, await renderer(), format);
  file.metadata[LEVEL] = { castShadow: object.castShadow, receiveShadow: object.receiveShadow };
  return writeKtx2(file);
}

/** Decode a level of `kind` from what `encodeLevel` stored, placed as it was built: an impostor as its source, at `placement`. */
export async function decodeLevel(kind: Kind, bytes: Uint8Array, draw: ImpostorMeshOptions | undefined, placement: Matrix4): Promise<Object3D> {
  if (kind === "baked") return decodeBakedAsync(bytes);
  if (kind === "simplify") return decodeMeshAsync(bytes);
  const file = await readKtx2(bytes, fail);
  const meta = object(file.metadata[LEVEL]);
  if (typeof meta.castShadow !== "boolean" || typeof meta.receiveShadow !== "boolean") fail("invalid shadow flags");
  const level = new ImpostorMesh(readImpostorFile(file), 1, draw);
  placement.decompose(level.position, level.quaternion, level.scale);
  level.castShadow = meta.castShadow;
  level.receiveShadow = meta.receiveShadow;
  return level;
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
