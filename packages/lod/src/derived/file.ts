import { Matrix4, type Object3D } from "three/webgpu";
import { withBaker } from "../baker.js";
import { adapterFormat, type BlockFormat } from "../blocks/index.js";
import { readKtx2, writeKtx2 } from "../codec/ktx2.js";
import { decodeMeshAsync, encodeMeshAsync, type EncodeMeshOptions } from "../codec/mesh.js";
import { impostorFile, readImpostorFile } from "../impostor/codec.js";
import { ImpostorMesh, type ImpostorMeshOptions } from "../impostor/mesh/index.js";
import { isImpostorMesh } from "../three.js";

// A level as a file: an impostor as a KTX2 texture of GPU blocks, any other as a mesh file.

export interface EncodeLevelOptions extends EncodeMeshOptions {
  /**
   * The GPU blocks an impostor is stored in, by default those this machine's GPU samples. A GPU samples either BC7 or
   * ASTC 4x4: for other machines, store a file of each, and load the one their GPU samples. Meshes ignore it: their maps
   * become blocks as they load.
   */
  format?: BlockFormat;
}

/** The impostor's placement and shadow flags in its file's metadata; a mesh file holds its own. */
const LEVEL = "drawcall.level";

/** `object`, a level `buildLevel` built or any static hierarchy of meshes, as a file `decodeLevel` reads. An impostor is stored from its bake, never from a file's. */
export async function encodeLevel(object: Object3D, { format, ...options }: EncodeLevelOptions = {}): Promise<Uint8Array> {
  if (!isImpostorMesh(object)) return encodeMeshAsync(object, options);
  if (object.matrixAutoUpdate) object.updateMatrix();
  const file = await withBaker(async (renderer) => impostorFile(object.impostor, await renderer(), format ?? (await adapterFormat())));
  const { name, castShadow, receiveShadow } = object;
  file.metadata[LEVEL] = { name, castShadow, receiveShadow, matrix: object.matrix.toArray() };
  return writeKtx2(file);
}

/**
 * The object of `encodeLevel`'s file, with materials and maps of its own, an impostor drawn as `draw` says. A Lod drawing
 * it encodes a mesh's maps to GPU blocks on its renderer, which alone then draws them.
 */
export async function decodeLevel(bytes: Uint8Array, draw?: ImpostorMeshOptions): Promise<Object3D> {
  if (!KTX2.every((byte, i) => bytes[i] === byte)) return decodeMeshAsync(bytes);
  const file = await readKtx2(bytes, fail);
  const meta = file.metadata[LEVEL];
  if (!isPlacement(meta)) fail("missing its placement");
  const level = new ImpostorMesh(readImpostorFile(file), draw);
  new Matrix4().fromArray(meta.matrix).decompose(level.position, level.quaternion, level.scale);
  level.name = meta.name;
  level.castShadow = meta.castShadow;
  level.receiveShadow = meta.receiveShadow;
  return level;
}

/** What a KTX2 file starts with: "«KTX". */
const KTX2 = [0xab, 0x4b, 0x54, 0x58];

interface Placement {
  name: string;
  castShadow: boolean;
  receiveShadow: boolean;
  matrix: number[];
}

function isPlacement(value: unknown): value is Placement {
  if (typeof value !== "object" || value === null) return false;
  const { name, castShadow, receiveShadow, matrix }: Partial<Record<keyof Placement, unknown>> = value;
  return (
    typeof name === "string" &&
    typeof castShadow === "boolean" &&
    typeof receiveShadow === "boolean" &&
    Array.isArray(matrix) &&
    matrix.length === 16 &&
    matrix.every(Number.isFinite)
  );
}

function fail(why: string, cause?: unknown): never {
  throw new Error(`Invalid impostor file: ${why}`, { cause });
}
