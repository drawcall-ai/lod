import {
  DataTexture,
  LinearFilter,
  LinearMipmapLinearFilter,
  NoColorSpace,
  NodeMaterial,
  QuadMesh,
  RenderTarget,
  RGBAFormat,
  SRGBColorSpace,
  UnsignedByteType,
  type Material,
  type Object3D,
  type Renderer,
  type Texture,
} from "three/webgpu";
import { float, texture as sample, uv, vec2 } from "three/tsl";
import { inTurn, readBytes } from "../bake.js";
import type { BlockFormat } from "../blocks/index.js";
import { decodeMeshAsync, encodeMeshAsync } from "../codec/mesh.js";
import { pack, unpack } from "../codec/container.js";
import { readMap, writeMap } from "../baked/textures.js";
import { file, object, type Files } from "../baked/fields.js";
import { isMesh, isTexture } from "../three.js";

// A simplified level's file: its mesh, stored with `encodeMeshAsync`, and the maps of the source materials it draws
// with as GPU blocks, as a baked level stores its own. It draws with copies of those materials holding the stored maps,
// so the GPU holds blocks rather than the source's RGBA texels.

/** Flags of the textures a map cannot be: one square image of 8-bit texels is all a level stores. */
const LAYERED = ["isCubeTexture", "isData3DTexture", "isDataArrayTexture", "isCompressedArrayTexture", "isDepthTexture"];

/**
 * `object`, a simplified level of a source drawn with `materials`, with the maps of the materials it draws with as
 * blocks of `format` encoded on `renderer`'s device, a renderer made for bakes. A map keeps its texels, resampled to the
 * nearest power-of-two square.
 */
export async function encodeSimplifiedAsync(object: Object3D, materials: readonly Material[], renderer: Renderer, format: BlockFormat): Promise<Uint8Array> {
  const files: Files = { mesh: await encodeMeshAsync(object, materials) };
  const drawn = new Set<Material>();
  object.traverse((node) => {
    if (isMesh(node)) for (const material of [node.material].flat()) drawn.add(material);
  });
  // Each texture once, however many maps share it: its index names its files.
  const indices = new Map<Texture, number>();
  const textures: Promise<unknown>[] = [];
  const maps: { slot: number; key: string; texture: number }[] = [];
  for (const material of drawn) {
    for (const [key, value] of Object.entries(material)) {
      if (!isTexture(value)) continue;
      let texture = indices.get(value);
      if (texture === undefined) {
        indices.set(value, (texture = textures.length));
        const name = String(texture);
        textures.push(pixelsOf(value, renderer).then((pixels) => writeMap(files, name, pixels, renderer, format)));
      }
      maps.push({ slot: materials.indexOf(material), key, texture });
    }
  }
  const meta = { version: 1, format, maps, textures: await Promise.all(textures) };
  return pack({ ...meta, files: Object.keys(files) }, Object.values(files));
}

/**
 * The level `encodeSimplifiedAsync` stored, drawing with copies of `materials`, the source's, which stay the caller's:
 * each holds the stored maps with the sampling of the source's, and is the level's to free with them.
 */
export async function decodeSimplifiedAsync(bytes: Uint8Array, materials: readonly Material[]): Promise<Object3D> {
  const contents = await unpack(bytes, fail);
  const meta = object(contents.header);
  if (meta.version !== 1) fail("unsupported version; encode it again");
  const names = meta.files;
  if (!Array.isArray(names) || names.length !== contents.files.length) fail("file names do not match the files");
  const files: Files = Object.fromEntries(
    names.map((name: unknown, i) => [typeof name === "string" ? name : fail("invalid file name"), contents.files[i] ?? fail("missing file")]),
  );
  const format = meta.format === "bc7" || meta.format === "astc" ? meta.format : fail("unknown block format");
  const { maps, textures: stored } = meta;
  if (!Array.isArray(stored) || !Array.isArray(maps)) fail("missing maps");
  const textures = stored.map((value: unknown, i) => readMap(files, String(i), value, format));
  const level = await decodeMeshAsync(file(files, "mesh"), materials);
  const copies = new Map<Material, Material>();
  const copyOf = (material: Material) => {
    let copy = copies.get(material);
    if (copy) return copy;
    copies.set(material, (copy = material.clone()));
    const slot = materials.indexOf(material);
    for (const value of maps) {
      const map = object(value);
      if (map.slot !== slot) continue;
      const key = typeof map.key === "string" ? map.key : fail("invalid map key");
      const texture = (typeof map.texture === "number" ? textures[map.texture] : undefined) ?? fail("missing map texture");
      const original: unknown = Reflect.get(material, key);
      if (!isTexture(original)) fail(`material "${material.name}" has no ${key}`);
      Reflect.set(copy, key, sampledAs(texture, original));
    }
    return copy;
  };
  level.traverse((node) => {
    if (isMesh(node)) node.material = Array.isArray(node.material) ? node.material.map(copyOf) : copyOf(node.material);
  });
  return level;
}

/** `stored`, sampled as `original` is: its wrapping, filters, transform and UV channel. */
function sampledAs(stored: Texture, original: Texture): Texture {
  stored.name = original.name;
  stored.wrapS = original.wrapS;
  stored.wrapT = original.wrapT;
  stored.magFilter = original.magFilter;
  stored.minFilter = original.minFilter;
  stored.anisotropy = original.anisotropy;
  stored.channel = original.channel;
  stored.offset.copy(original.offset);
  stored.repeat.copy(original.repeat);
  stored.center.copy(original.center);
  stored.rotation = original.rotation;
  stored.matrixAutoUpdate = original.matrixAutoUpdate;
  stored.matrix.copy(original.matrix);
  return stored;
}

/**
 * The texels of `map`'s top mip as `renderer` samples them, in the orientation a material samples them, resampled to the
 * nearest power-of-two square: as a texture `writeMap` takes.
 */
async function pixelsOf(map: Texture, renderer: Renderer): Promise<DataTexture> {
  if (LAYERED.some((flag) => Reflect.get(map, flag) === true) || map.type !== UnsignedByteType)
    throw new Error(`CachedLodLoader: a simplified level stores 2D maps of 8-bit texels; "${map.name}" is not one`);
  const image: unknown = map.image;
  // An ImageBitmap's sizes are accessors, not fields of its own.
  const [width, height]: unknown[] = typeof image === "object" && image !== null ? [Reflect.get(image, "width"), Reflect.get(image, "height")] : [];
  if (typeof width !== "number" || typeof height !== "number" || !(width > 0 && height > 0))
    throw new Error(`CachedLodLoader: the map "${map.name}" of a simplified level has no image to store`);
  const size = 2 ** Math.round(Math.log2(Math.max(width, height)));
  const srgb = map.colorSpace === SRGBColorSpace;
  const target = new RenderTarget(size, size, { type: UnsignedByteType, colorSpace: srgb ? SRGBColorSpace : NoColorSpace, depthBuffer: false });
  const material = new NodeMaterial();
  material.depthTest = material.depthWrite = false;
  // A quad's v counts the target's rows from the top, and readBytes lays them out bottom first.
  material.fragmentNode = sample(map, vec2(uv().x, uv().y.oneMinus())).level(float(0));
  const quad = new QuadMesh(material);
  try {
    const data = await inTurn(renderer, async () => {
      const previous = renderer.getRenderTarget();
      renderer.setRenderTarget(target);
      quad.render(renderer);
      renderer.setRenderTarget(previous);
      return readBytes(renderer, target, 0);
    });
    const pixels = new DataTexture(data, size, size, RGBAFormat, UnsignedByteType);
    pixels.colorSpace = srgb ? SRGBColorSpace : NoColorSpace;
    pixels.minFilter = LinearMipmapLinearFilter;
    pixels.magFilter = LinearFilter;
    return pixels;
  } finally {
    target.dispose();
    material.dispose();
  }
}

function fail(why: string, cause?: unknown): never {
  throw new Error(`Invalid simplified level: ${why}`, { cause });
}
