import {
  BufferAttribute,
  BufferGeometry,
  Color,
  DataTexture,
  DoubleSide,
  FrontSide,
  LinearFilter,
  LinearMipmapLinearFilter,
  Mesh,
  NoColorSpace,
  RGBAFormat,
  SRGBColorSpace,
  UnsignedByteType,
  Vector3,
  type ColorSpace,
  type Material,
  type Object3D,
  type Renderer,
  type Side,
} from "three/webgpu";
import { checkBakeRenderer, inTurn } from "../bake.js";
import { boundingBox, forEachMesh } from "../source/detail.js";
import { area, merge } from "../source/surface.js";
import { mipmaps, type Mip } from "../mips.js";
import { isImpostorMesh, placeLike } from "../three.js";
import { layOut, simplified } from "./low.js";
import { project } from "./project.js";
import { preserveCoverage } from "./coverage.js";
import { glowTexture } from "./glow.js";
import { BakedMaterial } from "./material.js";

export type BakeMeshOptions = {
  /** texels per side of each baked map; default 1024, or 512 when the source cuts out (foliage) */
  textureSize?: number;
  /** What renders the source: one made for bakes (make one with `createBakeRenderer`; see `bakeImpostor`). */
  renderer: Renderer;
} & (
  | {
      /**
       * The mesh to bake onto, in the source's own space, such as a hand-made or generated
       * low-poly shell of a building. Only its static geometry is used, and the side its
       * materials draw, which the baked mesh draws; its UVs are used if they lie inside 0..1
       * without overlapping and with a texel of border between charts, else it is unwrapped
       * again.
       */
      low: Object3D;
      ratio?: undefined;
    }
  | {
      low?: undefined;
      /** share of the source's triangles the low mesh, simplified from it, has, in (0, 1]; default 0.05 */
      ratio?: number;
    }
);

/**
 * Bake `source` (in its own space, ignoring its own transform) onto one low-poly mesh with
 * its own textures: base colour (alpha: cut out or not), tangent-space normal and
 * occlusion/roughness/metalness, drawn with a MeshStandardNodeMaterial. The mesh is placed
 * like `source`. The source is drawn unlit with its own materials, as `bakeImpostor` draws
 * it; clearcoat and the like are not baked. The mesh shows what the source shows from
 * outside: glass as itself, and what lies behind it by its own light and the scene's
 * indirect light (see `project`). The light the source has of its own, such as emissive
 * lamps and light maps, is the material's `emissiveMap`, in high dynamic range, which three
 * adds whatever the scene's lights.
 *
 * Nested LODs are baked at their level 0; InstancedMeshes, and the source level of a
 * Lod, once per instance: a field of plants bakes as a whole. Skinned meshes
 * and ImpostorMeshes (which have no surface to read) are refused.
 *
 * Each texel of the low mesh takes the outermost source surface along the low mesh's
 * normal, as the view of it that faces it best sees it (see `project`).
 */
export async function bakeMesh(source: Object3D, options: BakeMeshOptions): Promise<Mesh> {
  const { renderer } = options;
  checkBakeRenderer(renderer, "bakeMesh");
  // The visible materials the source draws with.
  const materials: Material[] = [];
  forEachMesh(source, (mesh) => {
    if (isImpostorMesh(mesh)) throw new Error(`bakeMesh: cannot bake an ImpostorMesh ("${mesh.name}"); bake from its source instead`);
    for (const material of [mesh.material].flat()) if (material.visible) materials.push(material);
  });
  const cutout = materials.some((material) => material.alphaTest > 0 || (material.alphaToCoverage && !material.transparent));
  const size = options.textureSize ?? (cutout ? 512 : 1024);
  if (!Number.isInteger(size) || size < 16) throw new Error(`bakeMesh: textureSize must be an integer >= 16, got ${size}`);
  const ratio = options.ratio ?? 0.05;
  if (!(ratio > 0 && ratio <= 1)) throw new Error(`bakeMesh: ratio must be in (0, 1], got ${ratio}`);

  const low = await layOut(options.low ?? (await simplified(merge(source, "bakeMesh"), ratio)), size);
  if (low.raster.covered === 0) throw new Error("bakeMesh: the low mesh covers no texel");
  const texelSize = Math.sqrt(area(low) / low.raster.covered);
  const radius = boundingBox(source).getSize(new Vector3()).length() / 2;
  // How far in front of the low surface the source it takes may be: what the low mesh cut off, short of the other side
  // of thin parts.
  const reach = radius * 0.05;
  const maps = await inTurn(renderer, () => project(source, low, size, texelSize, reach, cutout, renderer));

  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new BufferAttribute(low.positions, 3));
  geometry.setAttribute("normal", new BufferAttribute(low.normals, 3));
  geometry.setAttribute("uv", new BufferAttribute(low.uvs, 2));
  geometry.setIndex(new BufferAttribute(low.index, 1));
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();
  const orm = bakedTexture({ data: maps.orm, width: size, height: size }, NoColorSpace);
  const color = { data: new Uint8ClampedArray(maps.color.buffer), width: size, height: size };
  const material = new BakedMaterial({
    // Cut-outs get mips that preserve their coverage; else the GPU's are as good.
    map: bakedTexture(color, SRGBColorSpace, cutout ? preserveCoverage(mipmaps(color, true)) : undefined),
    normalMap: bakedTexture({ data: maps.normal, width: size, height: size }, NoColorSpace),
    aoMap: orm,
    roughnessMap: orm,
    metalnessMap: orm,
    roughness: 1,
    metalness: 1,
    alphaTest: cutout ? 0.5 : 0,
    // The sides a low mesh given draws, which knows whether it is closed; else the source's.
    side: (options.low ? sidesOf(options.low) : materials.map((material) => material.side)).includes(DoubleSide) ? DoubleSide : FrontSide,
    // The glow adds as it is, as three adds an emissive map.
    ...(maps.glow && { emissiveMap: glowTexture(maps.glow, size), emissive: new Color(1, 1, 1) }),
  });
  if (maps.through) material.throughMap = bakedTexture({ data: maps.through, width: size, height: size }, SRGBColorSpace);
  const mesh = new Mesh(geometry, material);
  mesh.name = `${source.name || "object"} baked`;
  placeLike(mesh, source);
  return mesh;
}

/** The sides the visible materials of `object`'s meshes draw. */
function sidesOf(object: Object3D): Side[] {
  const sides: Side[] = [];
  forEachMesh(object, (mesh) => {
    for (const material of [mesh.material].flat()) if (material.visible) sides.push(material.side);
  });
  return sides;
}

/** A texture of baked pixels, with `mips` as its mipmaps if given, else the GPU's. */
function bakedTexture(base: { data: Uint8Array | Uint8ClampedArray; width: number; height: number }, colorSpace: ColorSpace, mips?: Mip[]): DataTexture {
  const texture = new DataTexture(new Uint8Array(base.data.buffer), base.width, base.height, RGBAFormat, UnsignedByteType);
  texture.colorSpace = colorSpace;
  texture.minFilter = LinearMipmapLinearFilter;
  texture.magFilter = LinearFilter;
  texture.anisotropy = 4;
  if (mips) {
    texture.mipmaps = mips.map(({ data, width, height }) => ({ data: new Uint8Array(data.buffer), width, height }));
    texture.generateMipmaps = false;
  } else texture.generateMipmaps = true;
  texture.needsUpdate = true;
  return texture;
}
