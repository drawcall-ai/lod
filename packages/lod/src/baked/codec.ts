import type { GLTF } from "@gltf-transform/core";
import { MeshoptEncoder } from "meshoptimizer";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { BufferAttribute, DoubleSide, Mesh, MeshStandardMaterial, MeshStandardNodeMaterial, type Renderer, type Texture } from "three/webgpu";
import { encodeLater } from "../blocks/swap.js";
import { finestMips } from "../codec/density.js";
import { readMips } from "../codec/readback.js";
import { at } from "../at.js";
import { encodeWebP } from "../codec/webp.js";
import { meshoptDecoder } from "../meshopt.js";
import { bakedMaterial } from "./material.js";

// A baked level as a glTF binary (GLB), written with glTF-Transform: its mesh meshopt-compressed, its material glTF's
// metallic-roughness one, each map one WebP image of the finest mip it shows, whose other mips the GPU makes at load.

// glTF's sampler values: glTF-Transform's TextureInfo constants are typed as a record, each value possibly absent.
const LINEAR: GLTF.TextureMagFilter = 9729;
const LINEAR_MIPMAP_LINEAR: GLTF.TextureMinFilter = 9987;
const CLAMP_TO_EDGE: GLTF.TextureWrapMode = 33071;

export interface EncodeBakedOptions {
  /** A renderer made with `createBakeRenderer`, which reads the maps' texels. */
  renderer: Renderer;
  /** The tallest the level draws, in pixels, as a Lod measures heights: its maps keep the texels it shows; default Infinity, all of them. */
  maxPixels?: number;
}

/** `mesh`, which `bakeMesh` made, as a GLB file, its maps from the finest mip it shows up to `maxPixels` tall. */
export async function encodeBakedAsync(mesh: Mesh, { renderer, maxPixels = Infinity }: EncodeBakedOptions): Promise<Uint8Array> {
  const { geometry, material } = mesh;
  if (!(material instanceof MeshStandardNodeMaterial)) refuse();
  const { map, normalMap, roughnessMap, emissiveMap } = material;
  if (!map || !normalMap || !roughnessMap || material.metalnessMap !== roughnessMap || material.aoMap !== roughnessMap) refuse();
  // Loaded only to encode: pages that load stored levels never do.
  const [{ Document, WebIO }, { EXTMeshoptCompression, EXTTextureWebP, KHRMaterialsEmissiveStrength, KHRMeshQuantization }] = await Promise.all([
    import("@gltf-transform/core"),
    import("@gltf-transform/extensions"),
  ]);
  const document = new Document();
  document.getRoot().getAsset().generator = "@drawcall/lod";
  document.createExtension(EXTMeshoptCompression).setRequired(true).setEncoderOptions({ method: EXTMeshoptCompression.EncoderMethod.FILTER });
  // Meshopt's filter stores normals as 8-bit octahedral bytes, which only quantized meshes may hold.
  document.createExtension(KHRMeshQuantization).setRequired(true);
  document.createExtension(EXTTextureWebP).setRequired(true);
  const buffer = document.createBuffer();
  const accessor = (name: string, type: GLTF.AccessorType) => {
    const attribute = name === "index" ? geometry.index : geometry.getAttribute(name);
    const array = attribute instanceof BufferAttribute ? attribute.array : null;
    if (!(array instanceof Float32Array || array instanceof Uint16Array || array instanceof Uint32Array)) refuse();
    // A copy of its own: glTF-Transform takes arrays over an ArrayBuffer.
    return document.createAccessor().setType(type).setArray(array.slice()).setBuffer(buffer);
  };
  const primitive = document
    .createPrimitive()
    .setAttribute("POSITION", accessor("position", "VEC3"))
    .setAttribute("NORMAL", accessor("normal", "VEC3"))
    .setAttribute("TEXCOORD_0", accessor("uv", "VEC2"))
    .setIndices(accessor("index", "SCALAR"));

  const finest = finestMips(mesh, maxPixels);
  /** `texture` as one WebP image of the finest mip the level shows. */
  const image = async (texture: Texture, flipGreen = false) => {
    const mip = at(await readMips(texture, finest.get(texture) ?? 0, renderer), 0);
    // glTF's normal maps point green the other way.
    if (flipGreen) for (let i = 1; i < mip.data.length; i += 4) mip.data[i] = 255 - (mip.data[i] ?? 0);
    return document
      .createTexture()
      .setImage(await encodeWebP(mip))
      .setMimeType("image/webp");
  };
  const orm = await image(roughnessMap);
  const baked = document
    .createMaterial(material.name)
    .setBaseColorTexture(await image(map))
    .setMetallicRoughnessTexture(orm)
    .setOcclusionTexture(orm)
    .setNormalTexture(await image(normalMap, true))
    .setAlphaMode(material.alphaTest > 0 ? "MASK" : "OPAQUE")
    .setDoubleSided(material.side === DoubleSide);
  if (emissiveMap) {
    const strength = document.createExtension(KHRMaterialsEmissiveStrength).createEmissiveStrength();
    baked
      .setEmissiveTexture(await image(emissiveMap))
      .setEmissiveFactor([1, 1, 1])
      .setExtension("KHR_materials_emissive_strength", strength.setEmissiveStrength(material.emissiveIntensity));
  }
  primitive.setMaterial(baked);
  // Every baked map clamps at its edges and filters linearly between mips.
  for (const info of [
    baked.getBaseColorTextureInfo(),
    baked.getMetallicRoughnessTextureInfo(),
    baked.getOcclusionTextureInfo(),
    baked.getNormalTextureInfo(),
    baked.getEmissiveTextureInfo(),
  ])
    info?.setMagFilter(LINEAR).setMinFilter(LINEAR_MIPMAP_LINEAR).setWrapS(CLAMP_TO_EDGE).setWrapT(CLAMP_TO_EDGE);
  const node = document
    .createNode(mesh.name)
    .setMesh(document.createMesh().addPrimitive(primitive))
    .setTranslation(mesh.position.toArray())
    .setRotation(mesh.quaternion.toArray())
    .setScale(mesh.scale.toArray())
    .setExtras({ castShadow: mesh.castShadow, receiveShadow: mesh.receiveShadow });
  document.getRoot().setDefaultScene(document.createScene().addChild(node));
  await MeshoptEncoder.ready;
  return new WebIO()
    .registerExtensions([EXTMeshoptCompression, KHRMeshQuantization, EXTTextureWebP, KHRMaterialsEmissiveStrength])
    .registerDependencies({ "meshopt.encoder": MeshoptEncoder })
    .writeBinary(document);
}

/** The level `encodeBakedAsync` stored, its maps' blocks encoded when a renderer first draws it (see `encodeMaps`). */
export async function decodeBakedAsync(bytes: Uint8Array): Promise<Mesh> {
  let gltf;
  try {
    gltf = await new GLTFLoader().setMeshoptDecoder(meshoptDecoder()).parseAsync(bytes.slice().buffer, "");
  } catch (error) {
    fail("not a glTF file three loads", error);
  }
  const [mesh] = gltf.scene.children;
  if (gltf.scene.children.length !== 1 || !(mesh instanceof Mesh) || !(mesh.material instanceof MeshStandardMaterial)) fail("expected one mesh");
  mesh.removeFromParent();
  const loaded = mesh.material;
  const { map, normalMap, roughnessMap } = loaded;
  if (!map || !normalMap || !roughnessMap) fail("missing a map");
  mesh.material = bakedMaterial({
    map,
    normalMap,
    normalScale: loaded.normalScale,
    orm: roughnessMap,
    glow: loaded.emissiveMap && { map: loaded.emissiveMap, intensity: loaded.emissiveIntensity },
    cutout: loaded.alphaTest > 0,
    doubleSided: loaded.side === DoubleSide,
  });
  loaded.dispose();
  for (const texture of [map, normalMap, roughnessMap, loaded.emissiveMap])
    if (texture) encodeLater(texture, texture === map && loaded.alphaTest > 0 ? "covered" : "made");
  const { name, castShadow, receiveShadow } = mesh.userData;
  if (typeof castShadow !== "boolean" || typeof receiveShadow !== "boolean") fail("missing shadow flags");
  // three's GLTFLoader names a node for property bindings; its name as stored is in userData.
  if (typeof name === "string") mesh.name = name;
  mesh.userData = {};
  mesh.castShadow = castShadow;
  mesh.receiveShadow = receiveShadow;
  return mesh;
}

function refuse(): never {
  throw new Error("encodeBakedAsync: encode a mesh bakeMesh made");
}

function fail(why: string, cause?: unknown): never {
  throw new Error(`Invalid baked file (${why})`, { cause });
}
