import {
  ConvertNode,
  DoubleSide,
  MeshStandardNodeMaterial,
  NoBlending,
  type Material,
  type Node,
  type NodeBuilder,
  type NodeMaterial,
  type Object3D,
  type TextureNode,
} from "three/webgpu";
import {
  ambientOcclusion,
  cameraViewMatrix,
  Fn,
  clamp,
  context,
  diffuseColor,
  emissive,
  faceDirection,
  float,
  materialColor,
  materialMetalness,
  materialNormal,
  materialOpacity,
  materialRoughness,
  max,
  mrt,
  normalView,
  normalize,
  positionView,
  positionLocal,
  roughness,
  specularColor,
  specularF90,
  step,
  texture,
  vec3,
  vec4,
} from "three/tsl";
import { isFoliage, isMesh, isNodeMaterial, isPhysical, isPhysicalNode, isStandard, isStandardNode, toNodeMaterial } from "../../three.js";
import { affine, isNodeOf, textureMip } from "../../tsl.js";
import { placeInstances } from "../../levels/fade.js";
import { originalOf } from "../../levels/material.js";
import type { Foliage } from "../../foliage.js";
import type { Impostor } from "../impostor.js";

/** What every bake material reads, shared by all of them and set per bake. */
export interface BakeSettings {
  /** the cameras' distance from the bounding box centre, and the bounding radius: the depth encoding */
  distance: number;
  radius: number;
  foliage?: Impostor["foliage"];
  emissive?: boolean;
  /** Undefined when shading at the native atlas footprint. */
  textureBias: number | undefined;
  msaa?: boolean;
}

/** Leave metalness intact on a mixed asset. A tree normally has a spare channel in its three required maps. */
export function foliageLayer(root: Object3D): Impostor["foliage"] {
  let leaves = false;
  let metal = false;
  root.traverseVisible((node) => {
    if (!isMesh(node)) return;
    for (const material of [node.material].flat()) {
      const source = originalOf(material);
      if (!source.visible || !source.colorWrite) continue;
      leaves ||= isFoliage(source);
      metal ||= (isStandard(source) && source.metalness > 0) || (isStandardNode(source) && (source.metalness > 0 || source.metalnessNode !== null));
    }
  });
  if (!leaves) return undefined;
  return metal ? "emissive" : "orm";
}

/**
 * The outputs a bake material writes, by name: one per atlas map, then the second way to
 * store the normals (see ImpostorAtlasMip), the specular, and glass's (see `bakeMesh`): the
 * light it gives off by the share it stops, and the share that passes. A render target takes the ones it has
 * textures of that name for, so every material writes them all and the bake decides,
 * once it knows every material, which it uses.
 */
export const OUTPUTS = ["base", "normalDepth", "orm", "emissive", "turned", "specular", "glass", "mask"] as const;
export type Output = (typeof OUTPUTS)[number];

/**
 * Replace the materials of every visible mesh under `root` with bake materials, which
 * write the surface values unlit into the atlas maps. Returns the bake materials (to
 * dispose), whether any of them emits light and whether any changes three's default specular.
 */
export function swapMaterials(root: Object3D, settings: BakeSettings): { materials: Material[]; emits: boolean; specular: boolean } {
  const baked = new Map<Material, { material: NodeMaterial; emits: boolean; specular: boolean }>();
  const plain = new Set<string>();
  root.traverseVisible((node) => {
    // Lines, points and sprites would write their colour into the data targets. Layers
    // rather than `visible`, which would also hide any mesh children.
    if ("isLine" in node || "isPoints" in node || "isSprite" in node) return node.layers.disableAll();
    if (!isMesh(node)) return;
    const swap = (material: Material): Material => {
      // A deferred bake may see a source already hooked by Lod or Wind. Bake its
      // authored surface at rest, without the runtime fade/tint/sway wrappers.
      const source = originalOf(material);
      let entry = baked.get(source);
      if (!entry) {
        entry = bakeMaterial(source, settings);
        baked.set(source, entry);
        if (!isStandard(source) && !isNodeMaterial(source) && !MAPPED.has(source.type)) plain.add(source.type);
      }
      return entry.material;
    };
    node.material = Array.isArray(node.material) ? node.material.map(swap) : swap(node.material);
  });
  if (plain.size > 0) console.warn(`bakeImpostor: ${[...plain].join(", ")} bake as a plain rough MeshStandardMaterial with their color/map only`);
  const entries = [...baked.values()];
  return { materials: entries.map((e) => e.material), emits: entries.some((e) => e.emits), specular: entries.some((e) => e.specular) };
}

const STANDARD_KEYS = [
  "color",
  "map",
  "alphaMap",
  "alphaTest",
  "alphaHash",
  "alphaToCoverage",
  "side",
  "vertexColors",
  "opacity",
  "transparent",
  "normalMap",
  "normalMapType",
  "normalScale",
  "bumpMap",
  "bumpScale",
  "aoMap",
  "aoMapIntensity",
  "emissive",
  "emissiveMap",
  "emissiveIntensity",
  "flatShading",
  "displacementMap",
  "displacementScale",
  "displacementBias",
  "wireframe",
] as const;

/** Built-in materials whose look the standard keys carry over; others carry only their color/map. */
const MAPPED = new Set(["MeshBasicMaterial", "MeshLambertMaterial", "MeshPhongMaterial", "MeshToonMaterial", "MeshMatcapMaterial"]);

/** Keep the cut-out sharp, but sample leaf colour, normal and roughness at the handoff footprint. */
function filterTextures(material: NodeMaterial, bias: number, leaf: Foliage | null): void {
  const cutOut = material.alphaTest > 0 || material.alphaTestNode !== null;
  const map = cutOut && !material.colorNode ? leaf?.map : null;
  if (map) material.colorNode = vec4(materialColor.rgb, texture(map).level(float(0)).a);
  const sampling = {
    getTextureLevel: (node: TextureNode) => {
      const tex = node.value;
      if (node.uvNode || !tex.width || !tex.height) return null;
      if (cutOut && (!map || tex === leaf?.alphaMap)) return float(0);
      // Two atlas texels span a pixel at the switch.
      return textureMip(tex).add(map ? bias + 1 : bias);
    },
  };
  material.contextNode = context(sampling);
  // Three resets the texture context when it builds normalView. Enter it inside the normal node.
  if (map && leaf?.normalMap && !leaf.normalNode) leaf.normalNode = materialNormal.context(sampling);
}

/** A node material that renders like `source`: a copy of a node or standard one, else the standard keys carried over. */
function toStandard(source: Material): NodeMaterial {
  if (isNodeMaterial(source) || isStandard(source)) return toNodeMaterial(source);
  // Lambert/Phong and other mapped materials bake as a fully rough dielectric, unlit ones as light of their own (see
  // `bakeMaterial`). Their settings are read by name: they are whatever subclass the app used.
  const values = Object.fromEntries(STANDARD_KEYS.flatMap((k) => (Reflect.get(source, k) === undefined ? [] : [[k, Reflect.get(source, k)]])));
  return new MeshStandardNodeMaterial({ roughness: 1, metalness: 0, ...values });
}

/** A material's float slot (or its default), as the float it builds to. */
const scalar = (node: Node, builder: NodeBuilder): Node<"float"> => {
  if (!isNodeOf(node, "float", builder)) throw new Error(`bakeImpostor: a material's float slot builds to ${node.getNodeType(builder)}`);
  return node;
};

/** A material's slot converted to a float, as three converts its opacity and transmission slots. */
const floatOf = (node: Node): Node<"float"> => new ConvertNode(node, "float");

function bakeMaterial(source: Material, settings: BakeSettings): { material: NodeMaterial; emits: boolean; specular: boolean } {
  const material = toStandard(source);
  if (isFoliage(material) && !settings.msaa) {
    // At native size keep the source's mip-dependent opacity for the binary cut-out.
    if (settings.textureBias === undefined && material.alphaTest > 0) material.alphaToCoverage = false;
    else material.removeCoverage();
  }
  const position = material.positionNode;
  material.positionNode = Fn((builder) => {
    placeInstances(builder);
    if (!position) return positionLocal;
    if (!isNodeOf(position, "vec3", builder)) throw new Error("bakeImpostor: position must build to vec3");
    return position;
  })();
  // A material that draws no colour has no surface to bake.
  material.visible = source.visible && source.colorWrite;
  // An unlit material's colour is light of its own, whatever the scene's lights: it bakes as that light over black.
  const unlit = source.type === "MeshBasicMaterial" || source.type === "MeshBasicNodeMaterial";
  const emits = material.visible && (unlit || emitsLight(material));
  const specular = material.visible && changesSpecular(source);
  // A blended texture cuts out the surface. The material's own opacity contributes
  // to transmission instead. With MSAA the hardware already masks the samples.
  const blended = material.transparent;
  const { opacityNode } = material;
  const opacity: Node<"float"> = !blended ? float(1) : opacityNode ? floatOf(opacityNode) : materialOpacity;
  const coverage = blended ? diffuseColor.a.div(max(opacity, 1e-4)) : material.alphaToCoverage ? diffuseColor.a : float(1);
  const masked = settings.msaa && material.alphaToCoverage;
  // Blending would mix the outputs with the cleared background; coverage carries alpha
  // instead. Without normal blending three also writes the alpha (not opaque).
  material.transparent = false;
  material.blending = NoBlending;
  material.depthWrite = true;
  // A baked mesh stores authored normals on both sides. Only an impostor has a leaf layer.
  const leaf = settings.foliage && isFoliage(material) ? material : null;
  if (settings.textureBias !== undefined) filterTextures(material, settings.textureBias, leaf);

  // The orthographic bake looks down -Z. Store visible leaf normals and a second,
  // reflectance-weighted sum for the finest mip. For other surfaces the atlas picks
  // whichever encoding agrees more across samples (see ImpostorAtlasMip): the mesh's
  // own normal or the shading normal turned toward the camera, each with its front share.
  const twoSided = !leaf && material.side === DoubleSide && !(isStandardNode(material) && material.flatShading);
  const own = twoSided ? normalView.mul(faceDirection) : normalView;
  const front = twoSided ? faceDirection.mul(0.5).add(0.5) : float(1);
  const facing = step(0, normalView.z);
  const toObject = (n: Node<"vec3">) => normalize(affine(cameraViewMatrix).solve(n)).mul(0.5).add(0.5);
  const depth = clamp(positionView.z.add(settings.distance).div(settings.radius).mul(0.5).add(0.5), 0, 1);
  // Three widens highlights where vertex normals change across a pixel. The flat card
  // cannot recover that variation, so keep the roughness Three computed on the mesh.
  const surfaceRoughness = isStandardNode(material) ? roughness : materialRoughness;
  const metalness = (isStandardNode(material) && material.metalnessNode) || materialMetalness;
  // Every output times the sample's coverage, base's alpha the coverage itself, so that averages of the samples give
  // the coverage and the coverage-weighted means (see `bakeAtlas`).
  const covers = masked ? float(1) : clamp(coverage, 0, 1);
  // The share of light that passes the glass, by its opacity and its transmission.
  const passes = float(1).sub(opacity.mul(transmissionOf(material).oneMinus()));
  const emitted = unlit ? diffuseColor.rgb : emissive;
  const share = float(leaf ? 1 : 0);
  const outputs: Record<Output, Node> = {
    // WebGPU uses the first attachment's alpha for alpha-to-coverage. Each
    // surviving sample contributes one full surface to the resolved average.
    mask: vec4(0, 0, 0, coverage),
    base: vec4(unlit ? vec3(0) : clamp(diffuseColor.rgb.mul(passes.oneMinus()), 0, 1).mul(covers), covers),
    normalDepth: vec4(toObject(own), depth).mul(covers),
    orm: Fn((builder) => vec4(ambientOcclusion, surfaceRoughness, settings.foliage === "orm" ? share : scalar(metalness, builder), front).mul(covers))(),
    emissive: vec4(settings.emissive === false ? vec3(0) : clamp(emitted, 0, 1), share).mul(covers),
    // Schlick reflectance of a dielectric at the bake angle. Grazing leaves contribute
    // disproportionately to glints. Keep their direction without baking a light.
    turned: (leaf
      ? vec4(toObject(normalView), 1).mul(normalView.z.abs().oneMinus().pow(5).mul(0.96).add(0.04))
      : vec4(toObject(normalView.mul(facing.mul(2).sub(1))), facing)
    ).mul(covers),
    specular: vec4(specularColor, specularF90).mul(covers),
    // A glass material's every fragment is glass, those letting nothing through too, which the bake's views of what
    // lies behind glass leave it out of (see `bakeMesh`).
    glass: vec4(max(emitted, 0).mul(passes.oneMinus()), isGlass(source) ? max(passes, 1e-3) : passes).mul(covers),
  };
  material.mrtNode = mrt(outputs);
  return { material, emits, specular };
}

/**
 * Whether `material` is glass, a surface that lets what is behind it show: blended with an opacity (or `opacityNode`)
 * below 1, or transmissive. Its share of light that passes is the alpha of the bake's glass output, per fragment.
 */
export function isGlass(material: Material): boolean {
  const source = originalOf(material);
  const blended = source.transparent && (source.opacity < 1 || (isNodeMaterial(source) && source.opacityNode !== null));
  const transmits = (isPhysical(source) && source.transmission > 0) || (isPhysicalNode(source) && source.transmissionNode !== null);
  return source.visible && (blended || transmits);
}

/** The share of light `material` transmits: its `transmissionNode`, else its `transmission`; none unless it is physical. */
function transmissionOf(material: NodeMaterial): Node<"float"> {
  if (!isPhysicalNode(material)) return float(0);
  const { transmissionNode } = material;
  return transmissionNode ? floatOf(transmissionNode) : float(material.transmission);
}

/** Whether `material` emits light: an emissive node, colour × intensity, or map. */
function emitsLight(material: NodeMaterial): boolean {
  if (!isStandardNode(material)) return false;
  const { emissive: e, emissiveIntensity, emissiveMap, emissiveNode } = material;
  return emissiveNode !== null || (e.r + e.g + e.b) * emissiveIntensity > 0 || emissiveMap !== null;
}

/** Whether `material` lights with other than three's dielectric F0 0.04 and F90 1 (KHR_materials_specular). */
function changesSpecular(material: Material): boolean {
  if (!isPhysical(material)) return false;
  const { ior, specularIntensity, specularColor: c, specularIntensityMap, specularColorMap } = material;
  return ior !== 1.5 || specularIntensity !== 1 || c.r !== 1 || c.g !== 1 || c.b !== 1 || specularIntensityMap !== null || specularColorMap !== null;
}
