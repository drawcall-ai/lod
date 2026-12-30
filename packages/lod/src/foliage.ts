import {
  Color,
  ConvertNode,
  MeshStandardNodeMaterial,
  PhysicalLightingModel,
  TSL,
  type ColorRepresentation,
  type Material,
  type MeshStandardNodeMaterialParameters,
  type Node,
  type NodeBuilder,
  type Object3D,
} from "three/webgpu";
import { Fn, dot, float, materialColor, materialReference, max, normalView, positionViewDirection, pow, saturate, vec3, vec4 } from "three/tsl";
import { isFoliage, isMesh, isShadowPass, isStandard } from "./three.js";
import { isNodeOf, textureMip } from "./tsl.js";

export interface FoliageParameters extends MeshStandardNodeMaterialParameters {
  /** Share of sunlight a leaf passes on to its shaded side (0–1); default 0.6. */
  translucency?: number;
  /** Colour of the transmitted light relative to the leaf's own; default #e4ff8a, as thin leaves glow yellow-green. */
  tint?: ColorRepresentation;
}

/**
 * A leaf material, lit with translucency: sunlight hitting the far side of a thin leaf shows on the near side, so
 * back-lit leaves glow instead of turning black. It rides on the direct-light term, so it is shadowed exactly like front
 * light. An impostor baked from it is lit alike.
 *
 * Its `colorNode` makes up for the coverage a cut-out `map` loses in smaller mips, which makes distant needles and leaves
 * vanish, in the view and in shadow maps alike; a material given an `alphaTest` gets `alphaToCoverage` too.
 */
export class Foliage extends MeshStandardNodeMaterial {
  readonly isFoliage = true;
  translucency = 0.6;
  readonly tint = new Color("#e4ff8a");
  /** The `colorNode` it makes, which a bake that reads the cut-out at full detail leaves out. */
  readonly _coverage = coverage(this);

  constructor(parameters: FoliageParameters = {}) {
    super();
    this.colorNode = this._coverage;
    this.setValues(parameters);
    if (parameters.alphaToCoverage === undefined) this.alphaToCoverage = this.alphaTest > 0;
  }

  override copy(source: Material): this {
    super.copy(source);
    // NodeMaterial.copy skips Material accessors, including the cutout threshold.
    this.alphaTest = source.alphaTest;
    // The source's reads the source's map.
    if (isFoliage(source) && source.colorNode === source._coverage) this.colorNode = this._coverage;
    return this;
  }

  override setupLightingModel(): PhysicalLightingModel {
    return new Translucent(tint.mul(translucency));
  }

  // The lighting model is no node: materials alike in their nodes would share a shader.
  override customProgramCacheKey(): string {
    return `${super.customProgramCacheKey()}|foliage`;
  }
}

// Read from the material being drawn, so that changing them needs no new shader.
const tint = vec3(new ConvertNode<"vec3">(materialReference("tint", "color"), "vec3"));
const translucency = float(new ConvertNode<"float">(materialReference("translucency", "float"), "float"));

/** `material`'s colour, its alpha raised by the mip a cut-out's map is read at. */
const coverage = (material: Foliage): Node<"vec4"> =>
  Fn((builder: NodeBuilder) => {
    const { map } = material;
    // A shadow pass multiplies the map's alpha by the colour's: there the colour is the boost alone.
    const base = isShadowPass(builder.material) ? vec4(1) : baseColor;
    if (!map || !(material.alphaTest > 0)) return base;
    if (!map.width || !map.height) throw new Error("@drawcall/lod: the leaves' map has no image to measure");
    return vec4(base.rgb, base.a.mul(max(textureMip(map), 0).mul(0.25).add(1)));
  })();

/** Turns every alpha-tested standard material under `root`, such as a loaded plant model's leaves, into `Foliage`. */
export function foliageModel(root: Object3D, options: Pick<FoliageParameters, "translucency" | "tint"> = {}): void {
  const made = new Map<Material, Foliage>();
  const swap = (material: Material): Material => {
    if (!isStandard(material) || !(material.alphaTest > 0)) return material;
    let leaf = made.get(material);
    if (!leaf) {
      made.set(material, (leaf = new Foliage(options).copy(material)));
      leaf.alphaToCoverage = true;
    }
    return leaf;
  };
  root.traverse((node) => {
    if (isMesh(node)) node.material = Array.isArray(node.material) ? node.material.map(swap) : swap(node.material);
  });
}

/**
 * A material's colour times its map, its alpha included: three's `materialColor`, which builds to a vec4 where the
 * material has a map, and to a vec3 (typed so) where not.
 */
const baseColor = Fn(() => {
  const base = vec4(1).toVar();
  base.assign(materialColor);
  return base;
})();

/**
 * How much of a direct light in `direction` shows through a leaf that passes all of it, `behind` the share arriving on its
 * far side: light scatters forward through the leaf, strongest when looking toward the sun.
 */
export const transmitted = (behind: Node<"float">, direction: Node<"vec3">): Node<"float"> =>
  behind.mul(
    pow(saturate(dot(positionViewDirection, direction.negate())), 3)
      .mul(0.65)
      .add(0.35),
  );

/** Three's lighting with the light a leaf passes on added: `passed` of it, by colour, × the surface's colour. */
class Translucent extends PhysicalLightingModel {
  constructor(private readonly passed: Node<"vec3">) {
    super();
  }

  override direct(input: Parameters<PhysicalLightingModel["direct"]>[0], builder: NodeBuilder): void {
    super.direct(input, builder);
    const { lightDirection, lightColor, reflectedLight } = input;
    const { directDiffuse } = reflectedLight;
    if (!isNodeOf(lightDirection, "vec3", builder) || !isNodeOf(directDiffuse, "vec3", builder))
      throw new Error("@drawcall/lod: three's direct light is not a direction and a sum");
    // Converted rather than asked its type: asked here, before its shadow is set up, three can answer a colour, keep
    // that, and write invalid WGSL for the shadow's vec4.
    const light = vec3(new ConvertNode<"vec3">(lightColor, "vec3"));
    const behind = saturate(dot(normalView, lightDirection).negate());
    directDiffuse.addAssign(transmitted(behind, lightDirection).mul(this.passed).mul(light).mul(TSL.diffuseContribution));
  }
}
