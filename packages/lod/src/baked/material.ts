import { MeshStandardNodeMaterial, PhysicalLightingModel, type NodeBuilder, type Node, type Texture } from "three/webgpu";
import { materialReference } from "three/tsl";
import { contextNode, isNodeOf } from "../tsl.js";

/**
 * A baked level's material. Its glass adds `throughMap`, the baked response to the sky of what lies behind it, scaled by
 * the scene's indirect light (ambient, hemisphere and probe lights, and the environment); direct light does not reach
 * it. What glows is in the emissive map.
 */
export class BakedMaterial extends MeshStandardNodeMaterial {
  throughMap: Texture | null = null;

  override setupLightingModel(): PhysicalLightingModel {
    // By reference, as three reads its own maps, so that the map a level's blocks replace it with draws.
    return this.throughMap ? new ThroughLighting(materialReference("throughMap", "texture")) : super.setupLightingModel();
  }

  override copy(source: BakedMaterial): this {
    super.copy(source);
    this.throughMap = source.throughMap;
    return this;
  }
}

/** Physical lighting, with what shows through glass reflecting the indirect light diffusely as well. */
class ThroughLighting extends PhysicalLightingModel {
  /** `through`: the throughMap's texel at each fragment */
  constructor(private readonly through: Node) {
    super();
  }

  override indirect(builder: NodeBuilder): void {
    super.indirect(builder);
    const term = (...path: string[]): Node<"vec3"> => {
      const node = contextNode(builder, ...path);
      if (!isNodeOf(node, "vec3", builder)) throw new Error(`@drawcall/lod: three's lighting has no vec3 ${path.join(".")}`);
      return node;
    };
    const { through } = this;
    if (!isNodeOf(through, "vec4", builder)) throw new Error("@drawcall/lod: a BakedMaterial's throughMap is no texture");
    term("reflectedLight", "indirectDiffuse").addAssign(through.rgb.mul(term("irradiance").add(term("iblIrradiance"))).div(Math.PI));
  }
}
