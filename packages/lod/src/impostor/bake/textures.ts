import type { NodeMaterial, TextureNode } from "three/webgpu";
import { context, float, materialColor, materialNormal, texture, vec4 } from "three/tsl";
import { isStandardNode } from "../../three.js";
import { textureMip } from "../../tsl.js";

/** Keep the cut-out sharp, but sample leaf colour, normal and roughness at the handoff footprint. */
export function filterTextures(material: NodeMaterial, bias: number, leaf: boolean): void {
  const cutOut = material.alphaTest > 0 || material.alphaTestNode !== null;
  const surface = leaf && cutOut && isStandardNode(material) && !material.colorNode ? material : null;
  const map = surface?.map;
  if (map) material.colorNode = vec4(materialColor.rgb, texture(map).level(float(0)).a);
  const sampling = {
    getTextureLevel: (node: TextureNode) => {
      const tex = node.value;
      if (node.uvNode || !tex.width || !tex.height) return null;
      if (cutOut && (!map || tex === surface?.alphaMap)) return float(0);
      // Two atlas texels span a pixel at the switch.
      return textureMip(tex).add(map ? bias + 1 : bias);
    },
  };
  material.contextNode = context(sampling);
  // Three resets the texture context when it builds normalView. Enter it inside the normal node.
  if (map && surface.normalMap && !surface.normalNode) surface.normalNode = materialNormal.context(sampling);
}
