import { DataTexture, LinearFilter, LinearMipmapLinearFilter, NoColorSpace, SRGBColorSpace, type Texture } from "three/webgpu";
import { decodedMap } from "../../blocks/swap.js";
import { at } from "../../at.js";
import { isTexels, validateImpostor, type Impostor, type ImpostorLayer } from "../impostor.js";

/** `impostor`'s atlases as textures, one per map: an ImpostorMaterial's, freed with it. Throws unless `impostor` is usable. */
export function impostorTextures(impostor: Impostor): Texture[] {
  validateImpostor(impostor);
  return impostor.layers.map((layer, i) => {
    const texture = layerTexture(layer, impostor.size);
    const map = at(impostor.maps, i);
    texture.name = map;
    texture.colorSpace = map === "base" || map === "emissive" ? SRGBColorSpace : NoColorSpace;
    texture.minFilter = LinearMipmapLinearFilter;
    texture.magFilter = LinearFilter;
    return texture;
  });
}

/**
 * A `size`² texture of `layer`'s levels, which end at one texel per frame: a decoded layer's images as a decoded map,
 * which a Lod encodes to blocks as it draws it (see `encodeMaps`), a baked layer's texels as they are.
 */
function layerTexture(layer: ImpostorLayer, size: number): Texture {
  if (!isTexels(layer)) return decodedMap(layer);
  const mipmaps = layer.map((data, m) => ({ data, width: size >> m, height: size >> m }));
  const texture = new DataTexture(layer[0], size, size);
  texture.mipmaps = mipmaps;
  texture.generateMipmaps = false;
  texture.needsUpdate = true;
  return texture;
}
