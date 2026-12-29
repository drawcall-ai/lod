import { Color, DoubleSide, FrontSide, MeshStandardNodeMaterial, Vector2, type Material, type Texture } from "three/webgpu";

const baked = new WeakSet<Material>();
export const isBaked = (material: Material): material is MeshStandardNodeMaterial => baked.has(material);

/** What a baked level's material draws. */
export interface BakedMaps {
  /** sRGB base colour, its alpha cut out where `cutout` */
  map: Texture;
  normalMap: Texture;
  /** The scale three's tangents take the normal map at: GLTFLoader turns a glTF normal map's green to them. */
  normalScale?: Vector2;
  /** occlusion, roughness and metalness, in glTF's channel order */
  orm: Texture;
  /** the glow: an sRGB map and the intensity that scales it */
  glow: { map: Texture; intensity: number } | null;
  cutout: boolean;
  doubleSided: boolean;
}

/** A baked level's material: glTF's metallic-roughness material of its maps, each filtered anisotropically. */
export function bakedMaterial({ map, normalMap, normalScale = new Vector2(1, 1), orm, glow, cutout, doubleSided }: BakedMaps): MeshStandardNodeMaterial {
  for (const texture of [map, normalMap, orm, glow?.map]) if (texture) texture.anisotropy = 4;
  const material = new MeshStandardNodeMaterial({
    map,
    normalMap,
    normalScale,
    aoMap: orm,
    roughnessMap: orm,
    metalnessMap: orm,
    roughness: 1,
    metalness: 1,
    // The glow adds as it is, as three adds an emissive map.
    ...(glow && { emissiveMap: glow.map, emissive: new Color(1, 1, 1), emissiveIntensity: glow.intensity }),
    alphaTest: cutout ? 0.5 : 0,
    side: doubleSided ? DoubleSide : FrontSide,
  });
  baked.add(material);
  return material;
}
