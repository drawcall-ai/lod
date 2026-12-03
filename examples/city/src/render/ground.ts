import * as THREE from "three/webgpu";
import {
  Fn,
  If,
  color,
  dFdx,
  dFdy,
  float,
  length,
  luminance,
  max,
  min,
  mix,
  normalMap,
  positionWorld,
  smoothstep,
  texture,
  uv,
  vec2,
  vec3,
  vec4,
} from "three/tsl";
import { LAWN_COLOR } from "../world/land.ts";
import { EXTENT } from "../world/terrain.ts";
import type { Textures } from "./materials.ts";

/**
 * The metres of ground a screen pixel spans over which the detail maps fade to their mean colour and flat normal, chosen
 * by eye on a Quest; past it they are not sampled at all.
 */
const DETAIL_FADE = [0.04, 0.16] as const;

/** RGB holds the local ground tint and alpha the share of bare earth. */
export function groundColor(land: THREE.Texture, xz: THREE.Node<"vec2">) {
  return texture(land, xz.div(2 * EXTENT).add(0.5));
}

/**
 * The ground: the land's tint, varied at large scale by an aerial photograph and up close by grass or soil maps. Those
 * are sampled only where they still show (most of the ground in a wide view lies past that), and only those of the
 * surface a point has (fields and lawns meet only along their edges).
 */
export function terrain(textures: Textures, land?: THREE.Texture): THREE.MeshStandardNodeMaterial {
  const material = new THREE.MeshStandardNodeMaterial({ name: "terrain", roughness: 1 });
  const parcel = land ? groundColor(land, positionWorld.xz) : vec4(color(LAWN_COLOR), 0);
  const sets = [
    { share: parcel.a.oneMinus(), diff: textures.get("leafy_grass", "diff"), nor: textures.get("leafy_grass", "nor"), mean: vec3(0.32, 0.23, 0.1) },
    { share: parcel.a, diff: textures.get("farm_soil", "diff"), nor: textures.get("farm_soil", "nor"), mean: vec3(0.1, 0.05, 0.021) },
  ];
  // Colour relative to each photograph's mean linear colour keeps the parcel's tint as the maps mip down.
  const ratio = detail(sets, (set, sample) => sample(set.diff).rgb.div(set.mean), vec3(1));
  const bump = detail(sets, (set, sample) => sample(set.nor).xyz, vec3(0.5, 0.5, 1));
  const aerial = texture(textures.get("aerial_grass_rock", "diff"), uv().div(96));
  material.colorNode = parcel.rgb.mul(ratio).mul(mix(float(1), luminance(aerial.rgb).div(0.126), 0.55));
  material.normalNode = normalMap(bump, vec2(0.55));
  return material;
}

interface DetailSet {
  /** How much of the ground at a point this set covers (0–1). */
  share: THREE.Node<"float">;
  diff: THREE.Texture;
  nor: THREE.Texture;
  mean: THREE.Node<"vec3">;
}

/**
 * The sets' `read` blended by their shares, faded to `neutral` as the metres of ground a pixel spans grow past `DETAIL_FADE`;
 * past that, and for a set of no share, nothing is sampled.
 */
function detail(
  sets: DetailSet[],
  read: (set: DetailSet, sample: (map: THREE.Texture) => THREE.Node<"vec4">) => THREE.Node<"vec3">,
  neutral: THREE.Node<"vec3">,
): THREE.Node<"vec3"> {
  return Fn(() => {
    // Derivatives and shares are taken where every pixel runs: inside the branches the maps sample with them.
    const xz = uv();
    const dx = dFdx(xz).toVar();
    const dy = dFdy(xz).toVar();
    const shared = sets.map((set) => ({ set, share: set.share.toVar() }));
    // the footprint, in metres, the sampler picks a mip for: its minor axis, or its major one over the anisotropy
    const anisotropy = Math.max(...sets.map((set) => set.diff.anisotropy));
    const footprint = max(min(length(dx), length(dy)), max(length(dx), length(dy)).div(anisotropy));
    const fade = smoothstep(DETAIL_FADE[0], DETAIL_FADE[1], footprint);
    const value = vec3(neutral).toVar();
    If(fade.lessThan(1), () => {
      const sum = vec3(0).toVar();
      for (const { set, share } of shared)
        If(share.greaterThan(0), () => {
          // given a uv, texture() leaves map.repeat out: the uv, in metres, and its gradients take it here
          const tiled = (map: THREE.Texture) => {
            const repeat = vec2(map.repeat.x, map.repeat.y);
            return texture(map, xz.mul(repeat)).grad(dx.mul(repeat), dy.mul(repeat));
          };
          sum.addAssign(read(set, tiled).mul(share));
        });
      value.assign(mix(sum, neutral, fade));
    });
    return value;
  })();
}
