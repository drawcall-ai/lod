import {
  ClampToEdgeWrapping,
  LinearFilter,
  LinearMipmapLinearFilter,
  LinearMipmapNearestFilter,
  MirroredRepeatWrapping,
  NearestFilter,
  NearestMipmapLinearFilter,
  NearestMipmapNearestFilter,
  RepeatWrapping,
  type Texture,
} from "three/webgpu";
import { boolean, fail, integer, number, numbers, string } from "./fields.js";

// How a material samples a map, beside its texels: what a stored map keeps of the map it stores.

/** How a material samples `map`, beside its texels. */
export function samplingOf(map: Texture) {
  if (map.matrixAutoUpdate) map.updateMatrix();
  return {
    name: map.name,
    colorSpace: map.colorSpace,
    wrapS: map.wrapS,
    wrapT: map.wrapT,
    magFilter: map.magFilter,
    minFilter: map.minFilter,
    anisotropy: map.anisotropy,
    channel: map.channel,
    offset: map.offset.toArray(),
    repeat: map.repeat.toArray(),
    center: map.center.toArray(),
    rotation: map.rotation,
    matrixAutoUpdate: map.matrixAutoUpdate,
    matrix: map.matrix.toArray(),
  };
}

export function applySampling(map: Texture, meta: Record<string, unknown>): void {
  map.name = string(meta.name);
  map.colorSpace = string(meta.colorSpace);
  map.wrapS = wrapping(meta.wrapS);
  map.wrapT = wrapping(meta.wrapT);
  map.magFilter = magnification(meta.magFilter);
  map.minFilter = minification(meta.minFilter);
  map.anisotropy = number(meta.anisotropy);
  map.channel = integer(meta.channel);
  map.offset.fromArray(numbers(meta.offset, 2));
  map.repeat.fromArray(numbers(meta.repeat, 2));
  map.center.fromArray(numbers(meta.center, 2));
  map.rotation = number(meta.rotation);
  map.matrixAutoUpdate = boolean(meta.matrixAutoUpdate);
  map.matrix.fromArray(numbers(meta.matrix, 9));
}

/** Give `to` the sampling of `from`: its colour space, wrapping, filters, transform and UV channel. */
export function sampleLike(to: Texture, from: Texture): void {
  applySampling(to, samplingOf(from));
  to.userData = from.userData;
}

const WRAPPINGS = [RepeatWrapping, ClampToEdgeWrapping, MirroredRepeatWrapping] as const;
const MAGNIFICATIONS = [NearestFilter, LinearFilter] as const;
const MINIFICATIONS = [
  NearestFilter,
  NearestMipmapNearestFilter,
  NearestMipmapLinearFilter,
  LinearFilter,
  LinearMipmapNearestFilter,
  LinearMipmapLinearFilter,
] as const;
const wrapping = (value: unknown) => WRAPPINGS.find((known) => known === value) ?? fail("invalid wrapping");
const magnification = (value: unknown) => MAGNIFICATIONS.find((known) => known === value) ?? fail("invalid filter");
const minification = (value: unknown) => MINIFICATIONS.find((known) => known === value) ?? fail("invalid filter");
