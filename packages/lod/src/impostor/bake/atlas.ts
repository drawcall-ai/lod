import type { ImpostorMap } from "../impostor.js";
import type { BakedMip } from "./sheet.js";

// Typed-array reads below are in bounds; their `?? 0` only answers noUncheckedIndexedAccess.

/**
 * One mip of the atlas being baked, as the GPU averaged it (see `bakeAtlas`): one RGBA8 layer per map, base's alpha the
 * texel's coverage. The bake stores the normals two ways (see its materials): the maps hold the surface's own normals,
 * `turned` the shading normals turned toward the camera, each with the share of the surface that shades with the
 * normal rather than its opposite (in orm.a). One way serves the whole impostor, as texels filtered together must mean
 * the same thing. Texels containing leaves use the same result in both slots (see the sheet resolver).
 */
export class ImpostorAtlasMip {
  readonly size: number;
  readonly layers: Uint8Array[];
  readonly turned: Uint8Array;

  constructor(
    readonly maps: readonly ImpostorMap[],
    readonly frames: number,
    readonly cell: number,
    { layers, turned }: BakedMip,
  ) {
    this.size = frames * cell;
    this.layers = layers;
    this.turned = turned;
  }

  private layer(map: ImpostorMap): Uint8Array {
    const layer = this.layers[this.maps.indexOf(map)];
    if (!layer) throw new Error(`ImpostorAtlasMip: no ${map} layer`);
    return layer;
  }

  /** Whether any texel of any frame was covered. */
  covered(): boolean {
    const base = this.layer("base");
    for (let i = 3; i < base.length; i += 4) if (base[i]) return true;
    return false;
  }

  /**
   * How far each way's normals agree, summed over the texels by coverage: the lengths of the averaged normals, which
   * averaging normals that point every which way shortens.
   */
  agreement(): { own: number; turned: number } {
    const base = this.layer("base");
    const own = this.layer("normalDepth");
    const length = (layer: Uint8Array, i: number) =>
      Math.hypot(((layer[i] ?? 0) / 255) * 2 - 1, ((layer[i + 1] ?? 0) / 255) * 2 - 1, ((layer[i + 2] ?? 0) / 255) * 2 - 1);
    const sum = { own: 0, turned: 0 };
    for (let i = 0; i < base.length; i += 4) {
      const cover = (base[i + 3] ?? 0) / 255;
      if (cover === 0) continue;
      sum.own += cover * length(own, i);
      sum.turned += cover * length(this.turned, i);
    }
    return sum;
  }

  /** Select the normals and pack the channels together that will share a compression block. */
  pack(turned: boolean, split: boolean): void {
    if (!turned && !split) return;
    const normalDepth = this.layer("normalDepth");
    const orm = this.layer("orm");
    const source = turned ? this.turned : normalDepth;
    for (let i = 0; i < this.turned.length; i += 4) {
      const y = source[i + 1] ?? 0;
      const front = (turned ? this.turned : orm)[i + 3] ?? 0;
      normalDepth[i] = source[i] ?? 0;
      normalDepth[i + 1] = split ? front : y;
      normalDepth[i + 2] = source[i + 2] ?? 0;
      orm[i + 3] = split ? y : front;
    }
  }
}

/** The coverage-weighted mean of the top mip's `specular` (RGBA floats per texel: F0 RGB, then F90) over `top`. */
export function meanSpecular(specular: Float32Array, top: ImpostorAtlasMip): [number, number, number, number] {
  const base = top.layers[top.maps.indexOf("base")];
  if (!base) throw new Error("meanSpecular: no base layer");
  const sum = [0, 0, 0, 0];
  let coverage = 0;
  for (let t = 0; t < top.size * top.size; t++) {
    const cover = (base[t * 4 + 3] ?? 0) / 255;
    if (cover === 0) continue;
    for (let k = 0; k < 4; k++) sum[k] = (sum[k] ?? 0) + cover * (specular[t * 4 + k] ?? 0);
    coverage += cover;
  }
  if (coverage === 0) throw new Error("meanSpecular: nothing was covered");
  const [r = 0, g = 0, b = 0, f90 = 0] = sum.map((v) => v / coverage);
  return [r, g, b, f90];
}
