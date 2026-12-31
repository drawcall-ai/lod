import { Box3, Sphere, Vector2, Vector3 } from "three/webgpu";
import { levelBox, measureLevels } from "../levels/bounds.js";
import type { LodLevel } from "../levels/index.js";
import type { Breeze, Sway } from "../wind/sway.js";

/** One instance of a Lod as its levels measure it, in its own space: what heights, bounds and fades are measured by. */
export class InstanceShape {
  /** The source's sphere, which heights are measured by. */
  readonly source = new Sphere();
  /** Around every level, unloaded ones included. */
  readonly rest = new Sphere();
  /** The source's radius padded for sway, where fades and shadow casters are cut off (see `wind`). */
  fadeRadius = 0;
  /** The diagonal of every level's box: how much a cluster's box shows of its instances' scale. */
  readonly extent: number = 0;
  /** Every level's box. */
  private readonly envelope = new Box3();
  /** The box of the first level that draws something: whose height sways. */
  private readonly swaying = new Box3();
  /** How it sways, once a Wind is applied. */
  sway: Sway | null = null;
  /** How far levels sway beyond `rest`. */
  private swayReach = 0;

  /** The shape of `inputs`, the levels given; none without levels. */
  constructor(inputs: readonly LodLevel[]) {
    if (inputs.length === 0) return;
    const placed = measureLevels(inputs, "Lod");
    this.source.copy(placed);
    this.rest.copy(placed);
    this.fadeRadius = placed.radius;
    for (const input of inputs) {
      const box = levelBox(input);
      if (this.swaying.isEmpty()) this.swaying.copy(box);
      this.envelope.union(box);
    }
    // Metadata includes levels not loaded, so later arrivals cannot pass the envelope.
    if (this.envelope.isEmpty()) return;
    this.extent = this.envelope.getSize(new Vector3()).length();
    const { center } = this.rest;
    const { min, max } = this.envelope;
    this.rest.radius = Math.max(
      this.rest.radius,
      Math.hypot(
        Math.max(Math.abs(min.x - center.x), Math.abs(max.x - center.x)),
        Math.max(Math.abs(min.y - center.y), Math.abs(max.y - center.y)),
        Math.max(Math.abs(min.z - center.z), Math.abs(max.z - center.z)),
      ),
    );
  }

  /** The radius around the source's centre that every level and its sway stay within. */
  get reach(): number {
    return this.rest.radius + this.swayReach;
  }

  /** How far from the instance's origin every level and its sway reach. */
  get originReach(): number {
    return this.rest.center.length() + this.reach;
  }

  /** Sway in `breeze`, still at `anchorY` and by up to `amplitude` at the source's farthest height from it. */
  wind(breeze: Breeze, amplitude: number, anchorY = this.swaying.min.y): void {
    const { min, max } = this.swaying;
    const height = Math.max(max.y - anchorY, anchorY - min.y);
    if (!(height > 0)) throw new Error("Wind: the Lod's source has no height to sway over");
    const slope = amplitude / height;
    this.sway = { breeze, amplitude, shape: new Vector2(slope, anchorY) };
    this.fadeRadius = this.source.radius + amplitude;
    // Taller or offset levels sway farther than the source.
    this.swayReach = slope * Math.max(Math.abs(this.envelope.min.y - anchorY), Math.abs(this.envelope.max.y - anchorY));
  }
}
