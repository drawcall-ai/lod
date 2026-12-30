import { Vector2 } from "three/webgpu";
import type { Lod } from "../lod.js";
import { isLod } from "../three.js";
import { WIND, type Breeze } from "./sway.js";

export interface WindOptions {
  /** Horizontal world-space X/Z direction; normalized on assignment. Default [1, 0]. */
  direction?: readonly [number, number];
  /** Oscillations per second; default 0.25. */
  speed?: number;
  /** Apply wind to shadow casters. Set false to cast from the rest pose. Default true. */
  animateShadows?: boolean;
}

export interface SwayOptions {
  /** How far sideways the source's farthest point above or below the anchor moves at most, in the Lod's units. */
  amplitude: number;
  /**
   * The height that stays still, in an instance's space; default the source's lowest point, as of a plant standing on the
   * ground. Give the ground's for one whose roots reach below it, and the top for what hangs.
   */
  anchorY?: number;
}

/**
 * A shared GPU breeze: an affine sway of Lods, fixed at one height and linear away from it. Apply it once
 * to each Lod before its first render, then set `time` once before rendering each frame. All levels, those arriving
 * later too, their shadows and clones of the Lod share the motion.
 *
 * Instances derive their phase from their world position, so slot sorting never changes it. The breeze follows the
 * instance's horizontal plane; upright trees with different rotations still follow the same world direction.
 *
 * Bounds cover strength 0..1. Tangent-space normal maps are supported (tangents do not sway); object-space ones are not.
 */
export class Wind {
  private readonly breeze: Breeze;

  constructor({ direction = [1, 0], speed = 0.25, animateShadows = true }: WindOptions = {}) {
    this.breeze = { time: 0, speed, strength: 1, direction: new Vector2(), animateShadows };
    this.direction = direction;
    this.speed = speed;
  }

  /** Shared animation time in seconds; update once per frame, before any render pass. */
  get time(): number {
    return this.breeze.time;
  }
  set time(value: number) {
    finite(value, "time");
    this.breeze.time = value;
  }

  /** Oscillations per second; zero freezes the time-dependent part of the phase. */
  get speed(): number {
    return this.breeze.speed;
  }
  set speed(value: number) {
    nonnegative(value, "speed");
    this.breeze.speed = value;
  }

  /** Global amplitude multiplier in [0, 1]. Zero draws the rest pose, with the wind shader. */
  get strength(): number {
    return this.breeze.strength;
  }
  set strength(value: number) {
    nonnegative(value, "strength");
    if (value > 1) throw new Error("Wind: strength must be in [0, 1]");
    this.breeze.strength = value;
  }

  get direction(): readonly [number, number] {
    const { x, y } = this.breeze.direction;
    return [x, y];
  }
  set direction([x, z]: readonly [number, number]) {
    finite(x, "direction.x");
    finite(z, "direction.z");
    if (Math.hypot(x, z) === 0) throw new Error("Wind: direction must be nonzero");
    this.breeze.direction.set(x, z).normalize();
  }

  /** Sway `lod`, before it first renders. */
  apply(lod: Lod, { amplitude, anchorY }: SwayOptions): void {
    if (!isLod(lod)) throw new Error("Wind: apply to a Lod");
    nonnegative(amplitude, "amplitude");
    if (anchorY !== undefined) finite(anchorY, "anchorY");
    lod[WIND](this.breeze, amplitude, anchorY);
  }
}

function finite(value: number, name: string): void {
  if (!Number.isFinite(value)) throw new Error(`Wind: ${name} must be finite`);
}

function nonnegative(value: number, name: string): void {
  finite(value, name);
  if (value < 0) throw new Error(`Wind: ${name} must be nonnegative`);
}
