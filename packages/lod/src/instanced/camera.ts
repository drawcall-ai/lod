import { Frustum, Matrix4, type Camera, type Vector3 } from "three/webgpu";
import { isArrayCamera } from "../three.js";
import type { d } from "typegpu";
import type { EncodedLevels } from "../levels/index.js";
import type { DrawLevels } from "../levels/draw.js";
import { screenOf } from "../levels/screen.js";

// What a Lod works out per camera on the CPU: the camera in its space, and the levels whose meshes draw.

/** A camera in a Lod's space (see `localCamera`). */
export interface LocalCamera {
  levels: d.Infer<typeof DrawLevels>;
  eye: Vector3;
  /** Pixels per unit of subtense (or of size, orthographic). */
  scale: number;
  ortho: boolean;
}

/** The level loading state levelsToDraw reads (see LodLevelLoadManager). */
export interface Loading {
  loaded: number;
  before: number;
  progress: number;
}

const inverse = new Matrix4();

/**
 * `camera`, drawing into a target `height` pixels tall (see screenOf), in the space of `space`, a Lod's world matrix:
 * the levels of `encoded` as levelsToDraw reads them for it, `forced` drawn alone if not null, where it looks from and
 * its pixels per unit, `quality` times what it measures.
 */
export function localCamera(camera: Camera, height: number, space: Matrix4, encoded: EncodedLevels, forced: number | null, quality: number): LocalCamera {
  const screen = screenOf(camera, height);
  // Checked before anything reads the thresholds.
  const levels = encoded.get(forced, !screen.ortho);
  const eye = screen.eye.applyMatrix4(inverse.copy(space).invert());
  // Heights are measured in the Lod's space: an orthographic camera's size scales with it.
  const scale = screen.scale * quality * (screen.ortho ? space.getMaxScaleOnAxis() : 1);
  return { levels, eye, scale, ortho: screen.ortho };
}

/**
 * The levels whose meshes draw for a camera seeing instances of the heights `seen`, with what is loaded: those
 * levelsToDraw draws at such a height with the levels of `loaded`, and while an arrival is under way those of `before`
 * too, as levelsToDraw draws only what one or the other draws until the arrival ends; `fading`, those of them that can
 * draw with a fade; and `only`, the bit of the one level they all draw without a fade while no arrival is under way,
 * else 0.
 */
export function shownBy(
  seen: readonly (readonly [number, number])[],
  levels: LocalCamera["levels"],
  encoded: EncodedLevels,
  { loaded, before, progress }: Loading,
) {
  const arriving = progress < 1 && before !== loaded;
  const now = encoded.heights(levels, loaded);
  const then = arriving ? encoded.heights(levels, before) : null;
  let shown = 0;
  let fading = 0;
  // What every range draws.
  let common = seen.length > 0 ? ~0 : 0;
  for (const [shortest, tallest] of seen) {
    const drawn = now.drawnIn(shortest, tallest) | (then?.drawnIn(shortest, tallest) ?? 0);
    shown |= drawn;
    common &= drawn;
    // Not one level alone: drawnIn holds a fading level's finer neighbour too.
    if (arriving || (levels.fades === 1 && (drawn & (drawn - 1)) !== 0)) fading |= drawn;
  }
  const only = fading === 0 && common === shown && (shown & (shown - 1)) === 0 ? shown : 0;
  return { shown, fading, only };
}

const projection = new Matrix4();
/**
 * Set `frustum` to `camera`'s in the space of `space`, a world matrix, and return it. A headset's camera, as
 * three r187 makes it, is a stereo camera of two eyes with its left eye's pose and projection: its frustum is the one
 * both eyes see. The eyes look the same way side by side and differ in their outer sides, so the left eye's frustum
 * with the right eye's right side holds both. Any other camera, stereo ones included, culls with its own frustum.
 */
export function frustumIn(frustum: Frustum, camera: Camera, space: Matrix4): Frustum {
  const [left, right, ...more] = isArrayCamera(camera) ? camera.cameras : [];
  const headset = left && right && more.length === 0 && left.projectionMatrix.equals(camera.projectionMatrix) && left.matrixWorld.equals(camera.matrixWorld);
  if (!headset) return frustumOf(frustum, camera, space);
  const [leftEyeRight] = frustumOf(frustum, left, space).planes;
  const [rightEyeRight] = frustumOf(rightFrustum, right, space).planes;
  if (!leftEyeRight || !rightEyeRight) throw new Error("Lod: three's frustum has no planes");
  leftEyeRight.copy(rightEyeRight);
  return frustum;
}

const rightFrustum = new Frustum();

/** Set `frustum` to `camera`'s in the space of `space`, and return it. Its first plane is the right side. */
function frustumOf(frustum: Frustum, camera: Camera, space: Matrix4): Frustum {
  projection.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).multiply(space);
  return frustum.setFromProjectionMatrix(projection, camera.coordinateSystem, camera.reversedDepth);
}
