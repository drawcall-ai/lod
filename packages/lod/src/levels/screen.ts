import { Vector3, type Camera } from "three/webgpu";

// How tall things are on a camera's screen.

/** How a camera measures heights: from where, and pixels per unit of subtense (perspective) or of size (orthographic). */
export interface Screen {
  readonly eye: Vector3;
  ortho: boolean;
  scale: number;
}

/** `camera`'s screen at `height`, the one it draws at, into `out`. */
export function screenOf(camera: Camera, height: number, out: Screen = { eye: new Vector3(), ortho: false, scale: 0 }): Screen {
  const projection = camera.projectionMatrix.elements;
  out.ortho = projection[15] === 1;
  out.scale = ((projection[5] ?? 0) * height) / 2;
  out.eye.setFromMatrixPosition(camera.matrixWorld);
  return out;
}
