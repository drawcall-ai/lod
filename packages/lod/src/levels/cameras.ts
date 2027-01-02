import { Vector2, Vector4, type Camera, type Renderer } from "three/webgpu";
import { busy, drawnTarget } from "./renderer.js";

const viewport = new Vector4();
const canvas = new Vector2();

/**
 * The height `renderer` draws at now, which levels are chosen at: CSS pixels on the canvas, so that a high-density
 * screen picks the levels a standard one does and pays for its extra pixels only in fill; pixels in a render target,
 * except one the canvas's size, which stands in for it (a post-processing target); pixels in the output target, as a
 * headset's layer (one eye's height) is; in a shadow pass, the map's texels.
 */
function drawingHeight(renderer: Renderer, shadow: boolean): number | null {
  const active = drawnTarget(renderer);
  if (shadow) return active ? active.height : null;
  if (!active) return renderer.getViewport(viewport).w;
  const standsIn = active !== renderer.getOutputRenderTarget() && active.height === renderer.getDrawingBufferSize(canvas).y;
  return active.viewport.w / (standsIn ? renderer.getPixelRatio() : 1);
}

/** The height each camera draws a Lod at. */
export class CameraHeights {
  private readonly heights = new WeakMap<Camera, number>();

  /**
   * The height `camera` draws at, measured from `renderer` while it renders (see `drawingHeight`), else the last it
   * drew at; before it drew, the canvas's.
   */
  of(camera: Camera, renderer: Renderer, shadow: boolean): number {
    const height = busy(renderer) ? drawingHeight(renderer, shadow) : null;
    if (height !== null) this.heights.set(camera, height);
    return this.heights.get(camera) ?? renderer.getSize(canvas).y;
  }
}
