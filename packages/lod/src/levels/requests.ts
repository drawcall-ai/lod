import type { Camera, Renderer } from "three/webgpu";
import { busy } from "./renderer.js";

/** The rounds a shadow map's request counts for, ten seconds at 60 fps: a light may redraw its map seldom. */
const SHADOW_ROUNDS = 600;

/** A camera's last request, the round it was made in, and whether it is a shadow map's. */
interface Request {
  levels: number;
  round: number;
  shadow: boolean;
}

/**
 * What the cameras rendering a Lod asked of it: per camera the levels it wants, and whether it still renders the Lod.
 * The renderer's updates of the Lod are counted in rounds: a round ends when a camera updates it a second time, so a
 * round holds one update by each camera that renders it once a frame, whatever their order. Shadow maps do not count.
 */
export class CameraRequests {
  /** The frame a camera, not a shadow map's, last updated the Lod in. */
  cameraFrame: number | null = null;
  /** The cameras still rendering the Lod (see `fresh`), and what they asked for. */
  private readonly requests = new Map<Camera, Request>();
  private round = 0;
  /** The cameras that updated the Lod in the round under way. */
  private readonly inRound = new Set<Camera>();

  constructor(
    /** The renderer drawing the Lod. */
    private readonly renderer: Renderer,
  ) {}

  /**
   * `camera`, a shadow map's when `shadow`, wants the levels of the bits `wanted`: note it, drop the cameras that
   * stopped rendering the Lod, and answer the renderer's frame.
   */
  set(camera: Camera, wanted: number, shadow: boolean): number {
    if (!shadow && busy(this.renderer)) this.count(camera);
    for (const [other, request] of this.requests) if (!this.fresh(request)) this.requests.delete(other);
    let request = this.requests.get(camera);
    if (!request) this.requests.set(camera, (request = { levels: 0, round: this.round, shadow }));
    request.round = this.round;
    const frame = this.renderer.info.frame;
    if (!shadow) this.cameraFrame = frame;
    request.levels = wanted;
    return frame;
  }

  /** Count a render with `camera` in the round under way, or the next. */
  private count(camera: Camera): void {
    if (this.inRound.has(camera)) {
      this.round++;
      this.inRound.clear();
    }
    this.inRound.add(camera);
  }

  /**
   * The bits of the levels wanted by the cameras still rendering the Lod (see `rendering`): each camera that renders
   * the scene once a frame counts, whatever their order, and one that stopped rendering it drops out.
   */
  needed(): number {
    let bits = 0;
    for (const request of this.requests.values()) if (this.fresh(request)) bits |= request.levels;
    return bits;
  }

  /** Whether `camera` still renders the Lod (see `fresh`). */
  rendering(camera: Camera): boolean {
    const request = this.requests.get(camera);
    return request !== undefined && this.fresh(request);
  }

  /**
   * Whether `request` still counts: made in the current or last round, or a shadow map's in the last SHADOW_ROUNDS.
   */
  private fresh(request: Request): boolean {
    return request.round >= this.round - (request.shadow ? SHADOW_ROUNDS : 1);
  }
}
