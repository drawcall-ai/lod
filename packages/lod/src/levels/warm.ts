import type { Object3D, Renderer } from "three/webgpu";

// Building what an arriving level draws with before it draws: its meshes join the scene drawing no instances, so every
// render that will draw them, shadow maps and post-processing included, builds their shaders and pipelines for itself.
// three r187 skips a draw whose pipeline is not ready, so these pipelines can be made asynchronously.

/** How long one frame's renders may build for, in ms: a draw begun within it ends its build. Draws already built are free. */
const FRAME_BUILD = 8;

/** The draws of meshes being warmed. */
export class Warming {
  /** Whether a draw since the last `take` still waited for its turn or its pipeline. */
  waiting = false;
  /** Why a draw could not be built. */
  failure: { error: unknown } | null = null;

  constructor(readonly meshes: readonly Object3D[]) {
    for (const mesh of meshes) {
      warmings.set(mesh, this);
      // The instances may be out of every camera's sight.
      mesh.frustumCulled = false;
    }
  }

  /** Whether every draw since the last call was ready. */
  take(): boolean {
    const ready = !this.waiting;
    this.waiting = false;
    return ready;
  }

  /** Draw the meshes as any others from now on. */
  end(): void {
    for (const mesh of this.meshes) {
      warmings.delete(mesh);
      mesh.frustumCulled = true;
    }
  }
}

const warmings = new WeakMap<Object3D, Warming>();
const warmed = new WeakSet<Renderer>();

type Draw = (object: Object3D, ...rest: unknown[]) => unknown;
interface Pipelines {
  getForRender(object: object, promises?: Promise<unknown>[] | null): object;
  isReady(object: object): boolean;
}
const isDraw = (value: unknown): value is Draw => typeof value === "function";
const isPipelines = (value: unknown): value is Pipelines =>
  typeof value === "object" && value !== null && isDraw(Reflect.get(value, "getForRender")) && isDraw(Reflect.get(value, "isReady"));

/** Whether r187's backend noted that `pipeline` failed to compile, which it otherwise only logs. */
function failed(renderer: Renderer, pipeline: object): boolean {
  const get: unknown = Reflect.get(renderer.backend, "get");
  if (!isDraw(get)) throw new Error("Lod: three's backend keeps no pipeline data (lod mirrors three r187)");
  const data: unknown = Reflect.apply(get, renderer.backend, [pipeline]);
  return typeof data === "object" && data !== null && Reflect.get(data, "error") === true;
}

/**
 * Have `renderer` make the pipelines of meshes being warmed asynchronously, within `FRAME_BUILD` a frame. Wraps r187's
 * `_renderObjectDirect`, which draws one object, and `_pipelines.getForRender`, which makes its pipeline: no public API
 * makes a pipeline asynchronously as it renders.
 */
export function warmIn(renderer: Renderer): void {
  if (warmed.has(renderer)) return;
  const draw: unknown = Reflect.get(renderer, "_renderObjectDirect");
  const pipelines: unknown = Reflect.get(renderer, "_pipelines");
  if (!isDraw(draw) || !isPipelines(pipelines)) throw new Error("Lod: three's renderer draws in another way (lod mirrors three r187)");
  warmed.add(renderer);
  let current: Warming | null = null;
  let frame = -1;
  let spent = 0;
  /** Whether the draw under way found its pipeline not ready. */
  let building = false;
  const get = pipelines.getForRender;
  pipelines.getForRender = (object, promises = null) => {
    if (!current) return get.call(pipelines, object, promises);
    const pipeline = get.call(pipelines, object, []);
    if (!pipelines.isReady(object)) current.waiting = building = true;
    if (failed(renderer, pipeline)) throw new Error("Lod: render pipeline compilation failed");
    return pipeline;
  };
  const warmingDraw: Draw = (object, ...rest) => {
    const warming = warmings.get(object) ?? null;
    if (!warming && !current) return draw.call(renderer, object, ...rest);
    if (warming?.failure) return;
    if (renderer.info.frame !== frame) {
      frame = renderer.info.frame;
      spent = 0;
    }
    if (warming && spent >= FRAME_BUILD) {
      warming.waiting = true;
      return;
    }
    // A shadow map draws within the draw that first receives it.
    const outer = current;
    const start = performance.now();
    current = warming;
    building = false;
    try {
      draw.call(renderer, object, ...rest);
    } catch (error) {
      if (!warming) throw error;
      // A throw would leave the render half done.
      warming.failure = { error };
    } finally {
      current = outer;
      if (building) spent += performance.now() - start;
      building = false;
    }
  };
  Reflect.set(renderer, "_renderObjectDirect", warmingDraw);
}
