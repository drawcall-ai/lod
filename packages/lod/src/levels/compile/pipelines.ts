import type { Material, Mesh, Object3D, Renderer } from "three/webgpu";
import type { RenderContext } from "./contexts.js";
import { frame } from "./frame.js";

interface Pipelines {
  getForRender(object: object, promises?: Promise<unknown>[] | null): unknown;
}

const isPipelines = (value: unknown): value is Pipelines =>
  typeof value === "object" && value !== null && typeof Reflect.get(value, "getForRender") === "function";

/** A compile `compileMesh` runs: its mesh, the render context it compiles for once taken, and why a pipeline failed. */
interface Compiling {
  mesh: Object3D;
  context: unknown;
  failure: { error: unknown } | null;
}

/** The compiles `compileMesh` runs now. */
const compiling = new Set<Compiling>();

/**
 * r187 caches a pipeline before it finishes, but a compile reusing it receives none of its promises. Share that
 * pipeline's readiness, not the readiness of every earlier level: wrap r187's `_pipelines.getForRender`, as no public
 * API tells when a cached pipeline is ready. Installed once per renderer, by its Compiler. The adapter
 * follows the renderer's pipeline cache lifetime; pending entries disappear on success or failure and otherwise hold no
 * completed pipelines.
 */
export function sharePipelines(renderer: Renderer): void {
  const pipelines: unknown = Reflect.get(renderer, "_pipelines");
  if (!isPipelines(pipelines)) throw new Error("Lod: three's renderer keeps no render pipelines (lod mirrors three r187)");
  const get = pipelines.getForRender;
  const pending = new WeakMap<object, Promise<void>>();
  pipelines.getForRender = (object, promises) => {
    const before = promises?.length ?? 0;
    const pipeline = get.call(pipelines, object, promises);
    if (!promises) return pipeline;
    if (typeof pipeline !== "object" || pipeline === null) throw new Error("Lod: three returned no render pipeline");
    let ready = pending.get(pipeline);
    if (!ready) {
      ready = pipelineReady(renderer, pipeline, promises.slice(before));
      pending.set(pipeline, ready);
      const clear = () => pending.delete(pipeline);
      void ready.then(clear, clear);
    }
    // three's compileAsync may yield a frame before it handles a draw's pipelines, so their promises never reject: a
    // failure goes to the compile of the draw's mesh and render context, which throws it once it ends (see `compileMesh`).
    const drawn: unknown = Reflect.get(object, "object");
    const context: unknown = Reflect.get(object, "context");
    promises.push(
      ready.catch((error: unknown) => {
        for (const compile of compiling) if (compile.mesh === drawn && compile.context === context) compile.failure = { error };
      }),
    );
    return pipeline;
  };
}

/**
 * A cached pipeline may have been started by the host before the adapter was installed: wait until the backend's data
 * for it holds a pipeline or an error. r187's `_isDeviceLost` is read as no public API tells a lost device.
 */
async function pipelineReady(renderer: Renderer, pipeline: object, started: readonly Promise<unknown>[]): Promise<void> {
  await Promise.all(started);
  const get: unknown = Reflect.get(renderer.backend, "get");
  if (typeof get !== "function") throw new Error("Lod: three's backend keeps no pipeline data");
  for (;;) {
    const data: unknown = Reflect.apply(get, renderer.backend, [pipeline]);
    if (typeof data !== "object" || data === null) throw new Error("Lod: three's backend has no render pipeline data");
    if (Reflect.get(data, "error") === true) throw new Error("Lod: render pipeline compilation failed");
    if (Reflect.get(renderer, "_isDeviceLost") === true) throw new Error("Lod: device lost while compiling a render pipeline");
    if (Reflect.get(data, "pipeline")) return;
    await frame(renderer.xr);
  }
}

/** A draw's range of a geometry, as three's groups hold it. */
export type GeometryGroup = Mesh["geometry"]["groups"][number];

/** What a level's draws are compiled for: the camera's draw, or a shadow map's with the material three overrides with. */
export interface CompileTarget {
  context: RenderContext;
  overrideMaterial: Material | null;
}

/**
 * What r187's renderObject gives an override material for one draw, and puts back once it has handed the draw on,
 * but for its side, which the compile's draw keeps itself. This and `DRAWN` mirror three 0.187.0's
 * Renderer.renderObject; a three that sets other keys builds shadow shaders in the frame again.
 */
const DRAW_STATE = ["colorNode", "depthNode", "positionNode", "displacementMap", "displacementScale", "displacementBias"];
/** The keys a draw adds to an override material that lacks them, in the order it adds them. */
const DRAWN = ["alphaMap", "displacementMap", "displacementScale", "displacementBias"];

/**
 * A copy of the shadow map's override material for compiling one draw. r187's compileAsync builds the draw only after
 * renderObject has put back the per-draw state it gave the override (the caster's shadow nodes), so with the
 * shared material it would prepare a pipeline the shadow map never draws with. The copy holds the state of the draw.
 * It is not disposed: that would release the pipeline before the shadow map draws with it.
 */
function keepingDrawState(material: Material): Material {
  const copy = material.clone();
  // The build's cache key lists a material's keys in order. clone() leaves out those three adds to its shadow material,
  // its flag and those its draws set, which the copy gets in the order the shared material has them once it drew.
  for (const key of [...Object.keys(material), ...DRAWN])
    if (!key.startsWith("_") && !Object.hasOwn(copy, key)) Reflect.set(copy, key, Reflect.get(material, key) ?? null);
  for (const key of DRAW_STATE) {
    let value: unknown = Reflect.get(copy, key);
    let given = false;
    Object.defineProperty(copy, key, {
      get: () => value,
      set: (next: unknown) => {
        if (given) return;
        given = true;
        value = next;
      },
    });
  }
  return copy;
}

/** The renderer's state outside a compile: what each of its draws' builds puts back as it ends. */
export interface Outside {
  target: ReturnType<Renderer["getRenderTarget"]>;
  cubeFace: number;
  mipLevel: number;
  mrt: Parameters<Renderer["setMRT"]>[0];
}

/**
 * Start compiling the draws of `mesh`'s geometry groups `groups` for `target`: set the renderer and scene up for the draw
 * as it renders, start three's compileAsync and put everything back. compileAsync takes the target, MRT and render
 * context its draws build for synchronously, as it starts.
 */
export function compileMesh(renderer: Renderer, mesh: Mesh, groups: GeometryGroup[], { context, overrideMaterial }: CompileTarget): Promise<void> {
  const { camera, scene } = context;
  const outside: Outside = {
    target: renderer.getRenderTarget(),
    cubeFace: renderer.getActiveCubeFace(),
    mipLevel: renderer.getActiveMipmapLevel(),
    mrt: renderer.getMRT(),
  };
  const culled = mesh.frustumCulled;
  const visible = mesh.visible;
  const children = mesh.children;
  const geometryGroups = mesh.geometry.groups;
  const override = scene.overrideMaterial;
  const background = scene.background;
  const backgroundNode = scene.backgroundNode;
  try {
    renderer.setRenderTarget(context.target, context.cubeFace, context.mipLevel);
    renderer.setMRT(context.mrt);
    scene.overrideMaterial = overrideMaterial && keepingDrawState(overrideMaterial);
    // Demanded levels can still be hidden or outside the last camera's frustum.
    mesh.frustumCulled = false;
    mesh.visible = true;
    mesh.children = [];
    mesh.geometry.groups = groups;
    // A level's draws, not the scene's background, which a shadow map never draws.
    scene.background = null;
    scene.backgroundNode = null;
    const own: Compiling = { mesh, context: null, failure: null };
    compiling.add(own);
    const compile = startCompile(
      renderer,
      context.depth,
      outside,
      () => renderer.compileAsync(mesh, camera, scene),
      (taken) => (own.context = taken),
    );
    return compile
      .finally(() => compiling.delete(own))
      .then(() => {
        if (own.failure) throw own.failure.error;
      });
  } finally {
    scene.background = background;
    scene.backgroundNode = backgroundNode;
    scene.overrideMaterial = override;
    mesh.children = children;
    mesh.geometry.groups = geometryGroups;
    mesh.frustumCulled = culled;
    mesh.visible = visible;
    renderer.setRenderTarget(outside.target, outside.cubeFace, outside.mipLevel);
    renderer.setMRT(outside.mrt);
  }
}

/** three's render contexts, one per target, MRT, call depth and camera type. */
interface RenderContexts {
  get(target: unknown, mrt: unknown, depth?: number, camera?: unknown): unknown;
}

const isRenderContexts = (value: unknown): value is RenderContexts =>
  typeof value === "object" && value !== null && typeof Reflect.get(value, "get") === "function";

/**
 * Run `compile`, which starts a compileAsync with the renderer set up for the draws it compiles, so that it prepares
 * them for renders `depth` deep and each of their builds puts `outside` back as it ends. `took` is given the render
 * context it compiles for.
 *
 * Mirrors three r187 (0.187.0): compileAsync begins its precompilation state, `_precompilationState`, and takes its
 * render context, as a render one deeper than the renderer is, with the first `_renderContexts.get` of its synchronous
 * start. The draws it queues copy that state, and once built each puts back the target and MRT it names: those active
 * as compileAsync started, the compile's own rather than the renderer's outside it. Only that call is given `depth`
 * and its state `outside`; renders the compile starts meanwhile take their own.
 *
 * A compile that ends without that call, on a three that no longer makes it, fails once it ends, having compiled for
 * the wrong depth. No public API compiles for a depth other than 0 or a target other than the active one.
 */
export function startCompile(
  renderer: Renderer,
  depth: number,
  outside: Outside,
  compile: () => Promise<void>,
  took: (context: unknown) => void,
): Promise<void> {
  const contexts: unknown = Reflect.get(renderer, "_renderContexts");
  if (!isRenderContexts(contexts)) throw new Error("Lod: three's renderer keeps no render contexts");
  const own = Object.hasOwn(contexts, "get");
  const get = contexts.get;
  let taken = false;
  const restore = () => {
    if (own) contexts.get = get;
    else Reflect.deleteProperty(contexts, "get");
  };
  contexts.get = (target, mrt, _depth, camera) => {
    taken = true;
    restore();
    const state: unknown = Reflect.get(renderer, "_precompilationState");
    if (typeof state !== "object" || state === null) throw new Error("Lod: three's compileAsync began no precompilation state (lod mirrors three r187)");
    Object.assign(state, { outputRenderTarget: outside.target, activeCubeFace: outside.cubeFace, activeMipmapLevel: outside.mipLevel, outputMRT: outside.mrt });
    const context = get.call(contexts, target, mrt, depth, camera);
    took(context);
    return context;
  };
  let result: Promise<void>;
  try {
    result = compile();
  } finally {
    if (!taken) restore();
  }
  if (taken) return result;
  // A compile that failed before it took one fails with its own error. compileAsync returns at once on a lost device,
  // which is no fault of three's version; r187's `_isDeviceLost` alone tells it.
  return result.then(() => {
    if (Reflect.get(renderer, "_isDeviceLost") !== true)
      throw new Error("Lod: three's compileAsync took no render context as it started (lod mirrors three r187)");
  });
}
