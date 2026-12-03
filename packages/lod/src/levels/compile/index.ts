import type { Mesh, Object3D, Renderer, Texture } from "three/webgpu";
import { nextTask } from "../../task.js";
import { isMesh, isTexture } from "../../three.js";
import { textureSlots } from "../../textures.js";
import type { RenderContext, ShadowMap, Target } from "./contexts.js";
import { frame } from "./frame.js";
import { compileMesh, sharePipelines, type CompileTarget } from "./pipelines.js";

/** What a compile is for besides its context: shadow maps, and which targets were disposed. */
export interface CompileFor {
  /** The shadow maps the scene's level meshes draw into: each mesh that casts compiles for them too. */
  shadows: readonly ShadowMap[];
  /** Whether `target` was disposed: no draw compiles for it, as that would make its textures again. */
  isDisposed(target: Target): boolean;
}

const compilers = new WeakMap<Renderer, Compiler>();

/** What `renderer` prepares levels with: one Compiler per renderer, made the first time a level compiles for it. */
export function compilerOf(renderer: Renderer): Compiler {
  let compiler = compilers.get(renderer);
  if (!compiler) compilers.set(renderer, (compiler = new Compiler(renderer)));
  return compiler;
}

/**
 * What a renderer prepares for the levels arriving: the levels share its queue's budget and its pipeline cache, which
 * it shares the readiness of (see `sharePipelines`).
 */
export class Compiler {
  /** Uploaded since the last frame. */
  private uploaded = 0;
  /** The last upload: uploads run in turn. */
  private uploads = Promise.resolve();
  /**
   * The last draw compiled for each shader build: material, attributes, target, shadow map and nesting. three starts a
   * build for each draw that misses its cache, even one another draw is building, so a draw that builds alike waits
   * for the last one and finds its build cached.
   */
  private readonly builds = new Map<string, Promise<void>>();
  /**
   * The task the last compile begins in. three's compileAsync holds the renderer's precompilation state across the
   * microtasks of a draw's build, and a compileAsync begun meanwhile takes and clears that state. Each compile begins
   * in a task of its own, where no other holds it.
   */
  private turn = Promise.resolve();

  constructor(private readonly renderer: Renderer) {
    sharePipelines(renderer);
  }

  /**
   * Prepare the same target and MRT as the camera's draw, even if normal rendering has since restored the canvas, and
   * the shadow maps of `compileFor`, for each mesh that casts. r187 uploads a texture synchronously inside initTexture,
   * and creates a pipeline it meets while rendering synchronously, so each texture and draw is prepared here first.
   * Textures upload paced across frames (see `paced`); every draw then compiles, each beginning a task after the last
   * (see `turn`), as do the draws of every other level the renderer prepares, and their pipelines are created side by
   * side.
   */
  async compileAsync(object: Object3D, context: RenderContext, { shadows, isDisposed }: CompileFor): Promise<void> {
    const { renderer } = this;
    const { memory } = renderer.info;
    for (const texture of new Set(textureSlots(object).map(({ texture }) => texture)))
      await this.paced(() => {
        const known = memory.textures;
        // Measured before it uploads: a texture may drop its bytes once uploaded (see encodeMaps).
        const bytes = bytesOf(texture);
        renderer.initTexture(texture);
        return memory.textures === known ? 0 : bytes;
      });
    const meshes: Mesh[] = [];
    object.traverse((node) => {
      if (isMesh(node)) meshes.push(node);
    });
    const draws: Promise<void>[] = [];
    for (const mesh of meshes) {
      const targets: CompileTarget[] = [{ context, overrideMaterial: null }];
      if (mesh.castShadow)
        for (const { camera, target, overrideMaterial, depth } of shadows.filter((map) => map.scene === context.scene))
          targets.push({ context: { ...context, camera, target, mrt: null, cubeFace: 0, mipLevel: 0, depth }, overrideMaterial });
      // Each material's draw compiles on its own, so that one alike in another mesh finds its build (see `builds`).
      const parts = Array.isArray(mesh.material) ? mesh.geometry.groups.map((group) => [group]) : [mesh.geometry.groups];
      for (const target of targets) for (const part of parts) draws.push(this.compileDraw(mesh, target, part, isDisposed));
    }
    await Promise.all(draws);
  }

  /** Run `upload`, which answers the bytes it uploaded, after the next frame if those since the last one reached `FRAME_UPLOAD`. */
  private paced(upload: () => number): Promise<void> {
    const run = this.uploads.then(async () => {
      if (this.uploaded >= FRAME_UPLOAD) await frame(this.renderer.xr);
      const bytes = upload();
      // The next frame empties the budget, whether or not an upload waits for it.
      if (bytes > 0 && this.uploaded === 0) void frame(this.renderer.xr).then(() => void (this.uploaded = 0));
      this.uploaded += bytes;
    });
    this.uploads = run.catch(() => {});
    return run;
  }

  /** Compile the draw of `mesh`'s groups `part` for `target`. */
  private compileDraw(mesh: Mesh, target: CompileTarget, part: Group[], isDisposed: CompileFor["isDisposed"]): Promise<void> {
    const { builds } = this;
    const material = Array.isArray(mesh.material) ? mesh.material[part[0]?.materialIndex ?? 0] : mesh.material;
    const key = [
      material ? material.uuid : "none",
      Object.keys(mesh.geometry.attributes).sort().join(),
      target.context.target ? target.context.target.texture.id : "canvas",
      target.overrideMaterial ? target.overrideMaterial.uuid : "camera",
      target.context.depth,
    ].join(" ");
    const run = () => {
      const turn = this.turn.then(nextTask);
      this.turn = turn;
      return turn.then(() => {
        // Uploads and alike builds may have taken frames: a target disposed meanwhile stays disposed.
        const drawn = target.context.target;
        if (drawn && isDisposed(drawn)) return;
        // A target disposed while its draw compiles leaves the pipeline without its depth format. Whatever then fails is
        // dropped, even if the target was drawn into again since: no draw uses this pipeline, and a draw into the target
        // makes it anew in that frame.
        let disposed = false;
        const onDispose = () => void (disposed = true);
        drawn?.addEventListener("dispose", onDispose);
        const groups = mesh.geometry.groups;
        let compiled: Promise<void>;
        try {
          mesh.geometry.groups = part;
          compiled = compileMesh(this.renderer, mesh, target);
        } catch (error) {
          compiled = Promise.reject(error);
        } finally {
          mesh.geometry.groups = groups;
        }
        return compiled
          .catch((error: unknown) => {
            if (!disposed) throw error;
          })
          .finally(() => drawn?.removeEventListener("dispose", onDispose));
      });
    };
    const alike = builds.get(key);
    const own = alike ? alike.then(run) : run();
    const settled = own.then(
      () => {},
      () => {},
    );
    builds.set(key, settled);
    void settled.then(() => {
      if (builds.get(key) === settled) builds.delete(key);
    });
    return own;
  }
}

/**
 * What texture uploads may add in one frame, in bytes: a 2048² RGBA texture. Uploads run on the GPU's queue before the
 * frame that follows them, which waits for them all. A draw's geometry is not paced: its buffers copy in far less
 * time than a texture of the same size and its mipmaps.
 */
const FRAME_UPLOAD = 16 * 2 ** 20;

/** A draw's range of a geometry, as three's groups hold it. */
type Group = Mesh["geometry"]["groups"][number];

const sum = (values: number[]) => values.reduce((total, value) => total + value, 0);

/**
 * The bytes `texture` uploads, as three 0.187.0 uploads it: its mip levels', or its image's and the mipmaps three
 * generates from it. An uncompressed cube's image is its six faces, and its mip levels are those after the first, with
 * six images each; a compressed cube's faces carry their own mip levels, unless it has some.
 */
function bytesOf(texture: Texture): number {
  const levels: unknown[] = texture.mipmaps ?? [];
  const cube = Array.isArray(texture.image);
  if (levels.length > 0 && (!cube || Reflect.get(texture, "isCompressedTexture") === true)) return bytesIn(levels);
  const bytes = bytesIn(texture.image) + bytesIn(levels);
  return texture.generateMipmaps && levels.length === 0 ? Math.ceil((bytes * 4) / 3) : bytes;
}

/** The bytes of an image, a mip level, a cube's face or a list of them: its data's, or four per texel. */
function bytesIn(image: unknown): number {
  if (Array.isArray(image)) return sum(image.map(bytesIn));
  if (typeof image !== "object" || image === null) return 0;
  if (isTexture(image)) return bytesIn(image.mipmaps?.length ? image.mipmaps : image.image);
  const images: unknown = Reflect.get(image, "images");
  if (Array.isArray(images)) return bytesIn(images);
  const data: unknown = Reflect.get(image, "data");
  if (ArrayBuffer.isView(data)) return data.byteLength;
  const dimension = (name: string) => {
    const value: unknown = Reflect.get(image, name);
    return typeof value === "number" ? value : 1;
  };
  return dimension("width") * dimension("height") * dimension("depth") * 4;
}
