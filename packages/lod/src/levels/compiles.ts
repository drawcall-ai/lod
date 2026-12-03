import type { Camera } from "three/webgpu";
import { nextTask } from "../task.js";
import type { RenderContext } from "./compile/contexts.js";
import { has } from "./draw.js";
import type { CameraRequests } from "./requests.js";

/**
 * A Lod's background compiles of its loaded levels, per render context: which levels each context's compile has
 * started for, so that each compiles once per context, and the compiles still running.
 */
export class ContextCompiles {
  /** Per level, the render contexts its compile has started for: a context dropped drops out. */
  private readonly claimed: WeakSet<RenderContext>[] = [];
  /** The compiles running, each with the camera whose context it compiles for. */
  private readonly runs = new Map<Promise<void>, Camera>();

  constructor(
    /** Compile the loaded levels of `bits` for `context`. */
    private readonly run: (context: RenderContext, bits: number) => Promise<void>,
    /** Called with what a compile throws. */
    private readonly failed: (error: unknown) => void,
  ) {}

  /** Mark the levels of `bits` as compiling for `context`, and answer those that were not yet. */
  claim(context: RenderContext, bits: number): number {
    let fresh = 0;
    for (let level = 0; bits >>> level !== 0; level++) {
      if (!has(bits, level)) continue;
      const contexts = (this.claimed[level] ??= new WeakSet());
      if (contexts.has(context)) continue;
      contexts.add(context);
      fresh |= 1 << level;
    }
    return fresh;
  }

  /** The levels of `bits` were unloaded: what compiled for them compiles again once they load again. */
  forget(bits: number): void {
    for (let level = 0; bits >>> level !== 0; level++) if (has(bits, level)) this.claimed[level] = new WeakSet();
  }

  /** Compile the loaded levels of `bits` for `context` in the background, once the render that asked for them has ended. */
  compile(context: RenderContext, bits: number): void {
    if (bits === 0) return;
    // A render runs within one task: the next starts after it has ended.
    const done = nextTask()
      .then(() => this.run(context, bits))
      .catch((error: unknown) => this.failed(error))
      .finally(() => this.runs.delete(done));
    this.runs.set(done, context.camera);
  }

  /** Whether a compile runs for a camera still rendering the Lod: one for a camera that stopped holds nothing up. */
  running(requests: CameraRequests): boolean {
    for (const camera of this.runs.values()) if (requests.rendering(camera)) return true;
    return false;
  }

  /** Whether no compile runs. */
  idle(): boolean {
    return this.runs.size === 0;
  }

  /** The compiles running, each settling once its compile has ended. */
  tasks(): Iterable<Promise<void>> {
    return this.runs.keys();
  }
}
