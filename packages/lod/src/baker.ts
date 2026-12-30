import type { WebGPURenderer } from "three/webgpu";
import { createBakeRenderer } from "./bake.js";

/** A renderer for bakes, and what frees it. */
export interface Baker {
  readonly renderer: WebGPURenderer;
  dispose(): Promise<void>;
}

/** Make a baker: on a canvas of the page's, unless `bakeWith` says otherwise. */
let make = async (): Promise<Baker> => {
  const renderer = await createBakeRenderer();
  return { renderer, dispose: async () => renderer.dispose() };
};

/** Make bakers with `maker`, for a process that may have no page. */
export function bakeWith(maker: () => Promise<Baker>): void {
  make = maker;
}

/** What the builds running draw their bakes with, made at the first of them: a renderer is a WebGPU device of its own. */
let baker: Promise<Baker> | undefined;
let builds = 0;

/** Run `build`, which gets its bake renderer from what it is passed: builds running together share one, freed after the last. */
export async function withBaker<T>(build: (renderer: () => Promise<WebGPURenderer>) => Promise<T>): Promise<T> {
  builds++;
  try {
    return await build(async () => (await (baker ??= make())).renderer);
  } finally {
    if (--builds === 0) {
      const last = baker;
      baker = undefined;
      // One that failed to make failed the build that asked for it.
      const made = await last?.catch(() => undefined);
      await made?.dispose();
    }
  }
}
