import { Box3, BoxGeometry, Mesh, MeshStandardNodeMaterial, type LoadingManager } from "three/webgpu";
import { vec3 } from "three/tsl";
import { vi } from "vitest";
import { box } from "../box.js";

// What the tests of a Lod's loading share: a host's wait for a LoadingManager, and a level whose load waits.

/**
 * A host's wait for `manager`: `draw`, wait a frame, and while it is loading, `compile`, `draw` and wait a frame
 * again. Throws once an item fails.
 */
export async function waitUntilIdle(manager: LoadingManager, draw: () => void, compile?: () => Promise<unknown>): Promise<void> {
  let loading = false;
  let failed: string | undefined;
  manager.onStart = () => (loading = true);
  manager.onLoad = () => (loading = false);
  manager.onError = (url) => (failed = url);
  const frame = () => new Promise((resolve) => requestAnimationFrame(resolve));
  draw();
  await frame();
  while (loading && !failed) {
    await compile?.();
    draw();
    await frame();
  }
  if (failed) throw new Error(`${failed} failed`);
}

/** A deferred box whose load finishes only once `release` is called. */
export function gatedBox() {
  let release = () => {};
  const gate = new Promise<void>((resolve) => (release = resolve));
  const load = vi.fn(async () => {
    await gate;
    return box();
  });
  return { level: { load, maxPixels: Infinity, box: new Box3().setFromArray([-1, -1, -1, 1, 1, 1]) }, load, release };
}

/** A box named `name` whose shaders no other object shares, so that its pipelines are its own to make. */
export function freshBox(name: string): Mesh {
  const material = Object.assign(new MeshStandardNodeMaterial(), { name });
  material.emissiveNode = vec3(Math.random(), Math.random(), 1);
  return Object.assign(new Mesh(new BoxGeometry(2, 2, 2), material), { name });
}

/** Hold the pipelines made asynchronously from now on that `holds` picks, or all, until `release`; vi.restoreAllMocks ends it. */
export function holdPipelines(holds: (descriptor: GPURenderPipelineDescriptor) => boolean = () => true) {
  let release = () => {};
  const gate = new Promise<void>((resolve) => (release = resolve));
  const create = GPUDevice.prototype.createRenderPipelineAsync;
  const made = vi.spyOn(GPUDevice.prototype, "createRenderPipelineAsync").mockImplementation(async function (this: GPUDevice, descriptor) {
    // three reuses the descriptor once this returns.
    const held = holds(descriptor);
    const pipeline = await create.call(this, descriptor);
    if (held) await gate;
    return pipeline;
  });
  return { made, release };
}
