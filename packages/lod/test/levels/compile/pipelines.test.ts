import { BoxGeometry, Mesh, MeshBasicNodeMaterial, PerspectiveCamera, RenderTarget, Scene } from "three/webgpu";
import { expect, it, vi } from "vitest";
import { startCompile, type Outside } from "../../../src/levels/compile/pipelines.js";
import { renderer } from "../../renderer.js";

it("gives a compile's own render context alone its depth, puts back the renderer's state outside it, and fails on a three that takes none", async () => {
  const contexts = Reflect.get(renderer, "_renderContexts");
  const get = vi.spyOn(contexts, "get");
  const mesh = new Mesh(new BoxGeometry(), new MeshBasicNodeMaterial());
  const camera = new PerspectiveCamera();
  const target = new RenderTarget(16, 16);
  const outside: Outside = { target: null, cubeFace: 0, mipLevel: 0, mrt: null };
  try {
    renderer.setRenderTarget(target);
    // The compile's own context, then one a render it starts takes, as a scene's onBeforeRender may render elsewhere.
    let took: unknown = null;
    const compiled = startCompile(
      renderer,
      1,
      outside,
      () => {
        const compile = renderer.compileAsync(mesh, camera, new Scene());
        contexts.get(null, null, 0);
        return compile;
      },
      (context) => (took = context),
    );
    renderer.setRenderTarget(null);
    expect(get.mock.calls.slice(0, 2)).toEqual([
      [target, null, 1, camera],
      [null, null, 0],
    ]);
    expect(took).toBe(get.mock.results[0]?.value);
    expect(contexts.get).toBe(get);
    await compiled;
    // Its draws, built after it started, put back the state outside it rather than the target it compiled for.
    expect(renderer.getRenderTarget()).toBeNull();
    // A three whose compile takes no context as it starts fails loudly.
    await expect(
      startCompile(
        renderer,
        1,
        outside,
        async () => {},
        () => {},
      ),
    ).rejects.toThrow(/r187/);
    // One that fails before it takes one fails with its own error.
    const failure = new Error("test compile failure");
    await expect(
      startCompile(
        renderer,
        1,
        outside,
        () => Promise.reject(failure),
        () => {},
      ),
    ).rejects.toBe(failure);
    expect(contexts.get).toBe(get);
    // On a lost device it compiles nothing, and that is all.
    Reflect.set(renderer, "_isDeviceLost", true);
    await startCompile(
      renderer,
      1,
      outside,
      async () => {},
      () => {},
    );
  } finally {
    Reflect.set(renderer, "_isDeviceLost", false);
    vi.restoreAllMocks();
    mesh.geometry.dispose();
    mesh.material.dispose();
    target.dispose();
  }
});
