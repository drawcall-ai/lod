import { EventDispatcher } from "three/webgpu";
import { expect, it, vi } from "vitest";
import { atDepth, frame } from "../../../src/levels/compile/pipelines.js";
import { renderer } from "../../renderer.js";

it("gives a compile's own render context alone the depth it compiles for, failing on a three that takes none", async () => {
  const contexts = Reflect.get(renderer, "_renderContexts");
  const get = vi.spyOn(contexts, "get");
  try {
    // The compile's own context, then one a render it starts takes, as a scene's onBeforeRender may render elsewhere.
    await atDepth(renderer, 1, async () => {
      contexts.get(null, null);
      contexts.get(null, null, 0);
    });
    expect(get.mock.calls).toEqual([
      [null, null, 1],
      [null, null, 0],
    ]);
    expect(contexts.get).toBe(get);
    await atDepth(renderer, 0, async () => expect(contexts.get).toBe(get));
    // A three whose compile takes no context as it starts fails loudly.
    expect(() => atDepth(renderer, 1, async () => {})).toThrow(/r186/);
    expect(contexts.get).toBe(get);
    // On a lost device it compiles nothing, and that is all.
    Reflect.set(renderer, "_isDeviceLost", true);
    await atDepth(renderer, 1, async () => {});
  } finally {
    Reflect.set(renderer, "_isDeviceLost", false);
    vi.restoreAllMocks();
  }
});

it("waits for frames of the XR session that presents, and of the window again once it ends, as a Quest runs no window frames meanwhile", async () => {
  const windowFrame = vi.spyOn(window, "requestAnimationFrame").mockReturnValue(0);
  const session = { requestAnimationFrame: vi.fn((callback: () => void) => (queueMicrotask(callback), 1)) };
  let presenting: typeof session | null = null;
  const xr = Object.assign(new EventDispatcher<{ sessionstart: {}; sessionend: {} }>(), { getSession: () => presenting });
  try {
    const started = frame(xr);
    presenting = session;
    xr.dispatchEvent({ type: "sessionstart" });
    await started;
    expect(session.requestAnimationFrame).toHaveBeenCalledOnce();
    // While it presents, a wait asks the session alone.
    await frame(xr);
    expect(session.requestAnimationFrame).toHaveBeenCalledTimes(2);
    expect(windowFrame).toHaveBeenCalledOnce();
    // A wait the session ends under takes the window's next frame.
    // An ended session runs no more frames.
    session.requestAnimationFrame.mockImplementation(() => 1);
    const ended = frame(xr);
    presenting = null;
    windowFrame.mockImplementation((callback) => (queueMicrotask(() => callback(0)), 1));
    xr.dispatchEvent({ type: "sessionend" });
    await ended;
    expect(windowFrame).toHaveBeenCalledTimes(2);
  } finally {
    vi.restoreAllMocks();
  }
});
