import { EventDispatcher } from "three/webgpu";
import { expect, it, vi } from "vitest";
import { frame } from "../../../src/levels/compile/frame.js";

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
    // An ended session runs no more frames.
    session.requestAnimationFrame.mockImplementation(() => 1);
    // A wait the session ends under takes the window's next frame.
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
