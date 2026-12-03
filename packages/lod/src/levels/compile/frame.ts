/** What `frame` reads of a renderer's XRManager: its session, and when one starts or ends. */
interface FrameXR {
  getSession(): { requestAnimationFrame(callback: () => void): number } | null;
  addEventListener(type: "sessionstart" | "sessionend", listener: () => void): void;
  removeEventListener(type: "sessionstart" | "sessionend", listener: () => void): void;
}

/**
 * The next frame of the renderer whose XRManager is `xr`: its session's while one presents, else the window's. A
 * Quest's browser runs no window frames while a session presents, so a wait follows the renderer onto a session that
 * starts, and off one that ends.
 */
export function frame(xr: FrameXR): Promise<void> {
  return new Promise((resolve) => {
    const done = () => {
      xr.removeEventListener("sessionstart", wait);
      xr.removeEventListener("sessionend", wait);
      resolve();
    };
    // A wait may be armed on both the window and a session; only the first frame resolves it.
    const wait = () => void (xr.getSession() ?? globalThis).requestAnimationFrame(done);
    xr.addEventListener("sessionstart", wait);
    xr.addEventListener("sessionend", wait);
    wait();
  });
}
