// What the scripts share: the city's dev server and a Chromium on the real GPU, headless but on Linux, which needs a
// display (on a server, run the script under `xvfb-run`).
// Every script takes
//
//   --cold                    empty the browser profile and public/_cache first, so
//                             derived levels and asset caches rebuild
//   --browser-profile=<dir>   the profile (relative to the example), default .artifacts/browser;
//                             a profile of its own keeps the page's bake cache between runs
import { mkdir, rm } from "node:fs/promises";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium, type BrowserContext } from "@playwright/test";
import { createServer, type ViteDevServer } from "vite";

export const root = fileURLToPath(new URL("..", import.meta.url));
export const args = process.argv.slice(2);
export const flag = (name: string) => args.find((a) => a.startsWith(`--${name}=`))?.slice(name.length + 3);

export interface Session {
  url: string;
  browser: BrowserContext;
  close(): Promise<void>;
}

/**
 * Starts the city's Vite dev server on `port`, or the next free one, with @drawcall/lod's build bundled afresh under a
 * new version, which a browser that cached an earlier one loads anew. Edits do not reload the page.
 */
export async function serve(port: number): Promise<{ server: ViteDevServer; url: string }> {
  const server = await createServer({ root, logLevel: "error", server: { port, strictPort: false, hmr: false }, optimizeDeps: { force: true } });
  await server.listen();
  const url = server.resolvedUrls?.local[0];
  if (!url) throw new Error("vite did not report a local URL");
  return { server, url };
}

/** Starts Vite on `port` (or the next free one) and Chromium with WebGPU at `viewport` CSS pixels. */
export async function open(port: number, viewport: { width: number; height: number }, deviceScaleFactor = 1): Promise<Session> {
  const profile = resolve(root, flag("browser-profile") ?? ".artifacts/browser");
  if (args.includes("--cold")) {
    await rm(profile, { recursive: true, force: true });
    await rm(resolve(root, "public/_cache"), { recursive: true, force: true });
    await mkdir(resolve(root, "public/_cache"));
  }
  const { server, url } = await serve(port);
  const browser = await chromium.launchPersistentContext(profile, {
    // new headless: the old headless shell loses every WebGPU device once a page asks for a
    // second adapter, as the package's bakes do
    channel: "chromium",
    // Linux reaches WebGPU's Vulkan device only with a display to composite on: run under one (`xvfb-run` on a server).
    headless: process.platform !== "linux",
    viewport,
    deviceScaleFactor,
    args: [
      "--enable-unsafe-webgpu",
      "--enable-webgpu-developer-features",
      "--enable-gpu",
      "--ignore-gpu-blocklist",
      ...(process.platform === "linux" ? ["--enable-features=Vulkan"] : []),
    ],
  });
  return {
    url,
    browser,
    async close() {
      await browser.close();
      await server.close();
    },
  };
}
