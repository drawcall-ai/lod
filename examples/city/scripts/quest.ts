// Runs the city in VR in the browser of a Meta Quest attached over USB (adb): serves the example to the headset's
// localhost, opens it in the Quest browser, drives the page over the browser's DevTools, and at each key of the tour
// enters VR, waits for the view's levels to arrive and reports the frame rate and the GPU time of a frame as the
// headset's compositor logs them, and the memory the browser holds, with a screenshot of the headset's view in
// .artifacts/<out>/.
//
//   pnpm --filter @drawcall/lod-example-city quest [--keys=1,5] [--seconds=8] [--query=quality=0.3] [--hide=trees,roads]
//     [--out=quest]
//
// `fps` and `gpu` are the medians of VrApi's FPS= and App= over --seconds: three's timestamp queries miss most of a
// headset's render passes. `browser` is the proportional memory (PSS) of the browser's processes, which on a Quest
// holds the page's GPU memory too, and `free` what the headset has left (MemAvailable), both in MiB. --query adds page
// URL parameters, and --hide hides parts of the city (see `parts` in main.ts) to measure what they cost. While it
// runs, the proximity sensor is off so the headset presents without being worn, and the guardian paused: a headset
// lying on a desk sits outside its boundary, which the system then draws on the same GPU. Both come back on at the
// end. Needs adb and Meta's `metavr` CLI (npm @meta-quest/hzdb).
import { execFileSync } from "node:child_process";
import { mkdir } from "node:fs/promises";
import { resolve } from "node:path";
import { chromium, type Page } from "@playwright/test";
import { flag, root, serve } from "./browser.ts";
import type { City } from "../src/diagnostics.ts";

declare const window: { city: City };

const DEVTOOLS = 9223;
const BROWSER = "com.oculus.browser";

const adb = (...command: string[]) => execFileSync("adb", command, { encoding: "utf8" });
const metavr = (...command: string[]) => execFileSync("npx", ["-y", "@meta-quest/hzdb", ...command], { encoding: "utf8" });
/** What `get` gives once it gives something, asked every half second for up to `ms`. */
async function until<T>(get: () => Promise<T | null | false>, ms: number, what: string): Promise<T> {
  for (const end = Date.now() + ms; Date.now() < end; await new Promise((r) => setTimeout(r, 500))) {
    const value = await get();
    if (value !== null && value !== false) return value;
  }
  throw new Error(`timed out waiting for ${what}`);
}

const out = resolve(root, ".artifacts", flag("out") ?? "quest") + "/";
const seconds = Number(flag("seconds") ?? 8);
const only = flag("keys")?.split(",").map(Number);
const hidden = flag("hide")?.split(",") ?? [];
await mkdir(out, { recursive: true });

const { server, url } = await serve(5180);
const port = new URL(url).port;
try {
  adb("reverse", `tcp:${port}`, `tcp:${port}`);
  adb("forward", `tcp:${DEVTOOLS}`, "localabstract:chrome_devtools_remote");
  metavr("device", "wake");
  adb("shell", "am broadcast -a com.oculus.vrpowermanager.prox_close");
  adb("shell", "setprop debug.oculus.guardian_pause 1");
  const page = await openTab(`http://localhost:${port}/?${flag("query") ?? ""}`);
  try {
    await measure(page);
  } finally {
    await page.context().browser()?.close();
  }
  console.log(`screenshots in ${out}`);
} finally {
  adb("shell", "setprop debug.oculus.guardian_pause 0");
  adb("shell", "am broadcast -a com.oculus.vrpowermanager.automation_disable");
  adb("reverse", "--remove", `tcp:${port}`);
  adb("forward", "--remove", `tcp:${DEVTOOLS}`);
  await server.close();
}

/** Measures the city in `page` at each key of the tour asked for. */
async function measure(page: Page): Promise<void> {
  page.on("console", (m) => console.error(`[page ${m.type()}]`, m.text()));
  page.on("pageerror", (error) => console.error("[page error]", error));
  // the dev server bakes the city's levels before it answers, the first time for minutes
  let status = "";
  await until(
    async () => {
      const now = await page.evaluate(() => document.querySelector("#status")?.textContent ?? "");
      if (now !== status) console.log((status = now));
      return page.evaluate(() => "city" in window);
    },
    900_000,
    "the city to load",
  );
  const keys = await page.evaluate(() => window.city.keys);
  await page.evaluate((names) => window.city.hide(names), hidden);
  for (const [i, key] of keys.entries()) {
    if (only && !only.includes(i + 1)) continue;
    await page.evaluate(() => window.city.leave());
    await page.evaluate((t) => window.city.seek(t), key.time);
    // a trusted click: a session starts only from a user gesture
    await page.click("#vr", { force: true });
    await until(() => shown(page), 120_000, "the headset to show the city");
    // the levels the eyes' view wants that the canvas's did not then arrive
    const settled = await quiet(page, 60_000);
    adb("logcat", "-c");
    await new Promise((r) => setTimeout(r, seconds * 1000));
    const { fps, gpu } = compositor();
    const { browser, free } = memory();
    const name = `${String(i + 1).padStart(2, "0")}-${key.name.replace(/\s+/g, "-")}`;
    metavr("capture", "screenshot", "-o", `${out}${name}.png`);
    console.log(
      `${name.padEnd(24)} ${fps.toFixed(0).padStart(3)} fps  gpu ${gpu.toFixed(1)} ms  browser ${browser.toFixed(0)} MiB  free ${free.toFixed(0)} MiB${settled ? "" : "  (levels still loading)"}`,
    );
  }
  await page.evaluate(() => window.city.leave());
}

/** The medians of the browser's frame rate and GPU time per frame since the log was cleared, as VrApi logs them each second. */
function compositor(): { fps: number; gpu: number } {
  const pids = adb("shell", `pidof ${BROWSER}`).trim().split(/\s+/);
  const lines = adb("logcat", "-d", "-s", "VrApi")
    .split("\n")
    .filter((line) => pids.some((pid) => line.includes(` ${pid} `)));
  const median = (pattern: RegExp) => {
    const values = lines.flatMap((line) => pattern.exec(line)?.[1] ?? []).map(Number);
    const value = values.sort((a, b) => a - b)[Math.floor(values.length / 2)];
    if (value === undefined) throw new Error(`VrApi logged no ${pattern.source} for the browser`);
    return value;
  };
  return { fps: median(/FPS=(\d+)/), gpu: median(/App=([\d.]+)ms/) };
}

/** The proportional memory (PSS) of the browser's processes, and the memory the headset has available, in MiB. */
function memory(): { browser: number; free: number } {
  const pids = adb("shell", "ps -A -o PID,NAME")
    .split("\n")
    .map((line) => line.trim().split(/\s+/))
    .flatMap(([pid, name]) => (pid && name?.startsWith(BROWSER) ? [pid] : []));
  const kib = (pattern: RegExp, text: string) => {
    const value = pattern.exec(text)?.[1];
    if (value === undefined) throw new Error(`no ${pattern.source} in ${text.slice(0, 200)}`);
    return Number(value);
  };
  if (pids.length === 0) throw new Error(`no ${BROWSER} process`);
  const browser = pids.reduce((sum, pid) => sum + kib(/TOTAL PSS:\s+(\d+)/, adb("shell", `dumpsys meminfo ${pid}`)), 0);
  return { browser: browser / 1024, free: kib(/MemAvailable:\s+(\d+)/, adb("shell", "cat /proc/meminfo")) / 1024 };
}

/**
 * Opens `address` in the Quest browser and returns its tab over DevTools: the tab the browser shows, which alone runs
 * animation frames, the only one left open. A tab the VIEW intent or DevTools opens may land in a panel the headset does
 * not show, and the browser restores the tabs of its last run, which would hold the headset's memory too.
 */
async function openTab(address: string): Promise<Page> {
  adb("shell", `am force-stop ${BROWSER}`);
  adb("shell", `am start -a android.intent.action.VIEW -d ${address} ${BROWSER}`);
  // the browser opens its DevTools socket once it has started
  const browser = await until(() => chromium.connectOverCDP(`http://localhost:${DEVTOOLS}`).catch(() => null), 30_000, "the browser's DevTools");
  const shown = async () => {
    for (const page of browser.contexts().flatMap((context) => context.pages())) {
      // whether the page gets an animation frame within a second
      const animates = page.evaluate(
        () =>
          new Promise<boolean>((resolve) => {
            setTimeout(() => resolve(false), 1000);
            requestAnimationFrame(() => resolve(true));
          }),
      );
      if (await animates.catch(() => false)) return page;
    }
    return null;
  };
  const page = await until(shown, 30_000, "a tab the browser shows");
  for (const other of browser.contexts().flatMap((context) => context.pages())) if (other !== page && /^https?:/.test(other.url())) await other.close();
  if (!page.url().startsWith(address)) await page.goto(address, { waitUntil: "commit" });
  return page;
}

/** Whether the city in `page` stops loading for a second within `ms`. */
async function quiet(page: Page, ms: number): Promise<boolean> {
  let since = Date.now();
  for (const end = Date.now() + ms; Date.now() < end; await new Promise((r) => setTimeout(r, 500))) {
    if (await page.evaluate(() => window.city.loading())) since = Date.now();
    else if (Date.now() - since > 1000) return true;
  }
  return false;
}

/** Whether a headset shows the city, answering the prompt to allow VR, which the browser shows the first time. */
async function shown(page: Page): Promise<boolean> {
  if (await page.evaluate(() => window.city.showing())) return true;
  if (/\) Allow\s*$/m.test(metavr("ui", "actions"))) metavr("ui", "tap", "--text", "Allow", "--exact");
  return false;
}
