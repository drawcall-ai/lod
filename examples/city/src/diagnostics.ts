import type { Camera, Object3D } from "three/webgpu";
import type { Lod, Wind } from "@drawcall/lod";
import type { Tour } from "./flight/tour.ts";
import type { Pipeline } from "./render/pipeline.ts";
import type { Sun } from "./render/sun/index.ts";
import type { NearTiles } from "./world/near-tiles.ts";
import { countLevels } from "./stats.ts";

/** The running city, as main.ts hands it over. */
interface App {
  loadMs: number;
  loadStages: Record<string, number>;
  pipeline: Pipeline;
  camera: Camera;
  wind: Wind | undefined;
  tour: Tour;
  sun: Sun;
  lods: Lod[];
  nearTiles: NearTiles[];
  kinds: { name: string; roots: Object3D[] }[];
  playback: { time: number };
  frame(): void;
  resume(): void;
  seek(time: number): void;
}

/** The tour scripts can settle and measure a camera pose without changing the live loop. */
export function diagnostics(app: App) {
  const { pipeline, camera, wind, tour, sun, lods, nearTiles, kinds, playback, frame, resume } = app;
  let arrivals = 0;
  for (const lod of lods) lod.addEventListener("levelschange", () => arrivals++);

  async function draw(count: number, before?: (index: number) => void) {
    stopLoop();
    await pipeline.timing();
    const frames: { cpu: number; gpu: number | null }[] = [];
    for (let i = 0; i < count; i++) {
      const cpu = await pipeline.step(() => {
        before?.(i);
        const start = performance.now();
        frame();
        return performance.now() - start;
      });
      frames.push({ cpu, gpu: await pipeline.timing() });
    }
    return frames;
  }

  /** Whether levels are on their way, or near tiles planting, for the view drawn now. */
  const loading = () => lods.some((lod) => lod.pending) || nearTiles.some((tiles) => !tiles.settled);

  /**
   * Stop the live loop, to draw frames one by one. Not while a headset presents: a loop set then replaces three's own
   * frame callback, which gets the session's views, and leaves the headset waiting for every frame.
   */
  function stopLoop(): void {
    if (pipeline.renderer.xr.isPresenting) throw new Error("Leave VR first: the city draws frames one by one only on its canvas");
    pipeline.renderer.setAnimationLoop(null);
  }

  async function settle(): Promise<void> {
    const until = performance.now() + 60000;
    let changed = arrivals;
    let quiet = performance.now();
    for (;;) {
      await draw(1);
      const failed = lods.find((lod) => lod.error !== undefined);
      if (failed) throw failed.error;
      if (arrivals !== changed || loading()) {
        changed = arrivals;
        quiet = performance.now();
      }
      if (performance.now() - quiet > 300) return;
      if (performance.now() > until) throw new Error("The requested camera pose did not settle");
    }
  }

  return {
    loadMs: app.loadMs,
    loadStages: app.loadStages,
    keys: tour.keys.map(({ name, time }) => ({ name, time })),
    loading,
    /** Whether a headset presents the city (see headset.ts). */
    presenting: () => pipeline.renderer.xr.isPresenting,
    /** Ends the headset's session, if one runs. */
    async leave() {
      await pipeline.renderer.xr.getSession()?.end();
    },
    async seek(time: number) {
      stopLoop();
      app.seek(time);
      await settle();
      resume();
    },
    async measure(frames: number, runs: number, move = 0) {
      if (!pipeline.renderer.hasFeature("timestamp-query")) throw new Error("measure needs the GPU's timestamp-query feature");
      if (!pipeline.timed) throw new Error("Open the city with ?timing or ?shot to measure GPU time");
      await settle();
      const start = playback.time;
      const breeze = wind?.time ?? 0;
      const perFrame: number[] = [];
      const cpu: number[] = [];
      for (let run = 0; run < runs; run++) {
        const each = await draw(frames, (i) => {
          playback.time = start + i * move;
          if (wind) wind.time = breeze + i / 60;
        });
        let gpu = 0;
        for (const frame of each) {
          if (frame.gpu === null) throw new Error("measure: a frame has no GPU timing");
          gpu += frame.gpu;
          cpu.push(frame.cpu);
        }
        perFrame.push(gpu / frames);
      }
      playback.time = start;
      if (wind) wind.time = breeze;
      await draw(1);
      resume();
      return {
        ms: median(perFrame),
        cpu: median(cpu),
        ...pipeline.drawn,
        kinds: kinds.map(({ name, roots }) => ({ name, levels: countLevels(roots, camera) })),
        cascades: sun.cascades.map((cascade) => ({ ...cascade.drawn })),
      };
    },
  };
}

export type City = ReturnType<typeof diagnostics>;

function median(values: number[]): number {
  const value = values.sort((a, b) => a - b)[Math.floor(values.length / 2)];
  if (value === undefined) throw new Error("measure: no frames sampled");
  return value;
}

declare global {
  interface Window {
    city: City;
  }
}
