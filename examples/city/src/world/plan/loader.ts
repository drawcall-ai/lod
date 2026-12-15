import { unzipSync, zipSync } from "fflate";
import { CacheEntry } from "@drawcall/cache";
import { plan, type Plan } from "../plan.ts";
import { decode, encode } from "./codec.ts";

/** Plans the city, which takes seconds; the cache plugin plans the seeds the app loads literally, saving the encoded plan. */
export class CachedPlanLoader {
  async loadAsync({ seed }: { seed: number }): Promise<Plan> {
    const entry = new CacheEntry({
      version: "city-plan@8",
      inputs: { seed },
      compute: async ({ seed }) => ({ "plan.zip": zipSync(await encode(plan(seed)), { level: 0 }) }),
    });
    return decode(unzipSync(await entry.load("plan.zip")));
  }
}
