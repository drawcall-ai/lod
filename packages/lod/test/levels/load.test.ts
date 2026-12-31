import { expect, it } from "vitest";
import { FADE, drawLevels, levelsToDraw } from "../../src/levels/draw.js";
import { LevelHeights, drawnBits, levelsInUse, levelsToLoad } from "../../src/levels/load.js";

/** The source, two levels used up to 400 and 100 px, and an empty one under 10 px. */
const levels = (forced: number | null = null, fades = true) =>
  drawLevels(
    [Infinity, 400, 100, 10].map((maxPixels) => ({ maxPixels })),
    0b1000,
    forced,
    fades,
  );
const heights = (forced: number | null = null, fades = true) => new LevelHeights(levels(forced, fades));
const at = (height: number) => [height, height] as const;

it("wants each height's level, inside its fade its finer neighbour, and with any that draws the coarsest that draws", () => {
  expect(levelsToLoad([at(1000)], heights())).toBe(0b0101);
  expect(levelsToLoad([at(250)], heights())).toBe(0b0110);
  expect(levelsToLoad([at(50)], heights())).toBe(0b0100);
  expect(levelsToLoad([at(400 * (1 - FADE / 2))], heights())).toBe(0b0111);
  expect(levelsToLoad([at(400 * (1 - FADE / 2))], heights(null, false))).toBe(0b0110);
  // Where only the empty level draws, nothing draws: the coarsest is not wanted for it.
  expect(levelsToLoad([at(5)], heights())).toBe(0b1000);
  expect(levelsToLoad([at(5), at(50)], heights())).toBe(0b1100);
  expect(levelsToLoad([], heights())).toBe(0);
});

it("keeps in use the levels needed, the loaded stand-in of each missing one that draws something, and the coarsest", () => {
  const drawn = levels();
  // Level 1 missing: level 2 draws in its place; level 3 is empty, so the coarsest that draws is level 2.
  expect(levelsInUse(0b0011, 0b0101, drawn)).toBe(0b0111);
  expect(levelsInUse(0b0001, 0b0111, drawn)).toBe(0b0101);
  expect(levelsInUse(0, 0b0111, drawn)).toBe(0b0100);
  // Nothing coarser is loaded: a missing level waits, with nothing in its place.
  expect(levelsInUse(0b0100, 0b0001, drawn)).toBe(0b0100);
});

it("wants every level a range of heights draws, and only the forced level with one", () => {
  expect(levelsToLoad([[5, 1000]], heights())).toBe(0b1111);
  expect(levelsToLoad([at(1000), at(50)], heights())).toBe(0b0101);
  expect(levelsToLoad([at(1000)], heights(1))).toBe(0b0110);
});

it.each([0, 0b001])("skips the source when a derived level covers every height, even for an unbounded range (empty mask %i)", (empty) => {
  const table = new LevelHeights(
    drawLevels(
      [Infinity, Infinity, 100].map((maxPixels) => ({ maxPixels })),
      empty,
      null,
      true,
    ),
  );
  expect(levelsToLoad([[0, Infinity]], table)).toBe(0b110);
  expect(levelsToLoad([at(1e6)], table)).toBe(0b110);
  expect(levelsToLoad([at(50)], table)).toBe(0b100);
});

it("draws at every height what levelsToDraw draws, loaded or not, and only within a hair of a change what is beyond it too", () => {
  const thresholds = [Infinity, 517.3, 211.9, 47.03, 12.5, 3.3];
  const edges = thresholds.slice(1).flatMap((maxPixels) => [maxPixels, maxPixels * (1 - FADE)]);
  const steps = [-1e-2, -1e-6, -1e-7, 0, 1e-7, 1e-6, 1e-2];
  const asked = [0, 1e-3, 30, 300, 1e6, 3e38, ...edges.flatMap((edge) => steps.map((step) => edge * (1 + step)))];
  for (const [forced, fades] of [
    [null, true],
    [null, false],
    [2, true],
  ] as const) {
    // Level 4 draws nothing.
    const encoded = drawLevels(
      thresholds.map((maxPixels) => ({ maxPixels })),
      0b10000,
      forced,
      fades,
    );
    for (const loaded of [0b111111, 0b101011, 0b011000, 0b000001]) {
      const table = new LevelHeights(encoded, loaded);
      for (const height of asked) {
        const drawn = drawnBits(levelsToDraw(height, encoded, loaded, loaded, 1));
        const found = table.drawnIn(height, height);
        const near = edges.some((edge) => Math.abs(height / edge - 1) < 1e-3);
        expect(near ? found & drawn : found, `${height} (forced ${forced}, fades ${fades}, loaded ${loaded})`).toBe(drawn);
      }
    }
  }
});

it("draws only what the levels before or after draw while an arrival is under way", () => {
  const encoded = drawLevels(
    [Infinity, 400, 100, 10].map((maxPixels) => ({ maxPixels })),
    0,
    null,
    true,
  );
  const before = 0b1100;
  const loaded = 0b1110;
  const now = new LevelHeights(encoded, loaded);
  const then = new LevelHeights(encoded, before);
  for (let height = 0.5; height < 600; height *= 1.03)
    for (const progress of [0, 0.1, 1 / 3, 0.5, 2 / 3, 0.9]) {
      const drawn = drawnBits(levelsToDraw(height, encoded, loaded, before, progress));
      expect(drawn & ~(now.drawnIn(height, height) | then.drawnIn(height, height)), `${height} at ${progress}`).toBe(0);
    }
});
