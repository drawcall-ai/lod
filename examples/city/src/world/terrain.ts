import * as THREE from "three/webgpu";
import seedrandom from "seedrandom";

/** Half the edge of the detailed square of ground; the world's content lies within it. */
export const EXTENT = 2400;
/** Grid spacing of the detailed ground (m). */
export const CELL = 16;
/** Cells along each side of the detailed square. */
export const CELLS = Math.round((2 * EXTENT) / CELL);

/**
 * Gentle rolling ground. Heights live on a grid and between grid points are interpolated
 * over the same two triangles per cell as the mesh draws at its finest (see TerrainMesh),
 * so anything placed with `height` stands on the drawn surface, or above a coarser level of
 * it by at most that level's error, which stays under a pixel on screen. The relief fades
 * to flat toward the edge of the detailed square, where a coarse flat ring takes over,
 * and the ground is at y = 0 at the origin, where the smallest detail lives.
 */
export class Terrain {
  readonly heights: Float32Array;

  /**
   * `flats` are sites the relief eases off around (the town, fields); `creek` cuts a
   * valley along its course, `depth` deep, except within 40 m of each `crossing` (where a
   * road passes over it at grade).
   */
  constructor(
    input:
      | Float32Array
      | { seed: number; flats: { x: number; z: number; radius: number }[]; creek: { course: THREE.Vector2[]; depth: number; crossings: THREE.Vector2[] } },
  ) {
    const n = CELLS + 1;
    if (input instanceof Float32Array) {
      if (input.length !== n * n || input.some((height) => !Number.isFinite(height))) throw new Error("Invalid terrain heightfield");
      this.heights = input;
      return;
    }
    const { seed, flats, creek } = input;
    this.heights = new Float32Array(n * n);
    const waves = seedrandom(String(seed));
    const terms = Array.from({ length: 6 }, (_, i) => {
      const angle = Math.PI * 2 * waves();
      const wavelength = 2600 / 1.7 ** i;
      return {
        kx: (Math.cos(angle) * 2 * Math.PI) / wavelength,
        kz: (Math.sin(angle) * 2 * Math.PI) / wavelength,
        phase: 6.3 * waves(),
        amplitude: 12 / 1.6 ** i,
      };
    });
    const raw = (x: number, z: number) => {
      let h = 0;
      for (const t of terms) h += t.amplitude * Math.sin(t.kx * x + t.kz * z + t.phase);
      // flatten toward the edge, and wherever a flat site (the town) needs it
      let relief = 1 - THREE.MathUtils.smoothstep(Math.max(Math.abs(x), Math.abs(z)), EXTENT * 0.8, EXTENT * 0.97);
      for (const f of flats) relief *= 0.25 + 0.75 * THREE.MathUtils.smoothstep(Math.hypot(x - f.x, z - f.z), f.radius * 0.6, f.radius * 1.3);
      // the creek's valley: a broad trough with the channel in its floor
      const d = distanceTo(creek.course, x, z);
      let cut = creek.depth * Math.exp(-((d / 35) ** 2)) + 0.8 * Math.exp(-((d / 4) ** 2));
      for (const c of creek.crossings) cut *= THREE.MathUtils.smoothstep(Math.hypot(x - c.x, z - c.y), 20, 40);
      return h * relief - cut;
    };
    const base = raw(0, 0);
    for (let j = 0; j < n; j++)
      for (let i = 0; i < n; i++)
        this.heights[j * n + i] = raw(-EXTENT + i * CELL, -EXTENT + j * CELL) - base * this.fade(-EXTENT + i * CELL, -EXTENT + j * CELL);
  }

  /** The origin offset fades out with the relief, so the outer ring stays at y = 0. */
  private fade(x: number, z: number): number {
    return 1 - THREE.MathUtils.smoothstep(Math.max(Math.abs(x), Math.abs(z)), EXTENT * 0.8, EXTENT * 0.97);
  }

  /** Height of grid point (i, j), the nearest on the grid for one beyond it. */
  at(i: number, j: number): number {
    const n = CELLS + 1;
    return this.heights[THREE.MathUtils.clamp(j, 0, CELLS) * n + THREE.MathUtils.clamp(i, 0, CELLS)] ?? 0;
  }

  /** Ground height at x, z, exactly on the drawn mesh at its finest; 0 outside the detailed square. */
  height(x: number, z: number): number {
    const u = (x + EXTENT) / CELL;
    const v = (z + EXTENT) / CELL;
    if (u < 0 || v < 0 || u >= CELLS || v >= CELLS) return 0;
    const i = Math.floor(u);
    const j = Math.floor(v);
    const fx = u - i;
    const fz = v - j;
    // each cell is split along its diagonal from (i, j + 1) to (i + 1, j), as TerrainMesh draws its finest level
    if (fx + fz <= 1) {
      const h00 = this.at(i, j);
      return h00 + (this.at(i + 1, j) - h00) * fx + (this.at(i, j + 1) - h00) * fz;
    }
    const h11 = this.at(i + 1, j + 1);
    return h11 + (this.at(i, j + 1) - h11) * (1 - fx) + (this.at(i + 1, j) - h11) * (1 - fz);
  }

  /** Slope of the ground: dh/dx and dh/dz at x, z. */
  slope(x: number, z: number): THREE.Vector2 {
    const e = 0.5;
    return new THREE.Vector2((this.height(x + e, z) - this.height(x - e, z)) / (2 * e), (this.height(x, z + e) - this.height(x, z - e)) / (2 * e));
  }
}

/** Distance from x, z to a polyline. */
function distanceTo(line: THREE.Vector2[], x: number, z: number): number {
  let best = Infinity;
  for (let i = 0; i + 1 < line.length; i++) {
    const a = line[i];
    const b = line[i + 1];
    if (!a || !b) continue;
    const dx = b.x - a.x;
    const dz = b.y - a.y;
    const t = Math.max(0, Math.min(1, ((x - a.x) * dx + (z - a.y) * dz) / (dx * dx + dz * dz)));
    best = Math.min(best, Math.hypot(x - a.x - t * dx, z - a.y - t * dz));
  }
  return best;
}
