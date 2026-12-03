import * as THREE from "three/webgpu";
import { Lod } from "@drawcall/lod";
import { screenScale } from "./screen.ts";
import { CELL, CELLS, EXTENT, type Terrain } from "./terrain.ts";

/** Cells along a tile's edge: the ground's grid is cut into square tiles, each drawn at a level of its own. */
const TILE = 30;
/** Every how many cells of the grid each level of a tile takes a vertex: the finest first, each dividing `TILE`. */
const STRIDES = [1, 2, 5, 10, 30];
/** The largest height error a tile's level may show on screen (pixels, as `screenScale` measures them). */
const TOLERANCE = 1;
/** How far the flat ring of ground around the grid reaches, to the haze. */
const HORIZON = 40000;

interface Level {
  /** How far (m) its surface strays from the grid's at most; it lies at or below the grid's. */
  error: number;
  /** Its triangles, skirts included, as indices into the mesh's vertices. */
  index: Uint32Array;
}

interface Tile {
  box: THREE.Box3;
  levels: Level[];
  /** The level drawn now. */
  shown: Level | null;
}

const eye = new THREE.Vector3();

/**
 * The ground as one draw: the grid in tiles, each at the coarsest level whose error stays within `TOLERANCE` pixels
 * from the camera (see `update`), and a flat ring around them out to the horizon. A coarser level takes every few grid
 * points, lowered by as much as its surface would rise above the grid's anywhere, so it lies just below the ground
 * that `Terrain.height` describes: what stands on the ground (roads lie a centimetre above it) never sinks into it, and
 * floats by less than the level's error. Each level hangs skirts from its edges down past any neighbour's, closing the
 * seams between levels.
 */
export class TerrainMesh extends THREE.Mesh<THREE.BufferGeometry, THREE.Material> {
  private readonly tiles: Tile[] = [];
  /** The ring's triangles, drawn first. */
  private readonly ring: Uint32Array;
  private readonly index: THREE.BufferAttribute;

  constructor(terrain: Terrain, material: THREE.Material) {
    super(new THREE.BufferGeometry(), material);
    this.name = "terrain";
    this.receiveShadow = true;
    const count = CELLS / TILE;
    if (!Number.isInteger(count) || STRIDES.some((stride) => TILE % stride !== 0)) throw new Error("TerrainMesh: tiles must divide the grid, strides a tile");
    const fits = Array.from({ length: count }, (_, tj) => Array.from({ length: count }, (_, ti) => STRIDES.map((stride) => fit(terrain, ti, tj, stride))));
    /** The largest error of tile (ti, tj)'s levels; none past the grid. */
    const worst = (ti: number, tj: number) => Math.max(0, ...(fits[tj]?.[ti] ?? []).map(({ error }) => error));
    const vertices = new Vertices(terrain);
    fits.forEach((row, tj) =>
      row.forEach((levels, ti) => {
        const skirt = Math.max(worst(ti, tj), worst(ti - 1, tj), worst(ti + 1, tj), worst(ti, tj - 1), worst(ti, tj + 1)) + 0.1;
        const box = new THREE.Box3();
        for (let j = tj * TILE; j <= (tj + 1) * TILE; j++)
          for (let i = ti * TILE; i <= (ti + 1) * TILE; i++) box.expandByPoint(new THREE.Vector3(-EXTENT + i * CELL, terrain.at(i, j), -EXTENT + j * CELL));
        box.min.y -= worst(ti, tj);
        this.tiles.push({ box, levels: levels.map(({ stride, error, lift }) => ({ error, index: vertices.tile(ti, tj, stride, lift, skirt) })), shown: null });
      }),
    );
    // the ring's skirt reaches below every level of the tiles meeting at a grid point on its edge
    const tilesAt = (k: number) => [Math.min(Math.floor(k / TILE), count - 1), Math.max(Math.ceil(k / TILE) - 1, 0)];
    this.ring = vertices.ring((i, j) => Math.max(...tilesAt(i).flatMap((ti) => tilesAt(j).map((tj) => worst(ti, tj)))) + 0.1);
    const finest = this.tiles.reduce((sum, { levels }) => sum + Math.max(...levels.map(({ index }) => index.length)), 0);
    this.index = new THREE.BufferAttribute(new Uint32Array(this.ring.length + finest), 1);
    this.index.array.set(this.ring);
    vertices.write(this.geometry);
    this.geometry.setIndex(this.index);
    this.geometry.computeBoundingSphere();
    this.select((tile) => tile.levels.length - 1);
  }

  /** Picks each tile's level for `camera` on a screen `height` CSS pixels tall. */
  update(camera: THREE.Camera, height: number): void {
    const scale = screenScale(camera, height, Lod.quality);
    eye.setFromMatrixPosition(camera.matrixWorld);
    this.select((tile) => {
      const distance = tile.box.distanceToPoint(eye);
      // the coarsest level within the tolerance; the finest, of no error, always is
      let level = 0;
      tile.levels.forEach(({ error }, l) => {
        if (error * scale <= TOLERANCE * distance) level = l;
      });
      return level;
    });
  }

  /** Draws each tile at the level `pick` gives it; uploads the indices only if that changed any. */
  private select(pick: (tile: Tile) => number): void {
    // the indices from the first tile that changed on are written and uploaded; the ring's and those before stay
    let end = this.ring.length;
    let first: number | null = null;
    for (const tile of this.tiles) {
      const level = tile.levels[pick(tile)];
      if (!level) throw new Error("TerrainMesh: no level fits");
      if (level !== tile.shown) first ??= end;
      tile.shown = level;
      if (first !== null) this.index.array.set(level.index, end);
      end += level.index.length;
    }
    if (first === null) return;
    this.geometry.setDrawRange(0, end);
    this.index.addUpdateRange(first, end - first);
    this.index.needsUpdate = true;
  }
}

/**
 * How a tile's level taking every `stride`th grid point fits the grid: `lift`, the most its surface rises above the
 * grid's, and `error`, the height of the band its surface strays within. Its triangles are split along the same
 * diagonal as the grid's, so its edges run along the grid's and the two surfaces differ most at grid points.
 */
function fit(terrain: Terrain, ti: number, tj: number, stride: number): { stride: number; error: number; lift: number } {
  let above = 0;
  let below = 0;
  for (let j = tj * TILE; j <= (tj + 1) * TILE; j++)
    for (let i = ti * TILE; i <= (ti + 1) * TILE; i++) {
      // the level's cell holding grid point (i, j), and where in it the point lies
      const i0 = Math.min(i - ((i - ti * TILE) % stride), (ti + 1) * TILE - stride);
      const j0 = Math.min(j - ((j - tj * TILE) % stride), (tj + 1) * TILE - stride);
      const fx = (i - i0) / stride;
      const fz = (j - j0) / stride;
      const h00 = terrain.at(i0, j0);
      const h11 = terrain.at(i0 + stride, j0 + stride);
      const h10 = terrain.at(i0 + stride, j0);
      const h01 = terrain.at(i0, j0 + stride);
      const level = fx + fz <= 1 ? h00 + (h10 - h00) * fx + (h01 - h00) * fz : h11 + (h01 - h11) * (1 - fx) + (h10 - h11) * (1 - fz);
      above = Math.max(above, level - terrain.at(i, j));
      below = Math.max(below, terrain.at(i, j) - level);
    }
  return { stride, error: above + below, lift: above };
}

/** The mesh's vertices as they are added: position, normal (the grid's, so lighting holds across levels) and uv (x, z). */
class Vertices {
  private readonly position: number[] = [];
  private readonly normal: number[] = [];
  private readonly uv: number[] = [];

  constructor(private readonly terrain: Terrain) {}

  /** Adds grid point (i, j), `drop` metres lower, and returns its index. */
  private grid(i: number, j: number, drop: number): number {
    const at = (a: number, b: number) => this.terrain.at(a, b);
    const normal = new THREE.Vector3(at(i - 1, j) - at(i + 1, j), 2 * CELL, at(i, j - 1) - at(i, j + 1)).normalize();
    return this.add(-EXTENT + i * CELL, at(i, j) - drop, -EXTENT + j * CELL, normal);
  }

  private add(x: number, y: number, z: number, normal: THREE.Vector3): number {
    this.position.push(x, y, z);
    this.normal.push(normal.x, normal.y, normal.z);
    this.uv.push(x, z);
    return this.position.length / 3 - 1;
  }

  /** A tile's level: its grid points lowered by `lift`, and skirts `skirt` metres deep around it, facing out. */
  tile(ti: number, tj: number, stride: number, lift: number, skirt: number): Uint32Array {
    const m = TILE / stride;
    const first = this.position.length / 3;
    const point = (a: number, b: number, drop: number) => this.grid(ti * TILE + a * stride, tj * TILE + b * stride, drop);
    for (let b = 0; b <= m; b++) for (let a = 0; a <= m; a++) point(a, b, lift);
    const vertex = (a: number, b: number) => first + b * (m + 1) + a;
    const index: number[] = [];
    for (let b = 0; b < m; b++)
      for (let a = 0; a < m; a++) {
        // split along (a, b + 1)–(a + 1, b), as the grid is (see Terrain.height); counter-clockwise seen from above
        index.push(vertex(a, b), vertex(a, b + 1), vertex(a + 1, b), vertex(a + 1, b), vertex(a, b + 1), vertex(a + 1, b + 1));
      }
    for (const edge of edgesOf(m)) {
      const low = edge.map(([a, b]) => point(a, b, lift + skirt));
      skirtOf(
        edge.map(([a, b]) => vertex(a, b)),
        low,
        index,
      );
    }
    return new Uint32Array(index);
  }

  /**
   * The flat ring around the grid out to `HORIZON` at height 0, its inner edge on the grid's edge, and a skirt
   * `skirt(i, j)` metres deep hanging from that edge at grid point (i, j), facing in: it closes the gap down to the
   * lowered edge of a tile's level.
   */
  ring(skirt: (i: number, j: number) => number): Uint32Array {
    const made = new Map<string, number>();
    // grid point (i, j), or for -1 and CELLS + 1 the horizon that way
    const vertex = (i: number, j: number): number => {
      const key = `${i},${j}`;
      const known = made.get(key);
      if (known !== undefined) return known;
      const out = (k: number) => (k < 0 ? -HORIZON : k > CELLS ? HORIZON : -EXTENT + k * CELL);
      const inside = i >= 0 && j >= 0 && i <= CELLS && j <= CELLS;
      const v = inside ? this.grid(i, j, 0) : this.add(out(i), 0, out(j), new THREE.Vector3(0, 1, 0));
      made.set(key, v);
      return v;
    };
    const index: number[] = [];
    for (let j = -1; j <= CELLS; j++)
      for (let i = -1; i <= CELLS; i++) {
        if (i >= 0 && j >= 0 && i < CELLS && j < CELLS) continue;
        index.push(vertex(i, j), vertex(i, j + 1), vertex(i + 1, j), vertex(i + 1, j), vertex(i, j + 1), vertex(i + 1, j + 1));
      }
    for (const edge of edgesOf(CELLS)) {
      const low = edge.map(([i, j]) => this.grid(i, j, skirt(i, j)));
      // walked backwards, the skirt faces into the square
      skirtOf(edge.map(([i, j]) => vertex(i, j)).reverse(), low.reverse(), index);
    }
    return new Uint32Array(index);
  }

  write(geometry: THREE.BufferGeometry): void {
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(this.position, 3));
    geometry.setAttribute("normal", new THREE.Float32BufferAttribute(this.normal, 3));
    geometry.setAttribute("uv", new THREE.Float32BufferAttribute(this.uv, 2));
  }
}

/** The points along each edge of a square `m` cells wide, walked so that a skirt hung from them faces out of it. */
function edgesOf(m: number): [number, number][][] {
  const walks: ((k: number) => [number, number])[] = [(k) => [m - k, 0], (k) => [0, k], (k) => [k, m], (k) => [m, m - k]];
  return walks.map((walk) => Array.from({ length: m + 1 }, (_, k) => walk(k)));
}

/** Adds to `index` a skirt from the vertices `top` down to `low`, facing to the right of the walk from first to last, seen from above. */
function skirtOf(top: number[], low: number[], index: number[]): void {
  for (let k = 0; k + 1 < top.length; k++) {
    const [t0, t1, l0, l1] = [top[k], top[k + 1], low[k], low[k + 1]];
    if (t0 === undefined || t1 === undefined || l0 === undefined || l1 === undefined) throw new Error("TerrainMesh: a skirt's rows differ");
    index.push(t0, l0, t1, t1, l0, l1);
  }
}
