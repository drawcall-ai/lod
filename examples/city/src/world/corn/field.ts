import { HERO_VARIANT, BLOCK, plantTurn, type Plant } from "../../../public/corn-plant/layout.ts";
import * as THREE from "three/webgpu";
import seedrandom from "seedrandom";
import { tileKey, type NearTile, type TileCluster } from "../near-tiles.ts";
import type { Range } from "../scatter.ts";
import { axes, type Field, type Plan } from "../plan.ts";
import type { Terrain } from "../terrain.ts";
import type { Wall } from "../../../public/corn-plant/block/model.ts";

/** A side of a block on its field's boundary: rows end there (`x`) or run along it (`z`), on the block's +side or, turned, its -side. */
export interface TileWall {
  wall: Wall;
  turned: boolean;
}

/** A block of a field. */
export interface Tile {
  design: number;
  /** Block frame: field axes sheared to follow the ground, centred on the ground, maybe turned half round. */
  matrix: THREE.Matrix4;
  /** Middle of the block at `top` above the ground. */
  centre: THREE.Vector3;
  field: Field;
  /** Turned half round. */
  flip: boolean;
  walls: TileWall[];
}

/** The fields cut into block tiles, each with one of `designs` designs, its frame and outer walls; `top` is the height of the tiles' centres. */
export function cut(plan: Plan, designs: number, top: number): Tile[] {
  const tiles: Tile[] = [];
  for (const [f, field] of plan.fields.entries()) {
    const { x: ax, z: az } = axes(field.angle);
    const r = seedrandom(String(100 + f));
    const across = (2 * field.halfX) / BLOCK;
    const along = (2 * field.halfZ) / BLOCK;
    for (let j = 0; j < along; j++)
      for (let i = 0; i < across; i++) {
        const lx = -field.halfX + (i + 0.5) * BLOCK;
        const lz = -field.halfZ + (j + 0.5) * BLOCK;
        const cx = field.x + ax.x * lx + az.x * lz;
        const cz = field.z + ax.y * lx + az.y * lz;
        const flip = r() < 0.5;
        const s = flip ? -1 : 1;
        const slope = plan.terrain.slope(cx, cz);
        const x = new THREE.Vector3(s * ax.x, s * (slope.x * ax.x + slope.y * ax.y), s * ax.y);
        const z = new THREE.Vector3(s * az.x, s * (slope.x * az.x + slope.y * az.y), s * az.y);
        const matrix = new THREE.Matrix4().makeBasis(x, new THREE.Vector3(0, 1, 0), z).setPosition(cx, plan.terrain.height(cx, cz), cz);
        const centre = new THREE.Vector3(0, top, 0).applyMatrix4(matrix);
        // outer sides in the field's frame (sign), seen from the block turned or not
        const walls: TileWall[] = [];
        const addWall = (wall: Wall, sign: number) => walls.push({ wall, turned: sign * s < 0 });
        if (i === 0) addWall("x", -1);
        if (i + 1 >= across) addWall("x", 1);
        if (j === 0) addWall("z", -1);
        if (j + 1 >= along) addWall("z", 1);
        tiles.push({
          design: Math.floor(designs * r()),
          matrix,
          centre,
          field,
          flip,
          walls,
        });
      }
  }
  return tiles;
}

/** Smooth 0–1 variation over a field, in patches of a few dozen metres. */
export function vigour(at: THREE.Vector3): number {
  return 0.5 + 0.25 * Math.sin(at.x / 37 + at.z / 53) + 0.25 * Math.sin(at.x / 23 - at.z / 41 + 1.7);
}

/**
 * Where the hero plant stands, whatever the layout: near the origin in the first field,
 * of the third variant, turned so that the tour finds its ladybird's leaf facing it.
 */
const HERO = { x: -0.0976, z: -0.3804, yaw: 3.5625, variant: HERO_VARIANT };

/** The hero plant's spot, and the field plant it stands in place of (the nearest): its tile, its index in the tile's design. */
export function heroSpot(
  tiles: Tile[],
  designs: Plant[][],
): {
  tile: number;
  plant: number;
  at: THREE.Vector3;
  yaw: number;
  variant: number;
} {
  let best = { tile: -1, plant: -1, distance: Infinity };
  const p = new THREE.Vector3();
  tiles.forEach((tile, t) => {
    if (Math.hypot(tile.centre.x - HERO.x, tile.centre.z - HERO.z) > BLOCK) return;
    designs[tile.design]?.forEach((plant, k) => {
      p.set(plant.x, 0, plant.z).applyMatrix4(tile.matrix);
      const distance = Math.hypot(p.x - HERO.x, p.z - HERO.z);
      if (distance < best.distance) best = { tile: t, plant: k, distance };
    });
  });
  if (best.tile < 0) throw new Error("no corn plant near the hero's spot");
  return { tile: best.tile, plant: best.plant, at: new THREE.Vector3(HERO.x, 0, HERO.z), yaw: HERO.yaw, variant: HERO.variant };
}

/** A plant's turn in the world: its own, after the field's and the block's half turn. */
function worldTurn(tile: Tile, plant: Plant, target: THREE.Quaternion): THREE.Quaternion {
  return plantTurn(plant, -tile.field.angle + (tile.flip ? Math.PI : 0), target);
}

/** A plant variant's instances: `perTile` per slot of `range`, each plant reaching `reach` from its origin. */
export interface PlantRange {
  range: Range;
  perTile: number;
  reach: number;
}

/** The edge of the buckets the tiles are found by, in metres. */
const BUCKET = 48;

/** The field tiles near the camera, written into a slot of each plant variant's range; the hero plant is left out. */
export class FieldTiles {
  private readonly matrix = new THREE.Matrix4();
  private readonly position = new THREE.Vector3();
  private readonly turn = new THREE.Quaternion();
  private readonly one = new THREE.Vector3(1, 1, 1);
  /** The tiles by the bucket their centre lies in (see `tileKey`): fields hold tens of thousands. */
  private readonly buckets = new Map<number, number[]>();
  /** The buckets that hold tiles lie within these, along x and z. */
  private readonly bounds = { min: new THREE.Vector2(Infinity, Infinity), max: new THREE.Vector2(-Infinity, -Infinity) };

  constructor(
    private readonly tiles: Tile[],
    private readonly designs: Plant[][],
    private readonly terrain: Terrain,
    private readonly hero: { tile: number; plant: number },
    /** Per plant variant, its instances. */
    private readonly variants: readonly PlantRange[],
  ) {
    tiles.forEach(({ centre }, t) => {
      const at = new THREE.Vector2(Math.floor(centre.x / BUCKET), Math.floor(centre.z / BUCKET));
      this.bounds.min.min(at);
      this.bounds.max.max(at);
      const key = tileKey(at.x, at.y);
      const bucket = this.buckets.get(key);
      if (bucket) bucket.push(t);
      else this.buckets.set(key, [t]);
    });
  }

  /** The tiles whose centres lie within `reach` of `eye`, nearest first. */
  near(eye: THREE.Vector3, reach: number): NearTile[] {
    const near: NearTile[] = [];
    const { min, max } = this.bounds;
    for (let j = Math.max(min.y, Math.floor((eye.z - reach) / BUCKET)); j <= Math.min(max.y, Math.floor((eye.z + reach) / BUCKET)); j++)
      for (let i = Math.max(min.x, Math.floor((eye.x - reach) / BUCKET)); i <= Math.min(max.x, Math.floor((eye.x + reach) / BUCKET)); i++)
        for (const t of this.buckets.get(tileKey(i, j)) ?? []) {
          const tile = this.tiles[t];
          if (!tile) throw new Error(`no corn tile ${t}`);
          const distance = tile.centre.distanceTo(eye);
          if (distance < reach) near.push({ tile: t, distance });
        }
    return near.sort((a, b) => a.distance - b.distance);
  }

  /** Writes tile `t`'s plants into slot `slot`, and gives a cluster per variant it has plants of. */
  fill(t: number, slot: number): TileCluster[] {
    const tile = this.tiles[t];
    if (!tile) throw new Error(`no corn tile ${t}`);
    const design = this.designs[tile.design];
    if (!design) throw new Error(`no corn design ${tile.design}`);
    const plants = design.filter((_, k) => t !== this.hero.tile || k !== this.hero.plant);
    return this.variants.flatMap(({ range, perTile, reach }, variant) => {
      const mine = plants.filter((plant) => plant.variant === variant);
      if (mine.length === 0) return [];
      const { node } = range;
      const start = range.start + slot * perTile;
      const boundingBox = new THREE.Box3();
      mine.forEach((plant, i) => {
        this.position.set(plant.x, 0, plant.z).applyMatrix4(tile.matrix);
        this.position.y = this.terrain.height(this.position.x, this.position.z);
        boundingBox.expandByPoint(this.position);
        worldTurn(tile, plant, this.turn);
        node.setMatrixAt(start + i, this.matrix.compose(this.position, this.turn, this.one));
      });
      node.instanceMatrix.addUpdateRange(start * 16, mine.length * 16);
      node.instanceMatrix.needsUpdate = true;
      const cluster = { start, count: mine.length, boundingBox: boundingBox.expandByScalar(reach), minScale: 1, maxScale: 1 };
      return [{ lod: range.lod, cluster }];
    });
  }
}
