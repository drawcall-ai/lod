import {
  Box3,
  Matrix4,
  type InstancedBufferAttribute,
  Sphere,
  Vector3,
  type Frustum,
  type StorageBufferAttribute,
  type StorageInstancedBufferAttribute,
} from "three/webgpu";
import { at } from "../at.js";
import { isBox3, isStorageBuffer, isStorageInstanced } from "../three.js";
import type { LocalCamera } from "./camera.js";
import type { Cull } from "./cull.js";
import type { Measured } from "./instances.js";
import { NO_LIVE_COUNT } from "./rows.js";
import type { InstanceShape } from "./shape.js";

// Which of a Lod's instances a camera sees, cluster by cluster, and the heights they can have on its screen: what
// loads, which level meshes draw, and which instances the GPU sorts. Without clusters, the first `count` instances are
// one cluster bounded by `boundingBox`, else by what the CPU measures of a CPU instanceMatrix.

/**
 * A range of a Lod's instances, `count` from `start`, which draw inside `boundingBox` in the Lod's space, with the
 * smallest scale of their matrices' longest axes and the largest stretch of any direction when known.
 */
export interface LodCluster {
  start: number;
  count: number;
  boundingBox: Box3;
  minScale?: number;
  maxScale?: number;
  /**
   * How many of the range's instances are live, from its start, as a GPU pass writes it: the u32 at `index` of
   * `attribute`, a storage attribute of one u32 per item, read at every sort. `count` stays the most the range
   * holds, which its lists and box are made for. Every cluster of a Lod with a liveCount shares one `attribute`.
   */
  liveCount?: LodLiveCount;
}

/** Where a cluster's live count lies (see `LodCluster.liveCount`). */
export interface LodLiveCount {
  attribute: StorageBufferAttribute | StorageInstancedBufferAttribute;
  index: number;
}

/**
 * A cluster as the CPU tests it: its range clipped to `count`, its box grown for survivors (none if unbounded), its
 * scales and its liveCount.
 */
interface Area {
  start: number;
  size: number;
  box: Box3 | null;
  /** What `box` holds while there is one: a copy, so that edits of the cluster wait for `clustersNeedUpdate`. */
  readonly grown: Box3;
  low: number;
  high: number;
  liveCount: LodLiveCount | undefined;
}

const measuredScratch = new Box3();
const single = new Matrix4();
const centre = new Vector3();
const centreBox = new Box3();
const size3 = new Vector3();

/**
 * A Lod's clusters that hold instances, as the CPU tests them, which every camera's view reads (see ClusterView):
 * taken in at an update, checked and bounded. Clusters are kept until what they are made from changes; the one area
 * of a Lod without clusters is taken in at every update.
 */
export class Areas {
  /** One per cluster that holds instances. */
  readonly list: Area[] = [];
  /** Whether nothing bounds the instances: a storage instanceMatrix with neither clusters nor a boundingBox. */
  unbounded = false;
  /** How far survivors of a cullDistance grow, which the areas' boxes are grown for. */
  grow = 1;
  /** Every Area made, those of `list` first. */
  private readonly pool: Area[] = [];
  /**
   * The clusters last taken in, null without, and what else their areas read, besides `grow`: `take` takes them in
   * again only once some of it changed.
   */
  private clusters: readonly LodCluster[] | null = null;
  private count = 0;
  private capacity = 0;
  /** Whether a cluster lacks `minScale` or `maxScale`, so that its area reads the measured scales below. */
  private readsMeasured = false;
  private minScale: number | undefined = undefined;
  private maxScale: number | undefined = undefined;
  private originReach = 0;

  /**
   * Take in the clusters of `lod` as they are now, checked (see `checkClusters`), their boxes grown by how far
   * survivors of a cullDistance grow past them, by up to `grow`, about their origins; and bound them all into
   * `bounds`: what the level meshes are culled and boxed by, which three's Box3.setFromObject reads. Unbounded
   * instances give an infinite sphere and an empty box. Clusters are taken in again only once `clusters` is assigned
   * anew, `clustersNeedUpdate` is set, or a count, `grow`, the shape's reach or measured scales an area reads changed.
   */
  take(lod: ClusterSource, measured: Measured | null, shape: InstanceShape, grow: number, bounds: { sphere: Sphere; box: Box3 }): void {
    const { clusters, count } = lod;
    const capacity = lod.instanceMatrix.count;
    const { originReach } = shape;
    if (
      clusters &&
      !lod.clustersNeedUpdate &&
      clusters === this.clusters &&
      count === this.count &&
      capacity === this.capacity &&
      (!this.readsMeasured || (measured?.minScale === this.minScale && measured?.maxScale === this.maxScale)) &&
      grow === this.grow &&
      originReach === this.originReach
    )
      return;
    if (clusters) checkClusters(clusters, capacity);
    this.list.length = 0;
    this.unbounded = false;
    this.readsMeasured = false;
    if (!clusters) {
      const boundingBox = lod.boundingBox ?? (measured && measuredBox(measured, shape, measuredScratch));
      this.add({ start: 0, count, boundingBox }, count, measured, shape, grow);
    } else
      for (const cluster of clusters) {
        this.readsMeasured ||= cluster.minScale === undefined || cluster.maxScale === undefined;
        this.add(cluster, count, measured, shape, grow);
      }
    this.clusters = clusters ?? null;
    this.count = count;
    this.capacity = capacity;
    this.minScale = measured?.minScale;
    this.maxScale = measured?.maxScale;
    this.grow = grow;
    this.originReach = originReach;
    bounds.box.makeEmpty();
    for (const { box } of this.list) {
      if (box) bounds.box.union(box);
      else this.unbounded = true;
    }
    if (this.unbounded) bounds.sphere.set(bounds.sphere.center.set(0, 0, 0), Infinity);
    else if (bounds.box.isEmpty()) bounds.sphere.makeEmpty();
    else bounds.box.getBoundingSphere(bounds.sphere);
  }

  /** Add the area of `cluster`, its box null for none, clipped to the first `count` instances, unless it holds none. */
  private add(
    cluster: Omit<LodCluster, "boundingBox"> & { boundingBox: Box3 | null },
    count: number,
    measured: Measured | null,
    shape: InstanceShape,
    grow: number,
  ): void {
    const { start, boundingBox: box, minScale, maxScale, liveCount } = cluster;
    const size = Math.min(cluster.count, count - start);
    if (size <= 0 || box?.isEmpty()) return;
    const area = this.pool[this.list.length] ?? { start: 0, size: 0, box: null, grown: new Box3(), low: 0, high: 0, liveCount: undefined };
    this.pool[this.list.length] = area;
    this.list.push(area);
    area.start = start;
    area.size = size;
    area.liveCount = liveCount;
    area.low = minScale ?? measured?.minScale ?? 0;
    area.high = maxScale ?? measured?.maxScale ?? (box && shape.extent > 0 ? box.getSize(size3).length() / shape.extent : Infinity);
    area.box = box && area.grown.copy(box).expandByScalar(shape.originReach * area.high * (grow - 1));
  }
}

/** What a camera sees of a Lod's instances (see `ClusterView.see`). */
export class ClusterView {
  /** The ranges the camera sees, start, count and item of `liveCounts` (NO_LIVE_COUNT for none), flat, clipped to `count`. */
  readonly ranges: number[] = [];
  /** The live counts of the ranges seen; null while none has one. */
  liveCounts: LodLiveCount["attribute"] | null = null;
  /** How many instances the ranges hold. */
  instances = 0;
  /** Whether every range seen lies wholly inside the camera's frustum. */
  inside = true;
  /** The heights the instances of every cluster within cullDistance can have, shortest and tallest: what loads. */
  readonly heights: [number, number][] = [];
  /** The same, of the clusters seen: what draws. */
  readonly seen: [number, number][] = [];
  /**
   * See the instances of `lod`, as `areas` took them in, from `camera` through `frustum`, both in the Lod's space,
   * thinned out by `cull`.
   */
  see(areas: Areas, lod: ClusterSource, measured: Measured | null, shape: InstanceShape, frustum: Frustum, camera: LocalCamera, cull: Cull | null): void {
    this.ranges.length = this.heights.length = this.seen.length = 0;
    this.instances = 0;
    this.liveCounts = null;
    this.inside = true;
    const { grow } = areas;
    for (const { start, size, box, low, high, liveCount } of areas.list) {
      if (cull && box && box.distanceToPoint(cull.eye) >= cull.far) continue;
      const heights = heightsIn(box, low, high * grow, shape, camera);
      this.heights.push(heights);
      if (box && !frustum.intersectsBox(box)) continue;
      // A one-instance range with a CPU matrix has a known height, however loose its cluster's box.
      this.seen.push(size === 1 && measured && grow === 1 ? instanceHeights(lod, start, shape, camera) : heights);
      this.ranges.push(start, size, liveCount?.index ?? NO_LIVE_COUNT);
      if (liveCount) this.liveCounts = liveCount.attribute;
      this.instances += size;
      this.inside &&= box !== null && inside(frustum, box);
    }
  }
}

/** What clusters a Lod's instances: the InstancedMesh-shaped fields of a Lod. */
export interface ClusterSource {
  readonly instanceMatrix: InstancedBufferAttribute;
  readonly count: number;
  readonly boundingBox: Box3 | null;
  readonly clusters: readonly LodCluster[] | undefined;
  readonly clustersNeedUpdate: boolean;
}

/** The box around `measured`'s instances at every level and its sway. */
export function measuredBox({ originBox, maxScale }: Measured, shape: InstanceShape, into = new Box3()): Box3 {
  if (originBox.isEmpty()) return into.makeEmpty();
  return into.copy(originBox).expandByScalar(shape.originReach * maxScale);
}

/**
 * The heights on `camera`'s screen that instances inside `box` (anywhere for none) scaled from `low` to `high` can have:
 * the shortest at its farthest, the tallest at its nearest.
 */
function heightsIn(box: Box3 | null, low: number, high: number, { source }: InstanceShape, { eye, scale, ortho }: LocalCamera): [number, number] {
  const diameter = 2 * source.radius * scale;
  if (ortho) return [diameter * low, diameter * high];
  if (!box) return [0, Infinity];
  const near = Math.max(box.distanceToPoint(eye), 1e-6);
  return [(diameter * low) / farthest(box, eye), (diameter * high) / near];
}

/** The heights instance `start` of `lod`, read from its CPU matrix, can have as the GPU measures it. */
function instanceHeights(lod: ClusterSource, start: number, shape: InstanceShape, camera: LocalCamera): [number, number] {
  single.fromArray(lod.instanceMatrix.array, start * 16);
  const scale = single.getMaxScaleOnAxis();
  // Bound the roundoff of the GPU's f32 matrix × centre and of subtracting its f32 eye, at large world coordinates too.
  const roundoff =
    2 ** -20 * (centre.setFromMatrixPosition(single).manhattanLength() + scale * shape.source.center.manhattanLength() + camera.eye.manhattanLength());
  centre.copy(shape.source.center).applyMatrix4(single);
  return heightsIn(centreBox.set(centre, centre).expandByScalar(roundoff), scale, scale, shape, camera);
}

/** The distance from `point` to the farthest point of `box`. */
function farthest(box: Box3, point: Vector3): number {
  const { min, max } = box;
  return Math.hypot(
    Math.max(Math.abs(point.x - min.x), Math.abs(point.x - max.x)),
    Math.max(Math.abs(point.y - min.y), Math.abs(point.y - max.y)),
    Math.max(Math.abs(point.z - min.z), Math.abs(point.z - max.z)),
  );
}

/** Whether `box` lies wholly inside `frustum`: its corner nearest each plane's outside lies inside. */
function inside(frustum: Frustum, box: Box3): boolean {
  return frustum.planes.every(({ normal, constant }) => {
    const x = normal.x > 0 ? box.min.x : box.max.x;
    const y = normal.y > 0 ? box.min.y : box.max.y;
    const z = normal.z > 0 ? box.min.z : box.max.z;
    return normal.x * x + normal.y * y + normal.z * z + constant > 0;
  });
}

/**
 * Throws unless `clusters` are ranges of a Lod's `capacity` instances, disjoint, each with a box, its scales and its
 * liveCount as `LodCluster` says.
 */
export function checkClusters(clusters: readonly LodCluster[], capacity: number): void {
  let shared: LodLiveCount["attribute"] | null = null;
  clusters.forEach(({ start, count, boundingBox, minScale, maxScale, liveCount }, i) => {
    if (!Number.isInteger(start) || !Number.isInteger(count) || start < 0 || count < 0 || start + count > capacity)
      throw new RangeError(`Lod: cluster ${i}, ${count} instances from ${start}, passes the ${capacity} of its instanceMatrix`);
    if (!isBox3(boundingBox)) throw new TypeError(`Lod: cluster ${i} has no boundingBox`);
    if (minScale !== undefined && !(minScale >= 0 && Number.isFinite(minScale)))
      throw new RangeError(`Lod: cluster ${i}'s minScale must be finite and >= 0, not ${minScale}`);
    if (maxScale !== undefined && !(maxScale >= (minScale ?? 0) && Number.isFinite(maxScale)))
      throw new RangeError(`Lod: cluster ${i}'s maxScale must be finite and >= its minScale, not ${maxScale}`);
    if (liveCount) shared = checkLiveCount(liveCount, i, shared);
  });
  const sorted = [...clusters.keys()].filter((i) => at(clusters, i).count > 0).sort((a, b) => at(clusters, a).start - at(clusters, b).start);
  for (let k = 1; k < sorted.length; k++) {
    const [before, after] = [at(sorted, k - 1), at(sorted, k)];
    if (at(clusters, before).start + at(clusters, before).count > at(clusters, after).start)
      throw new RangeError(`Lod: clusters ${before} and ${after} overlap: clusters are disjoint`);
  }
}

/** Throws unless `liveCount`, cluster `i`'s, is a u32 of a storage attribute, `shared` if another cluster's was; its attribute. */
function checkLiveCount({ attribute, index }: LodLiveCount, i: number, shared: LodLiveCount["attribute"] | null): LodLiveCount["attribute"] {
  if (!(isStorageBuffer(attribute) || isStorageInstanced(attribute)) || !(attribute.array instanceof Uint32Array) || attribute.itemSize !== 1)
    throw new TypeError(`Lod: cluster ${i}'s liveCount.attribute must be a storage attribute of one u32 per item`);
  if (!Number.isInteger(index) || index < 0 || index >= attribute.count)
    throw new RangeError(`Lod: cluster ${i}'s liveCount.index, ${index}, is not one of its attribute's ${attribute.count} items`);
  if (shared && shared !== attribute) throw new TypeError(`Lod: cluster ${i}'s liveCount.attribute differs from another cluster's: a Lod's clusters share one`);
  return attribute;
}
