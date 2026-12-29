import { Color, Object3D, type Box3, type Camera, type Mesh, type Sphere } from "three/webgpu";
import { at } from "../at.js";
import { prepareBounds } from "../levels/bounds.js";
import { disposeCopies } from "../dispose.js";
import { tintOf, type ThresholdedLevel } from "../levels/index.js";
import { has } from "../levels/draw.js";
import type { DrawnInstances } from "../levels/fade.js";
import type { PreparedLevel } from "../levels/manager.js";
import { refreshWind } from "../wind/index.js";
import type { Batch } from "./batch.js";
import { project, leave } from "./group.js";
import type { InstanceLists } from "./sort.js";
import { levelOrder } from "./opaque-sort.js";
import { freeMesh, levelMeshes, partsOf, type LevelMeshes, type Part } from "./meshes.js";
import type { IndirectDraw } from "./rows.js";
import type { InstanceShape } from "./shape.js";

/** What a Lod's level meshes draw with: its shape, lists and the instances they draw. */
export interface Drawing {
  readonly shape: InstanceShape;
  readonly lists: InstanceLists;
  /** What the level meshes draw: the Lod's instances, or while survivors scale, their scaled matrices. */
  readonly drawn: DrawnInstances;
}

/**
 * A Lod's level meshes: per level, the meshes drawing it with its debug tint, made from the level's object once there
 * is one and added to the Lod, and the source level's parts, which a raycast hits.
 */
export class MeshesByLevel {
  private readonly tints: Color[];
  /** Per level, its meshes and their indirect draws: none while it has no object. */
  private readonly byLevel: LevelMeshes[] = [];
  private sourceParts: readonly Part[] = [];

  constructor(
    /** The Lod, which holds the meshes. */
    private readonly parent: Object3D,
    /** Its levels: a level that joins gets its object, and one removed loses it. */
    private readonly levels: readonly ThresholdedLevel[],
    private readonly drawing: Drawing,
    /** Around every instance, survivors grown: what every level mesh is culled and boxed by. */
    private readonly bounds: { readonly sphere: Sphere; readonly box: Box3 },
    /** Sorts `camera`'s lists as `renderer` draws a mesh for it. */
    private readonly drawFor: (renderer: unknown, camera: Camera) => void,
  ) {
    this.tints = levels.map(() => new Color(1, 1, 1));
    levels.forEach(({ object }, i) => {
      const parts = object ? partsOf(object, i) : [];
      if (i === 0) this.sourceParts = parts;
      const made = this.meshesOf(parts, i);
      this.byLevel.push(made);
      for (const mesh of made.meshes) parent.add(mesh);
    });
    this.placeDraws();
    parent.addEventListener("added", this.register);
    parent.addEventListener("removed", this.leave);
  }

  private readonly register = () => this.byLevel.forEach((level) => level.register());
  private readonly leave = () => this.all().forEach(leave);

  /** The source level's parts, which a raycast hits. */
  get source(): readonly Part[] {
    return this.sourceParts;
  }

  /** The meshes drawing level `level`. */
  of(level: number): readonly Mesh[] {
    return at(this.byLevel, level).meshes;
  }

  /** Every level's meshes. */
  all(): Mesh[] {
    return this.byLevel.flatMap((made) => made.meshes);
  }

  /** Tint each level as Lod.debug, `debug`, has it. */
  tint(debug: boolean): void {
    this.levels.forEach((_, i) => at(this.tints, i).copy(tintOf(i, debug)));
  }

  /** The bits of the levels whose meshes cast shadows. */
  casting(): number {
    return this.byLevel.reduce((bits, made, level) => (made.meshes.some((mesh) => mesh.castShadow) ? bits | (1 << level) : bits), 0);
  }

  /** Show the meshes of the levels of the bits `levels`, and hide the others. */
  show(levels: number, batch?: Batch): void {
    this.byLevel.forEach((made, level) => {
      for (const mesh of made.meshes) {
        mesh.visible = has(levels, level);
        if (batch && mesh.visible) project(mesh, batch);
      }
    });
  }

  /** The meshes drawing `parts` of level `level` for the cameras of the lists. */
  private meshesOf(parts: readonly Part[], level: number): LevelMeshes {
    const { lists, drawn, shape } = this.drawing;
    const made = levelMeshes(parts, at(this.tints, level), {
      instances: drawn,
      bounds: this.bounds.sphere,
      box: this.bounds.box,
      slots: (camera) => lists.slots(camera),
      radius: shape.fadeRadius,
      layers: this.parent.layers,
      drawFor: (renderer, camera) => {
        this.drawFor(renderer, camera);
        return lists.slots(camera)?.args ?? null;
      },
    });
    // Keep the whole ladder between its owner's integer ID and the next object's ID, regardless of load order.
    const order = this.parent.id + (level + 1) / (this.levels.length + 1);
    for (const mesh of made.meshes) Object.assign(mesh, { [levelOrder]: order });
    return made;
  }

  /** Level meshes of `loaded`, level `index`'s object, staged for wind and compiling. */
  prepare(index: number, loaded: Object3D): PreparedLevel {
    const level = at(this.levels, index);
    const object = loaded.clone();
    if (level.box) prepareBounds(object, level.box);
    const parts = partsOf(object, index);
    const made = this.meshesOf(parts, index);
    const staged = new Object3D();
    for (const mesh of made.meshes) staged.add(mesh);
    refreshWind(this.parent, staged);
    return {
      object: staged,
      join: () => {
        level.object = object;
        this.byLevel[index] = made;
        if (index === 0) this.sourceParts = parts;
        for (const mesh of made.meshes) this.parent.add(mesh);
        this.placeDraws();
        made.register();
      },
      discard: () => {
        for (const mesh of made.meshes) freeMesh(mesh);
        disposeCopies(object);
      },
    };
  }

  /**
   * Take level `index`'s meshes out of the Lod and free them with its object, the Lod's copy: it draws nothing until it
   * joins again.
   */
  remove(index: number): void {
    const level = at(this.levels, index);
    if (!level.object) throw new Error(`Lod: level ${index} was removed without an object`);
    for (const mesh of this.of(index)) {
      mesh.removeFromParent();
      freeMesh(mesh);
    }
    disposeCopies(level.object);
    level.object = undefined;
    this.byLevel[index] = this.meshesOf([], index);
    if (index === 0) this.sourceParts = [];
    this.placeDraws();
  }

  /** Take every mesh out of the Lod and free it. */
  dispose(): void {
    for (const mesh of this.all()) {
      mesh.removeFromParent();
      freeMesh(mesh);
    }
    this.parent.removeEventListener("added", this.register);
    this.parent.removeEventListener("removed", this.leave);
    this.byLevel.length = 0;
  }

  /** Let every level's meshes draw for the cameras of the lists, from their indirect draws, in level order. */
  private placeDraws(): void {
    const draws: IndirectDraw[] = [];
    for (const made of this.byLevel) {
      made.drawFrom(draws.length);
      draws.push(...made.draws);
    }
    this.drawing.lists.setDraws(draws);
  }
}
