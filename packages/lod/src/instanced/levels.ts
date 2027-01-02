import { Object3D, type Box3, type Camera, type Mesh, type Sphere } from "three/webgpu";
import { at } from "../at.js";
import { prepareBounds } from "../levels/bounds.js";
import { disposeCopies } from "../dispose.js";
import type { ThresholdedLevel } from "../levels/index.js";
import { has } from "../levels/draw.js";
import type { DrawnInstances } from "../levels/fade.js";
import type { PreparedLevel } from "../levels/manager.js";
import type { IndirectDraw, InstanceLists } from "./sort.js";
import { drawInstances, freeMesh, levelMeshes, partsOf, showMesh, type LevelMeshes, type Part } from "./meshes.js";
import type { InstanceShape } from "./shape.js";

/** What a Lod's level meshes draw with: its shape, lists and the instances they draw. */
export interface Drawing {
  readonly shape: InstanceShape;
  readonly lists: InstanceLists;
  /** What the level meshes draw: the Lod's instances. */
  readonly drawn: DrawnInstances;
}

/**
 * A Lod's level meshes: per level, the meshes drawing it, made from the level's object once there is one and added to the
 * Lod.
 */
export class MeshesByLevel {
  /** Per level, its meshes and their indirect draws: none while it has no object. */
  private readonly byLevel: LevelMeshes[] = [];

  constructor(
    /** The Lod, which holds the meshes. */
    private readonly parent: Object3D,
    /** Its levels: a level that joins gets its object, and one removed loses it. */
    private readonly levels: readonly ThresholdedLevel[],
    private readonly drawing: Drawing,
    /** Around every instance: what every level mesh is culled and boxed by. */
    private readonly bounds: { readonly sphere: Sphere; readonly box: Box3 },
    /** Sorts `camera`'s lists as `renderer` draws a mesh for it. */
    private readonly drawFor: (renderer: unknown, camera: Camera) => void,
  ) {
    this.draw(levels.map(({ object }, i) => this.meshesOf(object ? partsOf(object, i) : [])));
  }

  /** Draw `made`, the meshes of every level, once a sort shows them. */
  private draw(made: readonly LevelMeshes[]): void {
    this.byLevel.push(...made);
    this.show(0, 0);
    for (const mesh of this.all()) this.parent.add(mesh);
    this.placeDraws();
  }

  /** Make the meshes anew, to sway as the shape now says: before any was drawn. */
  remake(): void {
    const made = this.byLevel.map(({ parts }) => this.meshesOf(parts));
    this.dispose();
    this.draw(made);
  }

  /** The meshes drawing level `level`. */
  of(level: number): readonly Mesh[] {
    return at(this.byLevel, level).meshes;
  }

  /** What a raycast hits: the parts of the finest level loaded that draws something. */
  get finest(): readonly Part[] {
    return this.byLevel.find(({ parts }) => parts.length > 0)?.parts ?? [];
  }

  /** Every level's meshes. */
  all(): Mesh[] {
    return this.byLevel.flatMap((made) => made.meshes);
  }

  /** The bits of the levels whose meshes cast shadows. */
  casting(): number {
    return this.byLevel.reduce((bits, made, level) => (made.meshes.some((mesh) => mesh.castShadow) ? bits | (1 << level) : bits), 0);
  }

  /** Show the meshes of the levels of the bits `shown`, their fading instances for the bits `fading`, and hide the others. */
  show(shown: number, fading: number): void {
    this.byLevel.forEach(({ meshes }, level) => {
      for (const mesh of meshes) showMesh(mesh, has(shown, level), has(fading, level));
    });
  }

  /** The meshes drawing `parts`, a level's, for the cameras of the lists. */
  private meshesOf(parts: readonly Part[]): LevelMeshes {
    const { lists, drawn, shape } = this.drawing;
    return levelMeshes(parts, {
      instances: drawn,
      bounds: this.bounds.sphere,
      box: this.bounds.box,
      slots: (camera) => lists.slots(camera),
      radius: shape.fadeRadius,
      sway: shape.sway,
      layers: this.parent.layers,
      matrixWorld: this.parent.matrixWorld,
      drawFor: (renderer, camera) => {
        this.drawFor(renderer, camera);
        return lists.slots(camera)?.draws ?? null;
      },
    });
  }

  /** Level meshes of `loaded`, level `index`'s object, in the Lod, drawing nothing until they join. */
  prepare(index: number, loaded: Object3D): PreparedLevel {
    const level = at(this.levels, index);
    const object = loaded.clone();
    if (level.box) prepareBounds(object, level.box);
    const made = this.meshesOf(partsOf(object, index));
    for (const mesh of made.meshes) this.parent.add(mesh);
    return {
      meshes: made.meshes,
      join: () => {
        level.object = object;
        this.byLevel[index] = made;
        // The instances' attributes may have been replaced since.
        drawInstances(made.meshes, this.drawing.drawn);
        this.placeDraws();
      },
      discard: () => {
        for (const mesh of made.meshes) {
          mesh.removeFromParent();
          freeMesh(mesh);
        }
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
    this.byLevel[index] = this.meshesOf([]);
    this.placeDraws();
  }

  /** Take every mesh out of the Lod and free it. */
  dispose(): void {
    for (const mesh of this.all()) {
      mesh.removeFromParent();
      freeMesh(mesh);
    }
    this.byLevel.length = 0;
  }

  /** Let every level's meshes draw for the cameras of the lists, from their indirect draws, in list order. */
  private placeDraws(): void {
    const draws: IndirectDraw[] = [];
    for (const made of this.byLevel) {
      made.drawFrom(draws.length);
      draws.push(...made.draws);
    }
    this.drawing.lists.setDraws(draws);
  }
}
