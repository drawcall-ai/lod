import { Box3, Matrix4, Mesh, PlaneGeometry, Sphere, Vector3, type Intersection, type Raycaster } from "three/webgpu";
import { ONE, setFadeSource } from "../../levels/fade.js";
import { sameClass } from "../../three.js";
import { boundingRadius, validateImpostor, type Impostor } from "../impostor.js";
import { ImpostorMaterial } from "./material.js";

export interface ImpostorMeshOptions {
  /** Camera depth for covered samples. Defaults to the reconstructed surface. Shadow maps use the reconstructed surface in either mode. */
  depth?: "reconstructed" | "card";
  /** depth-parallax refinements per frame before blending (0 = off); default 2 */
  parallax?: number;
}

/** The options with defaults, validated. */
function shadingOf(options: ImpostorMeshOptions) {
  const { depth = "reconstructed", parallax = 2 } = options;
  if (depth !== "reconstructed" && depth !== "card") throw new Error(`ImpostorMesh: unknown depth mode ${depth}`);
  if (!Number.isInteger(parallax) || parallax < 0) throw new Error(`ImpostorMesh: parallax must be an integer >= 0, got ${parallax}`);
  return { depth, parallax };
}

export type ImpostorShading = ReturnType<typeof shadingOf>;

/**
 * Draws an impostor where its source was baked; a Lod draws it once per instance. Lighting, fog, shadows and colour go
 * through three's MeshStandardNodeMaterial. A clone shares its material, and with it its textures and its shader: clone
 * one mesh rather than make another of the same impostor, which uploads the impostor's textures again.
 *
 * It draws nothing into a directional light's shadow map whose texels are wider than it. On multisampled targets, edges
 * use alpha-to-coverage and leave fractional canvas alpha; use a renderer with `alpha: false` when the page must not show
 * through them.
 */
export class ImpostorMesh extends Mesh<PlaneGeometry, ImpostorMaterial> {
  readonly isImpostorMesh = true;
  private disposed = false;

  constructor(
    readonly impostor: Impostor,
    /** The options it draws with. */
    readonly options: ImpostorMeshOptions = {},
    material?: ImpostorMaterial,
  ) {
    validateImpostor(impostor);
    // The card is built in the shader; the geometry carries the source's bounds so
    // culling and raycasting see the real object.
    const geometry = new PlaneGeometry(1, 1);
    geometry.boundingBox = new Box3().setFromArray(impostor.box);
    geometry.boundingSphere = geometry.boundingBox.getBoundingSphere(new Sphere());
    super(geometry, (material ?? new ImpostorMaterial(impostor, shadingOf(options))).acquire());
    setFadeSource(this, { slots: null, radius: boundingRadius(impostor.box), instances: ONE, placement: new Matrix4() });
  }

  override copy(source: ImpostorMesh, recursive?: boolean): this {
    if (source.material !== this.material) throw new Error("ImpostorMesh.copy: the source draws with another material; clone it instead");
    // Mesh.copy adopts the source's geometry; each card owns its own.
    const { geometry } = this;
    super.copy(source, recursive);
    this.geometry = geometry;
    return this;
  }

  override clone(recursive?: boolean): this {
    const clone = new ImpostorMesh(this.impostor, this.options, this.material).copy(this, recursive);
    // three's clone builds `new this.constructor()`; a subclass takes other arguments.
    if (!sameClass(this, clone)) throw new Error("ImpostorMesh.clone: a subclass must override clone");
    return clone;
  }

  /** Hits the source's bounding box. */
  override raycast(raycaster: Raycaster, intersects: Intersection[]): void {
    const box = new Box3().setFromArray(this.impostor.box);
    const ray = raycaster.ray.clone().applyMatrix4(this.matrixWorld.clone().invert());
    const point = ray.intersectBox(box, new Vector3())?.applyMatrix4(this.matrixWorld);
    if (!point) return;
    const distance = raycaster.ray.origin.distanceTo(point);
    if (distance >= raycaster.near && distance <= raycaster.far) intersects.push({ distance, point, object: this });
  }

  /** Frees its geometry; the last mesh sharing its material frees that too. */
  override dispose(): this {
    if (this.disposed) return this;
    this.disposed = true;
    super.dispose();
    this.geometry.dispose();
    this.material.release();
    return this;
  }
}
