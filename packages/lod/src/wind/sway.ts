import { Vector2, type Node, type Object3D } from "three/webgpu";
import { Fn, dot, length, mat4, max, modelWorldMatrix, normalLocal, sin, uniform, vec2, vec3, vec4 } from "three/tsl";
import { instanceMatrixOf } from "../levels/fade.js";
import { isShadowPass } from "../three.js";
import { affine, column } from "../tsl.js";

// The breeze in the shaders: an affine sway, fixed at an anchor height and growing linearly away from it, along the world's
// breeze direction expressed in the instance's horizontal plane. Every value is read per object while it renders (see
// `setSway`), so the materials of every swaying object share one compiled shader.

/** How a Lod takes a Wind's breeze (see `Wind.apply`). */
export const WIND = Symbol("wind");

/** A Wind's state, which every object it sways reads. */
export interface Breeze {
  time: number;
  /** oscillations per second */
  speed: number;
  /** amplitude multiplier in [0, 1] */
  strength: number;
  animateShadows: boolean;
  /** horizontal world direction, unit */
  direction: Vector2;
}

/** How a Lod sways. */
export interface Sway {
  breeze: Breeze;
  /** how far the source's farthest height from the anchor moves at full swing */
  amplitude: number;
  /** sideways displacement per unit of height at full swing, and the anchor's height, in an instance's space */
  shape: Vector2;
}

/** How each swaying mesh sways. */
const sways = new WeakMap<Object3D, Sway>();

/** Sway `mesh` as `sway` says. */
export const setSway = (mesh: Object3D, sway: Sway): void => void sways.set(mesh, sway);

const still = new Vector2();
const of = (object: Object3D | null) => (object ? sways.get(object) : undefined);
const time = uniform(0).onObjectUpdate(({ object }) => of(object)?.breeze.time ?? 0);
const speed = uniform(0).onObjectUpdate(({ object }) => of(object)?.breeze.speed ?? 0);
const strength = uniform(0).onObjectUpdate(({ object, material }) => {
  const breeze = of(object)?.breeze;
  return breeze && (breeze.animateShadows || !isShadowPass(material)) ? breeze.strength : 0;
});
const direction = uniform(new Vector2(1, 0)).onObjectUpdate(({ object }) => of(object)?.breeze.direction);
const shape = uniform(new Vector2()).onObjectUpdate(({ object }) => of(object)?.shape ?? still);

/** How the object drawn sways where `instance` places it, in the instance's space: a point moves by `slope` × its height above `anchorY`. */
function swayIn(instance: Node<"mat4">): { slope: Node<"vec3">; anchorY: Node<"float"> } {
  const { x: steepness, y: anchorY } = shape;
  const root = modelWorldMatrix.mul(instance);
  const breeze = vec3(direction.x, 0, direction.y);
  // The world breeze in the instance's horizontal plane, scale and shear included.
  const x = column(root, 0).xyz;
  const z = column(root, 2).xyz;
  const shear = dot(x, z);
  const along = vec2(dot(x, breeze), dot(z, breeze));
  const local = vec2(dot(z, z).mul(along.x).sub(shear.mul(along.y)), dot(x, x).mul(along.y).sub(shear.mul(along.x)));
  const unit = local.div(max(length(local), 1e-12));
  // The phase follows the instance's place in the world, so instances sway out of step.
  const phase = dot(column(root, 3).xz, vec2(0.73, 0.51));
  const swing = sin(
    time
      .mul(speed)
      .mul(2 * Math.PI)
      .add(phase),
  );
  return { slope: vec3(unit.x, 0, unit.y).mul(steepness.mul(strength).mul(swing)), anchorY };
}

/** The instance matrix of `object`, which only a Lod's level meshes sway with. */
function instanceOf(object: Object3D): Node<"mat4"> {
  const instance = instanceMatrixOf(object);
  if (!instance) throw new Error("Wind: a swaying mesh draws no instances");
  return instance;
}

/** `position` (a mesh's, after its instance matrix) swayed, and its normal with it. */
export const sway = (position: Node<"vec3">): Node<"vec3"> =>
  Fn((builder) => {
    const instance = instanceOf(builder.object);
    const { slope, anchorY } = swayIn(instance);
    // The sway is carried into the instanced space: its slope through the instance's linear part, and the gradient of
    // the height through the inverse transpose.
    const { apply, normalColumns } = affine(instance);
    const [, gradient] = normalColumns;
    const along = apply(slope);
    // First order, as the sway is small: normals turn by the shear's inverse transpose.
    normalLocal.assign(normalLocal.sub(gradient.mul(dot(along, normalLocal))));
    return position.add(along.mul(dot(gradient, position.sub(column(instance, 3).xyz)).sub(anchorY)));
  })();

/**
 * The sway as a matrix in the instance's space, for an impostor's card (which inverts it). One node for every impostor:
 * attaching another Wind to a shared material leaves its shader as it is.
 */
export const impostorSway = Fn((builder) => {
  const { slope, anchorY } = swayIn(instanceOf(builder.object));
  return mat4(vec4(1, 0, 0, 0), vec4(slope.add(vec3(0, 1, 0)), 0), vec4(0, 0, 1, 0), vec4(slope.mul(anchorY).negate(), 1));
})();
