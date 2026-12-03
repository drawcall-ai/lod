import * as THREE from "three/webgpu";

/**
 * The nearest the camera's near plane comes, and the near plane of a session's depth range. That stays fixed while the
 * camera's follows the view, as three hands a change to the session, which applies it a frame late; the reversed float
 * depth buffer keeps depth precise from it to the horizon (see Pipeline).
 */
export const NEAREST = 0.0002;

/**
 * The share of the session's recommended resolution, along each axis, that each eye draws at: on a Quest 3, 1344 ×
 * 1408 pixels instead of 1680 × 1760, softer but at about two thirds (0.64) of the pixels' cost. Levels are chosen at
 * these pixels.
 */
const SCALE = 0.8;

/** What this file uses of XRGPUBinding, which no typings declare. */
declare const XRGPUBinding: { prototype: { createProjectionLayer(init: { colorFormat: string; scaleFactor?: number }): XRProjectionLayer } };

/**
 * Immersive VR in a browser whose WebXR renders with WebGPU (XRGPUBinding), as a Meta Quest's does. The headset looks
 * from wherever the tour or free flight puts the camera: a rig stands there, turned to the camera's heading (its pitch
 * is left to the wearer's head), and the camera takes the head's pose on it.
 */
export class Headset {
  private readonly rig = new THREE.Object3D();
  /** The head on the rig, which three poses (its XRManager.updateCamera composes a camera's parent). */
  private readonly head = new THREE.PerspectiveCamera();
  private readonly heading = new THREE.Euler(0, 0, 0, "YXZ");

  private constructor(
    private readonly xr: XRSystem,
    private readonly renderer: THREE.WebGPURenderer,
  ) {
    this.rig.add(this.head);
    // `follow` updates the cameras, to turn their projections to the renderer's reversed depth before a frame renders.
    renderer.xr.cameraAutoUpdate = false;
    // a headset without a boundary has no floor
    renderer.xr.setReferenceSpaceType("local");
  }

  /** A headset for `renderer`, or null where the browser has no immersive VR with WebGPU. */
  static async find(renderer: THREE.WebGPURenderer): Promise<Headset | null> {
    const { xr } = navigator;
    if (!("XRGPUBinding" in globalThis) || !xr) return null;
    return (await xr.isSessionSupported("immersive-vr")) ? new Headset(xr, renderer) : null;
  }

  /** Starts a session; call it from a user gesture. */
  async enter(): Promise<void> {
    const session = await this.xr.requestSession("immersive-vr", { requiredFeatures: ["webgpu"] });
    // three r187 makes a WebGPU session's projection layer without a scale factor (XRManager._initWebGPUSession,
    // which reads no setFramebufferScaleFactor): while it does, the layer is made at SCALE.
    const { prototype } = XRGPUBinding;
    const create = prototype.createProjectionLayer;
    prototype.createProjectionLayer = function (init) {
      return create.call(this, { ...init, scaleFactor: SCALE });
    };
    try {
      await this.renderer.xr.setSession(session);
    } catch (error) {
      await session.end();
      throw error;
    } finally {
      prototype.createProjectionLayer = create;
    }
    // The layer's fixed foveation at its most: the edges of each eye's view, which the lenses blur anyway, shade at a
    // fraction of the rate.
    this.renderer.xr.setFoveation(1);
    // the Quest's lowest display rate, which the browser would otherwise raise to 90 Hz when frames allow
    if (session.supportedFrameRates?.includes(72)) await session.updateTargetFrameRate(72);
  }

  /**
   * Puts the rig where `camera` is, facing its heading, and gives `camera` the head's pose and the projection of both
   * eyes together; call it once per frame, before the frame's work that reads the camera: it turns the eyes'
   * projections, which the session gives anew each frame, in place.
   */
  follow(camera: THREE.PerspectiveCamera): void {
    const { renderer, rig, head } = this;
    if (!renderer.xr.isPresenting) return;
    this.heading.setFromQuaternion(camera.quaternion);
    this.heading.x = this.heading.z = 0;
    rig.position.copy(camera.position);
    rig.quaternion.setFromEuler(this.heading);
    rig.updateMatrixWorld();
    head.near = NEAREST;
    head.far = camera.far;
    renderer.xr.updateCamera(head);
    const stereo = renderer.xr.getCamera();
    unite(stereo, head.near, head.far);
    for (const eye of [stereo, ...stereo.cameras]) reverseDepth(eye);
    stereo.matrixWorld.decompose(camera.position, camera.quaternion, camera.scale);
    camera.updateMatrixWorld();
    camera.projectionMatrix.copy(stereo.projectionMatrix);
    camera.projectionMatrixInverse.copy(stereo.projectionMatrixInverse);
  }
}

const leftAt = new THREE.Vector3();
const rightAt = new THREE.Vector3();

/**
 * Gives `stereo` the pose and projection of one frustum around both eyes', where three r187 gives it its left eye's:
 * from behind the eyes, where their outer sides meet, to the eyes' `near` and `far` planes, in WebGPU's clip depth. The
 * eyes, as a headset's, look the same way side by side, with the same top and bottom. The Lods, the corn and the sun's
 * cascades see what `camera` sees, which takes this pose and projection.
 */
function unite(stereo: THREE.ArrayCamera, near: number, far: number): void {
  const [left, right] = stereo.cameras;
  if (!left || !right) throw new Error("the session gives the headset no left and right eye");
  const l = left.projectionMatrix.elements;
  const r = right.projectionMatrix.elements;
  // the tangents of the eyes' outer, top and bottom sides, alike in either clip depth
  const outerLeft = (l[8] - 1) / l[0];
  const outerRight = (r[8] + 1) / r[0];
  const top = (l[9] + 1) / l[5];
  const bottom = (l[9] - 1) / l[5];
  const between = leftAt.setFromMatrixPosition(left.matrixWorld).distanceTo(rightAt.setFromMatrixPosition(right.matrixWorld));
  const back = between / (outerRight - outerLeft);
  const aside = -back * outerLeft;
  left.matrixWorld.decompose(stereo.position, stereo.quaternion, stereo.scale);
  stereo.translateX(aside).translateZ(back);
  stereo.matrixWorld.compose(stereo.position, stereo.quaternion, stereo.scale);
  stereo.matrixWorldInverse.copy(stereo.matrixWorld).invert();
  // as wide as the eyes at their near plane, and as tall at their far one
  const [n, f] = [near + back, far + back];
  stereo.projectionMatrix.makePerspective(
    near * outerLeft - aside,
    near * outerRight + between - aside,
    ((top * far) / f) * n,
    ((bottom * far) / f) * n,
    n,
    f,
    THREE.WebGPUCoordinateSystem,
  );
}

/** WebGPU's clip depth from 0 at near to 1 at far, turned to 1 at near and 0 at far: the renderer's reversed depth buffer. */
const REVERSE = new THREE.Matrix4().set(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1, 1, 0, 0, 0, 1);

/**
 * Turns `camera`'s projection, in WebGPU's clip depth, to the renderer's reversed depth, which three r187 applies to
 * every camera but the XR ones. The camera's flag makes three sort opaque draws and cull by the reversed depth, and the
 * Lods cull with it too. It is three r187's private `_reversedDepth`, since `reversedDepth` has only a getter.
 */
function reverseDepth(camera: THREE.PerspectiveCamera): void {
  camera.projectionMatrix.premultiply(REVERSE);
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
  camera.coordinateSystem = THREE.WebGPUCoordinateSystem;
  Object.assign(camera, { _reversedDepth: true });
}
