import * as THREE from "three/webgpu";

/**
 * The nearest the camera's near plane comes, and the near plane of a session's depth range. That stays fixed while the
 * camera's follows the view, as three hands a change to the session, which applies it a frame late; the reversed float
 * depth buffer keeps depth precise from it to the horizon (see Pipeline).
 */
export const NEAREST = 0.0002;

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

  /** Starts a session; call it from a user gesture. `ended` is told when the wearer leaves it. */
  async enter(ended: () => void): Promise<void> {
    const session = await this.xr.requestSession("immersive-vr", { requiredFeatures: ["webgpu"] });
    session.addEventListener("end", ended);
    try {
      await this.renderer.xr.setSession(session);
    } catch (error) {
      await session.end();
      throw error;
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
    // three builds the projection of both eyes together in WebGL's clip depth, from -1 to 1, for a finite far plane as
    // the camera's (setProjectionFromUnion)
    stereo.projectionMatrix.premultiply(WEBGL_TO_WEBGPU);
    for (const eye of [stereo, ...stereo.cameras]) reverseDepth(eye);
    stereo.matrixWorld.decompose(camera.position, camera.quaternion, camera.scale);
    camera.updateMatrixWorld();
    camera.projectionMatrix.copy(stereo.projectionMatrix);
    camera.projectionMatrixInverse.copy(stereo.projectionMatrixInverse);
  }
}

/** WebGL's clip depth from -1 to 1, turned to WebGPU's from 0 to 1. */
const WEBGL_TO_WEBGPU = new THREE.Matrix4().set(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0.5, 0.5, 0, 0, 0, 1);

/** WebGPU's clip depth from 0 at near to 1 at far, turned to 1 at near and 0 at far: the renderer's reversed depth buffer. */
const REVERSE = new THREE.Matrix4().set(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1, 1, 0, 0, 0, 1);

/**
 * Turns `camera`'s projection, in WebGPU's clip depth, to the renderer's reversed depth, which three r186 applies to
 * every camera but the XR ones. The camera's flag makes three sort opaque draws and cull by the reversed depth, and the
 * Lods cull with it too. It is three r186's private `_reversedDepth`, since `reversedDepth` has only a getter.
 */
function reverseDepth(camera: THREE.PerspectiveCamera): void {
  camera.projectionMatrix.premultiply(REVERSE);
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
  camera.coordinateSystem = THREE.WebGPUCoordinateSystem;
  Object.assign(camera, { _reversedDepth: true });
}
