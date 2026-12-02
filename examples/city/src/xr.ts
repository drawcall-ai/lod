import * as THREE from "three/webgpu";

/**
 * Immersive VR in a browser whose WebXR renders with WebGPU (XRGPUBinding), as a Meta Quest's does. The headset looks
 * from wherever the tour or free flight puts the camera: each frame the session's reference space is moved to the
 * camera's position, turned to its heading (its pitch is left to the wearer's head), and the camera then takes the
 * head's pose in the world.
 */
export class Headset {
  private base: XRReferenceSpace | null = null;
  private readonly heading = new THREE.Euler(0, 0, 0, "YXZ");
  private readonly turn = new THREE.Quaternion();
  private readonly offset = new THREE.Vector3();

  private constructor(private readonly renderer: THREE.WebGPURenderer) {
    // `follow` updates the cameras, to turn their projections to the renderer's reversed depth before a frame renders.
    renderer.xr.cameraAutoUpdate = false;
    // the type of the space `enter` sets, which three requests too: a headset without a boundary has no floor
    renderer.xr.setReferenceSpaceType("local");
  }

  /** A headset for `renderer`, or null where the browser has no immersive VR with WebGPU. */
  static async find(renderer: THREE.WebGPURenderer): Promise<Headset | null> {
    if (!("XRGPUBinding" in globalThis) || !navigator.xr) return null;
    return (await navigator.xr.isSessionSupported("immersive-vr")) ? new Headset(renderer) : null;
  }

  /** Starts a session; call it from a user gesture. `ended` is told when the wearer leaves it. */
  async enter(ended: () => void): Promise<void> {
    if (!navigator.xr) throw new Error("WebXR went away");
    const session = await navigator.xr.requestSession("immersive-vr", { requiredFeatures: ["webgpu"] });
    session.addEventListener("end", () => {
      this.base = null;
      ended();
    });
    // The space's origin is the head where the session starts. three keeps a space set before the session over its own.
    this.base = await session.requestReferenceSpace("local");
    this.renderer.xr.setReferenceSpace(this.base);
    await this.renderer.xr.setSession(session);
    // The layer's fixed foveation at its most: the edges of each eye's view, which the lenses blur anyway, shade at a
    // fraction of the rate.
    this.renderer.xr.setFoveation(1);
    // the Quest's lowest display rate, which the browser would otherwise raise to 90 Hz when frames allow
    if (session.supportedFrameRates?.includes(72)) await session.updateTargetFrameRate(72);
  }

  /**
   * Puts the head where `camera` is, facing its heading, and gives `camera` the head's pose and the projection of both
   * eyes together; call it before the frame's work that reads the camera.
   */
  follow(camera: THREE.PerspectiveCamera): void {
    const { base, renderer } = this;
    if (!base || !renderer.xr.isPresenting) return;
    this.heading.setFromQuaternion(camera.quaternion);
    this.heading.x = this.heading.z = 0;
    // getOffsetReferenceSpace takes the new origin as seen from the base space: the inverse of the camera's pose.
    this.turn.setFromEuler(this.heading).invert();
    this.offset.copy(camera.position).negate().applyQuaternion(this.turn);
    const { x, y, z, w } = this.turn;
    renderer.xr.setReferenceSpace(base.getOffsetReferenceSpace(new XRRigidTransform({ x: this.offset.x, y: this.offset.y, z: this.offset.z }, { x, y, z, w })));
    renderer.xr.updateCamera(camera);
    const stereo = renderer.xr.getCamera();
    for (const eye of [stereo, ...stereo.cameras]) reverseDepth(eye);
    camera.projectionMatrix.copy(stereo.projectionMatrix);
    camera.projectionMatrixInverse.copy(stereo.projectionMatrixInverse);
  }
}

/** WebGPU's clip depth from 0 at near to 1 at far, turned to 1 at near and 0 at far: the renderer's reversed depth buffer. */
const REVERSE = new THREE.Matrix4().set(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1, 1, 0, 0, 0, 1);

/**
 * Turns `camera`'s projection, as the session gives it, to the renderer's reversed depth, which three applies to every
 * camera but the XR ones. Its flag, three's own field with only a getter, has three sort opaque draws by the reversed
 * depth and the Lods cull with it.
 */
function reverseDepth(camera: THREE.PerspectiveCamera): void {
  camera.projectionMatrix.premultiply(REVERSE);
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
  camera.coordinateSystem = THREE.WebGPUCoordinateSystem;
  Object.assign(camera, { _reversedDepth: true });
}
