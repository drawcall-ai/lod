import * as THREE from "three/webgpu";
import { context, renderOutput, texture, vec4 } from "three/tsl";

/**
 * The renderer and its frame: the scene is drawn into a half-float target
 * with a float depth buffer and reversed depth (near 1, far 0), which keeps depth
 * precise from half a millimetre to forty kilometres in one view: a ladybird's legs on
 * a leaf and a house at the horizon, no z-fighting at either end. Tone mapping and sRGB
 * come after, in the output pass to the canvas. A headset's frame is drawn straight into
 * its layer instead, each material tone mapping its own output: a frame target and output
 * pass would double the pixels a headset's GPU writes.
 *
 * The renderer keeps no tone mapping and a linear output for every draw, the headset's
 * included, as three keys a draw's shaders by them: changed around a render, they would
 * leave the shaders compiled ahead (this one's and those of arriving Lod levels) unused.
 * A headset's layer differs from the canvas's frame target, so a session's first frames
 * draw nothing while the scene compiles for it (see `renderLayer`).
 */
export class Pipeline {
  /**
   * What the last frame drew: the scene pass, its shadow maps and the output pass, as three
   * counts it, which leaves out indirect draws (every level of a Lod): the HUD counts their
   * instances per level.
   */
  readonly drawn = { calls: 0, triangles: 0 };
  /** Sum of GPU pass durations (ms), or null without timers. Passes can overlap, so this is not frame latency. */
  gpuMs: number | null = null;
  private reading: Promise<number | null> | null = null;
  private readonly output: THREE.RenderPipeline;
  private readonly target = new THREE.RenderTarget(1, 1, {
    // Thin leaves and distant crowns use alpha to coverage as the camera moves.
    samples: 4,
    // Only the resolved frame is read, so a tiled GPU need not write the samples out of its tiles.
    storeMultisampledColorBuffer: false,
    storeMultisampledDepthBuffer: false,
    type: THREE.HalfFloatType,
    depthTexture: new THREE.DepthTexture(1, 1, THREE.FloatType),
  });
  /** Whether this session collects GPU pass timings. */
  readonly timed: boolean;
  /** The compile of the scene for the last headset session's layer, and whether it is done. */
  private layerCompile: { session: XRSession; done: boolean } | null = null;
  /** What a headset shows while the scene compiles for its layer: nothing. */
  private readonly blank = new THREE.Scene();

  private constructor(
    readonly renderer: THREE.WebGPURenderer,
    private readonly scene: THREE.Scene,
    private readonly camera: THREE.Camera,
    timing: boolean,
  ) {
    // The resolved RGB already includes the background. The target's alpha can still hold leaf
    // coverage, which renderOutput would otherwise use to unpremultiply the colour before tone mapping.
    const frame = vec4(texture(this.target.texture).rgb, 1);
    this.output = new THREE.RenderPipeline(renderer, renderOutput(frame, TONE_MAPPING, THREE.SRGBColorSpace));
    this.timed = renderer.hasFeature("timestamp-query") && timing;
    // counted over the whole frame: three counts each render call on its own otherwise
    renderer.info.autoReset = false;
  }

  /** A renderer drawing `scene` from `camera`, initialised, collecting GPU pass timings given `timing`. */
  static async create(scene: THREE.Scene, camera: THREE.Camera, pixelRatio: number, timing: boolean): Promise<Pipeline> {
    const renderer = new THREE.WebGPURenderer({
      // Impostors leave fractional alpha (alpha to coverage) in the frame, which an alpha
      // canvas would let the page show through.
      alpha: false,
      reversedDepthBuffer: true,
      powerPreference: "high-performance",
      trackTimestamp: timing,
      // the samples of a headset's layer, which three takes from here; the canvas's frame target has its own
      antialias: true,
    });
    // before init: three requests the GPU adapter compatible with WebXR then, as a headset's session needs it
    renderer.xr.enabled = true;
    await renderer.init();
    renderer.setPixelRatio(pixelRatio);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFShadowMap;
    // The output pass and a headset's draws tone map (see Pipeline); renderOutput reads the exposure from here.
    renderer.toneMapping = THREE.NoToneMapping;
    renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
    renderer.toneMappingExposure = 0.8;
    // A headset's draw, the one with both eyes' camera, tone maps its own output. The builder's camera is the draw's,
    // which three's typings leave out.
    renderer.contextNode = context({
      getOutput: (output: THREE.Node, builder: THREE.NodeBuilder) =>
        Reflect.get(builder, "camera") instanceof THREE.ArrayCamera ? renderOutput(output, TONE_MAPPING, THREE.SRGBColorSpace) : output,
    });
    return new Pipeline(renderer, scene, camera, timing);
  }

  get canvas(): HTMLCanvasElement {
    return this.renderer.domElement;
  }

  setSize(width: number, height: number): void {
    this.renderer.setSize(width, height);
    const size = this.renderer.getDrawingBufferSize(new THREE.Vector2());
    this.target.setSize(size.x, size.y);
  }

  /** Prepare the first view with the same target and colour state as a live pass. */
  async compile(): Promise<void> {
    const { renderer } = this;
    const previous = renderer.getRenderTarget();
    renderer.setRenderTarget(this.target);
    try {
      // One compile, which creates its pipelines side by side: three's compileAsync holds the renderer's state while it
      // builds a draw, and another started meanwhile would clear it.
      await renderer.compileAsync(this.scene, this.camera);
    } finally {
      renderer.setRenderTarget(previous);
    }
  }

  /** Run one frame in Three's animation loop, then leave it paused. */
  step<T>(draw: () => T): Promise<T> {
    return new Promise((resolve, reject) =>
      this.renderer.setAnimationLoop(() => {
        this.renderer.setAnimationLoop(null);
        try {
          resolve(draw());
        } catch (error) {
          reject(error);
        }
      }),
    );
  }

  /** Waits for the submitted frame without reading the whole HDR target. */
  async wait(): Promise<void> {
    await this.renderer.readRenderTargetPixelsAsync(this.target, 0, 0, 1, 1);
  }

  render(): void {
    const { renderer } = this;
    renderer.info.reset();
    if (renderer.xr.isPresenting) this.renderLayer();
    else this.renderFrame();
    this.drawn.calls = renderer.info.render.drawCalls;
    this.drawn.triangles = renderer.info.render.triangles;
  }

  /** Whether a headset shows the scene: its session runs and the scene is compiled for its layer (see `renderLayer`). */
  get showing(): boolean {
    return this.layerCompile?.done === true && this.layerCompile.session === this.renderer.xr.getSession();
  }

  /**
   * What a headset's layer shows: the scene once it is compiled for the layer, as far as the session's first view holds
   * it, nothing until then. A pipeline three meets in a render compiles there and stalls the GPU process: on a Quest, a
   * stall of a second or two leaves the session waiting about 2 s for every later frame. The compile starts in a
   * session's frame, where the layer is the output, after that frame's render: its first step runs at once and must not
   * run inside a render. A compile that fails ends the session.
   */
  private renderLayer(): void {
    const { renderer } = this;
    const session = renderer.xr.getSession();
    if (!session) throw new Error("Pipeline: no headset session");
    // a frame without the session's views, whose layer three has not made the output
    if (renderer.getOutputRenderTarget() === null) return;
    const current = this.layerCompile?.session === session ? this.layerCompile : null;
    renderer.render(current?.done ? this.scene : this.blank, this.camera);
    if (current) return;
    const layerCompile = { session, done: false };
    this.layerCompile = layerCompile;
    void renderer.compileAsync(this.scene, this.camera).then(
      () => {
        layerCompile.done = true;
      },
      (error: unknown) => {
        if (renderer.xr.getSession() === session) void session.end();
        throw error;
      },
    );
  }

  /** The scene into the frame target, then the output pass to the canvas. */
  private renderFrame(): void {
    const { renderer } = this;
    // A separate scene draw keeps compileAsync and rendering at the same call depth.
    // Nesting it inside PassNode gives Three different render-context cache keys.
    renderer.setRenderTarget(this.target);
    renderer.render(this.scene, this.camera);
    renderer.setRenderTarget(null);
    this.output.render();
  }

  /**
   * Resolve render and compute pass durations; their sum is not elapsed GPU time.
   * Live callers may share an outstanding read, and independently resolved render
   * and compute values can come from different frames. Measurements await the read
   * before drawing the next frame. Three returns its last value when no new queries
   * exist, so a frame without compute must contribute zero there.
   */
  timing(): Promise<number | null> {
    if (!this.timed) return Promise.resolve(null);
    if (this.reading) return this.reading;
    const { renderer } = this;
    const computed = renderer.info.compute.frameCalls > 0;
    this.reading = Promise.all([
      renderer.resolveTimestampsAsync(THREE.TimestampQuery.RENDER),
      // Drain any queries from live frames drawn during the previous pending read too.
      renderer.resolveTimestampsAsync(THREE.TimestampQuery.COMPUTE),
    ])
      .then(([render, compute]) => (this.gpuMs = (render ?? 0) + (computed ? (compute ?? 0) : 0)))
      .finally(() => {
        this.reading = null;
      });
    return this.reading;
  }
}

/** Neutral (Khronos PBR Neutral) keeps hues closest to a photograph here; see viewer/main.ts. */
const TONE_MAPPING = THREE.NeutralToneMapping;
