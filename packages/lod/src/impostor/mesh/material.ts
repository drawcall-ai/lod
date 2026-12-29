import {
  ConvertNode,
  DoubleSide,
  Matrix4,
  MeshStandardNodeMaterial,
  PhysicalLightingModel,
  TSL,
  Vector3,
  Vector4,
  type Node,
  type NodeBuilder,
  type Texture,
} from "three/webgpu";
import { Fn, diffuseColor, float, materialColor, metalness, mix, specularColor, specularF90, instanceColor, uniform, vec3, vec4 } from "three/tsl";
import { castPosition, instanceMatrixOf, passInstanceColor, tint } from "../../levels/fade.js";
import { isImpostorMesh, isShadowPass } from "../../three.js";
import { buildKey, isNodeOf } from "../../tsl.js";
import { boundingRadius, boxCentre, boxExtent, type Impostor } from "../impostor.js";
import { buildCard, card, type CardInputs } from "./card.js";
import type { ImpostorShading } from "./index.js";
import { buildSurface, cosine, type Lighting, type Surface, type SurfaceInputs } from "./surface.js";
import { impostorTextures } from "./textures.js";

const placement = uniform(new Matrix4()).onObjectUpdate(({ object }, self) =>
  object && isImpostorMesh(object) ? self.value.copy(object.placement) : self.value.identity(),
);

/**
 * Draws an impostor: the card (see card.ts) in the vertex stage and the surface (see
 * surface.ts) in the fragment stage, lit as a MeshStandardMaterial lights a mesh, with
 * the baked normal, occlusion, roughness, metalness and emission. Every pass builds its
 * own card and surface: the view with parallax and, on a multisampled target, coverage
 * to alpha-to-coverage; shadow maps without either, at the resolved surface's depth.
 */
export class ImpostorMaterial extends MeshStandardNodeMaterial {
  readonly isImpostorMaterial = true;
  /** An object-space deformation of every instance (wind), applied before `placement`; null for none. */
  deformNode: Node<"mat4"> | null = null;
  /** Mip bias of every atlas read: see `ImpostorMeshOptions.mipBias`, which it starts at. */
  readonly mipBias: Node<"float"> & { value: number };
  /**
   * The view-space mean of the normals a texel averages, its length how far they agree. A lighting term of its own reads this with
   * `cosine` rather than `normalView`, a single unit normal that would light every averaged leaf one way.
   */
  readonly spread: Node<"vec3"> = Fn((builder: NodeBuilder) => this.lit(builder).spread)();
  /**
   * Diffuse light of the app's own, which the bake cannot hold as it depends on the light (leaves passing it through):
   * given the direction to a direct light, the share of the light's colour × the surface's colour to add. Null for none.
   * Only its source text enters the material's cache key, not what it captures: what tells two materials' shaders
   * apart here is the ids of the nodes each makes for itself, so a value it captures needs no key of its own.
   */
  directTerm: ((direction: Node<"vec3">) => Node<"vec3">) | null = null;
  /** The impostor's atlases, one per map: the material's own, freed with it. */
  readonly textures: readonly Texture[];

  private readonly inputs: CardInputs & SurfaceInputs;
  private leafShare: Node<"float"> | null = null;
  private readonly specular: Node<"vec4">;
  /**
   * Per build, one surface for every slot that reads it, made when the fragment stage
   * first reads it: TSL adds a node's variables to the stage being built when the node
   * is made. Keyed by what the build holds for `anchor`: each slot gets its own proxy of
   * the builder.
   */
  private readonly surfaces = new WeakMap<object, Surface>();
  private readonly multisampled = new WeakMap<object, boolean>();
  private readonly anchor = float(0);
  private users = 0;
  private disposed = false;

  constructor(
    readonly impostor: Impostor,
    readonly shading: ImpostorShading,
    group?: Pick<CardInputs, "centre" | "extent" | "halfSize"> & Pick<SurfaceInputs, "radius" | "layer"> & { textures: readonly Texture[] },
  ) {
    super({ roughness: 1, metalness: 1, alphaToCoverage: true, side: DoubleSide });
    this.name = "impostor";
    const textures = group?.textures ?? impostorTextures(impostor);
    this.textures = textures;
    this.mipBias = uniform(shading.mipBias);
    this.specular = uniform(new Vector4().fromArray(impostor.specular ?? [0.04, 0.04, 0.04, 1]));
    const layer = (map: Impostor["maps"][number]) => textures[impostor.maps.indexOf(map)] ?? null;
    const base = layer("base");
    const normalDepth = layer("normalDepth");
    const orm = layer("orm");
    if (!base || !normalDepth || !orm) throw new Error("ImpostorMesh: the impostor lacks a base, normalDepth or orm layer");
    this.inputs = {
      layout: impostor.layout,
      leafLayer: impostor.foliage,
      layer: group?.layer,
      centre: group?.centre ?? uniform(new Vector3(...boxCentre(impostor.box))),
      extent: group?.extent ?? uniform(new Vector3(...boxExtent(impostor.box))),
      radius: group?.radius ?? uniform(boundingRadius(impostor.box)),
      halfSize: group?.halfSize ?? uniform(impostor.halfSize),
      frames: uniform(impostor.frames),
      placement,
      cell: impostor.size / impostor.frames,
      maps: { base, normalDepth, orm, emissive: layer("emissive") },
      cutoff: shading.cutoff,
      tolerance: shading.tolerance,
      mipBias: this.mipBias,
    };

    this.positionNode = Fn((builder) => this.card(builder))();
    this.castShadowPositionNode = Fn((builder) => castPosition(this.card(builder)))();
    this.colorNode = Fn((builder) => {
      const { color } = this.surface(builder);
      // A shadow pass reads only the coverage, and its material has no colour.
      if (isShadowPass(builder.material)) return color;
      const rgb = color.rgb.mul(materialColor.rgb).mul(tint);
      // three multiplies by instanceColor itself where the object building the shader has instance colours; clones
      // with and without them share the shader, and instanceColor holds white for those without.
      return vec4(isImpostorMesh(builder.object) && builder.object.instanceColor ? rgb : rgb.mul(instanceColor), color.a);
    })();
    this.maskNode = Fn((builder) => this.surface(builder).drawn)();
    this.maskShadowNode = this.maskNode;
    this.depthNode = Fn((builder) => this.surface(builder).resolve().depth)();
    this.receivedShadowPositionNode = Fn((builder) => this.surface(builder).resolve().shadowPosition)();
    this.normalNode = Fn((builder) => this.lit(builder).normal)();
    this.roughnessNode = Fn((builder) => this.lit(builder).roughness)();
    this.metalnessNode = Fn((builder) => this.lit(builder).metalness)();
    this.aoNode = Fn((builder) => this.lit(builder).occlusion)();
    if (layer("emissive")) this.emissiveNode = Fn((builder) => this.lit(builder).emissive ?? vec3(0))();
  }

  /** Apply the same standard reflectance and transmission as the source's Foliage, only where leaves contribute. */
  shadeFoliage(term: NonNullable<ImpostorMaterial["directTerm"]>): void {
    if (!this.impostor.foliage) return;
    const share = Fn((builder) => this.lit(builder).leafShare)();
    this.leafShare = share;
    this.directTerm = (direction) => term(direction).mul(share);
  }

  override setupDepth(builder: NodeBuilder): void {
    if (this.shading.depth === "reconstructed") return super.setupDepth(builder);
    // Three copies depthNode to its shadow material. For the camera alone, let Three choose its ordinary mesh depth
    // (including a host-supplied MRT depth or logarithmic depth). setupDepth builds the node stack synchronously.
    const surface = this.depthNode;
    this.depthNode = null;
    try {
      super.setupDepth(builder);
    } finally {
      this.depthNode = surface;
    }
  }

  override setup(builder: NodeBuilder): void {
    // Async shader builds yield between stages; snapshot this pass before the
    // renderer returns to a different target while the fragment stage is pending.
    this.multisampled.set(buildKey(builder, this.anchor), builder.renderer.currentSamples > 1);
    super.setup(builder);
  }

  /** One mesh starts or stops sharing this material, including when `copy` replaces it. */
  acquire(): this {
    this.users++;
    return this;
  }

  release(): void {
    if (--this.users === 0) this.dispose();
  }

  /** Explicit disposal, including by a caller: frees its textures once. */
  override dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    super.dispose();
    for (const texture of this.textures) texture.dispose();
  }

  /** The card's vertex as `builder` draws it, in the vertex stage. */
  private card(builder: NodeBuilder): Node<"vec3"> {
    const { object } = builder;
    const matrix = instanceMatrixOf(object);
    if (!matrix || !isImpostorMesh(object)) throw new Error(`ImpostorMesh: "${object.name}" is drawn with an impostor's material but is no ImpostorMesh`);
    passInstanceColor();
    return buildCard(this.inputs, matrix, this.deformNode, this.shading.parallax > 0 && !isShadowPass(builder.material));
  }

  /**
   * The surface `builder` draws, as its pass needs it. No parallax walk in shadow passes:
   * shadow maps cover far more impostor pixels than the camera does, and shadows are too soft to
   * show it.
   */
  private surface(builder: NodeBuilder): Surface {
    const build = buildKey(builder, this.anchor);
    let surface = this.surfaces.get(build);
    if (!surface) {
      const shadow = isShadowPass(builder.material);
      const multisampled = shadow ? false : this.multisampled.get(build);
      if (multisampled === undefined) throw new Error("ImpostorMaterial: surface built before pass setup");
      surface = buildSurface(this.inputs, card, {
        parallax: shadow ? 0 : this.shading.parallax,
        multisampled,
        lit: !shadow,
        shadeLeaves: this.leafShare !== null,
      });
      this.surfaces.set(build, surface);
    }
    return surface;
  }

  private lit(builder: NodeBuilder): Lighting {
    const light = this.surface(builder).light;
    if (!light) throw new Error("ImpostorMesh: lighting read in a shadow pass");
    return light();
  }

  override setupLightingModel(): PhysicalLightingModel {
    return new ImpostorLightingModel(this.spread, this.directTerm);
  }

  /** Baked F0 (RGB) and F90 (A) are uniforms so different asset averages share a shader. */
  override setupSpecular(): void {
    // Leaves are standard dielectrics even when bark or metal changes the asset’s average reflectance.
    const specular = this.leafShare ? mix(this.specular, vec4(0.04, 0.04, 0.04, 1), this.leafShare) : this.specular;
    const f0 = specular.rgb;
    specularColor.assign(f0);
    TSL.specularColorBlended.assign(mix(f0, diffuseColor.rgb, metalness));
    specularF90.assign(specular.a);
  }
}

/**
 * Direct diffuse light by `cosine` instead of the clamped cosine of the mean normal. That
 * one leaves a canopy unlit wherever its mean normal is side-on to the sun, where the real
 * leaves, tilted every which way, catch a good part of it; renormalised, the mean lights
 * the canopy as one smooth surface. Specular keeps three's terms on the shading normal chosen in surface.ts.
 */
class ImpostorLightingModel extends PhysicalLightingModel {
  constructor(
    private readonly spread: Node<"vec3">,
    private readonly term: ImpostorMaterial["directTerm"],
  ) {
    super();
  }

  override direct(input: Parameters<PhysicalLightingModel["direct"]>[0], builder: NodeBuilder): void {
    const { lightDirection, reflectedLight } = input;
    const { directDiffuse } = reflectedLight;
    if (!isNodeOf(lightDirection, "vec3", builder) || !isNodeOf(directDiffuse, "vec3", builder))
      throw new Error("ImpostorMesh: three's direct light is not a direction and a sum");
    // Converted rather than asked its type: asking makes three keep a type the shadow it multiplies in may not have (a
    // cascaded shadow's is vec4), and the shader then multiplies a vec3 by a vec4.
    const lightColor = new ConvertNode<"vec3">(input.lightColor, "vec3");
    // three's terms, its diffuse into a throwaway.
    super.direct({ ...input, reflectedLight: { ...reflectedLight, directDiffuse: vec3(0).toVar() } }, builder);
    // Match three's diffuse layer. Light reflected at the interface is unavailable to it.
    const view = TSL.positionViewDirection;
    const dotVH = view.dot(lightDirection.add(view).normalize()).clamp();
    const fresnel = new ConvertNode<"vec3">(TSL.F_Schlick({ f0: specularColor, f90: specularF90, dotVH }), "vec3");
    const diffuse = lightColor.mul(TSL.diffuseContribution);
    directDiffuse.addAssign(cosine(this.spread, lightDirection).mul(diffuse).mul(fresnel.oneMinus()).div(Math.PI));
    if (this.term) directDiffuse.addAssign(this.term(lightDirection).mul(diffuse));
  }
}
