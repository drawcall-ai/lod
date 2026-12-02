import type { Node, Texture } from "three/webgpu";
import {
  cameraProjectionMatrix,
  cameraViewMatrix,
  ceil,
  clamp,
  Discard,
  dFdx,
  dFdy,
  dot,
  exp2,
  float,
  floor,
  fwidth,
  length,
  log2,
  max,
  min,
  mix,
  normalize,
  positionViewDirection,
  screenCoordinate,
  select,
  sqrt,
  step,
  texture,
  Var,
  vec4,
} from "three/tsl";
import { dither, keepsPixel } from "../../levels/fade.js";
import { hash12 } from "./hash.js";
import type { Card } from "./card.js";

// The impostor's surface: where the view ray meets the object, its colour and coverage
// blended from the three frames around the view direction, and what the pixel shows of it.

/** What the surface of one impostor reads besides its card. */
export interface SurfaceInputs {
  radius: Node<"float">;
  halfSize: Node<"float">;
  frames: Node<"float">;
  /** atlas texels per frame side */
  cell: number;
  maps: { base: Texture; normalDepth: Texture; orm: Texture; emissive: Texture | null };
  /** coverage below which a pixel is empty */
  cutoff: number;
  /** mip bias of every atlas read */
  mipBias: Node<"float">;
}

/** How a pass draws the surface. */
interface Pass {
  /** steps of the depth-parallax walk; 0 for none */
  parallax: number;
  /** whether the target is multisampled: coverage then goes to alpha-to-coverage */
  multisampled: boolean;
  /** whether to read the maps that only lighting needs */
  lit: boolean;
}

export interface Surface {
  /** colour and screen coverage */
  color: Node<"vec4">;
  /** whether the pixel is drawn: covered, and this draw's by its fade */
  drawn: Node<"bool">;
  /** Resolve depth only when a depth output or shadow lookup needs it. */
  resolve(): {
    depth: Node<"float">;
    /** the surface, stopped short toward the camera by a depth step */
    shadowPosition: Node<"vec3">;
  };
  /** Build lighting after the coverage mask; null in shadow passes. */
  light: (() => Lighting) | null;
}

export interface Lighting {
  /** unit view-space normal to shade with */
  normal: Node<"vec3">;
  /** the normals' mean direction, on `normal`'s side but not leaned, × how far they agree: see `cosine` */
  spread: Node<"vec3">;
  roughness: Node<"float">;
  metalness: Node<"float">;
  occlusion: Node<"float">;
  emissive: Node<"vec3"> | null;
}

type View = Card["views"][number];

export function buildSurface(inputs: SurfaceInputs, card: Card, pass: Pass): Surface {
  const { radius, halfSize, frames, cell, maps, cutoff, mipBias } = inputs;
  const [a, b, c] = card.views;
  // The bake frame is orthonormal, so every view has the same ray length. Keep the
  // intersection in units of the original ray for both perspective and orthographic depth.
  const rayLength = length(a.ray.xyz).toVar();
  // Where the ray meets a view's frame: its atlas cell, the uv there and per unit of depth, and the distance along the ray.
  const plane = ({ origin, ray, frame }: View) => {
    const along = min(ray.z, rayLength.mul(-1e-3)).toVar();
    const t = origin.z.negate().div(along).toVar();
    const uv = origin.xy.add(ray.xy.mul(t)).div(halfSize.mul(2)).add(0.5).toVar();
    const slope = ray.xy.div(along.mul(halfSize.mul(2)));
    return { frame, uv, slope, t, along };
  };
  type Plane = ReturnType<typeof plane>;
  /** One value per frame, in the order of the views. */
  type Each<T> = [T, T, T];
  const each = <T>(of: (view: View, i: 0 | 1 | 2) => T): Each<T> => [of(a, 0), of(b, 1), of(c, 2)];
  const planes = each(plane);
  const [first] = planes;

  // All maps use the same isotropic mip from the flat projection. Parallax shifts UVs
  // across depth edges, where their derivatives would select too coarse a mip.
  const dx = dFdx(first.uv);
  const dy = dFdy(first.uv);
  const texels = max(length(dx), length(dy)).mul(cell).toVar();
  const mip = min(log2(max(texels.mul(exp2(mipBias)), 1)), Math.log2(cell)).toVar();
  // Half a texel of the coarser mip in the trilinear blend keeps every read inside its frame.
  const inset = exp2(ceil(mip))
    .mul(0.5 / cell)
    .toVar();
  const read = (map: Texture, uv: Node<"vec2">) => texture(map, uv).level(mip);
  const atlas = (frame: Node<"vec2">, uv: Node<"vec2">) => frame.add(clamp(uv, inset, inset.oneMinus())).div(frames);
  const inside = (uv: Node<"vec2">) => step(0, uv.x).mul(step(0, uv.y)).mul(step(uv.x, 1)).mul(step(uv.y, 1));

  // Of three values, one per frame, the first where `firstWins`, else the second where `secondWins`, else the third.
  const choose = <T extends "float" | "vec2" | "vec4">(firstWins: Node<"bool">, secondWins: Node<"bool">, [x, y, z]: Each<Node<T>>) =>
    select(firstWins, x, select(secondWins, y, z));
  // The plane of the frame `choose` gives.
  const planeOf = (firstWins: Node<"bool">, secondWins: Node<"bool">) => {
    const field = <T extends "float" | "vec2">(of: (plane: Plane) => Node<T>) => {
      const values = each((_, i) => of(planes[i]));
      return Var<T, Node<T>>(choose(firstWins, secondWins, values));
    };
    return { frame: field((p) => p.frame), uv: field((p) => p.uv), slope: field((p) => p.slope), t: field((p) => p.t), along: field((p) => p.along) };
  };

  // The frame nearest the view direction. The parallax walk runs in it, its texels seed the
  // random pick below, and shadow maps take their depth from it.
  const aStrongest = a.weight.greaterThanEqual(max(b.weight, c.weight));
  const bStrongest = b.weight.greaterThanEqual(c.weight);

  // With parallax, the distance along the view ray to where it meets the strongest
  // frame's surface, found by its depth walk. It is the depth of the last step's texel,
  // one step behind the point the maps are read at: reading the depth there would cost
  // another read, and at a depth edge the two can belong to different surfaces.
  const walk = () => {
    const strongest = planeOf(aStrongest, bStrongest);
    let uv: Node<"vec2"> = strongest.uv;
    let offset: Node<"float"> = float(0);
    for (let k = 0; k < pass.parallax; k++) {
      if (k > 0) uv = strongest.uv.add(strongest.slope.mul(offset)).toVar();
      offset = read(maps.normalDepth, atlas(strongest.frame, uv)).a.sub(0.5).mul(radius.mul(2)).toVar();
    }
    return strongest.t.add(offset.div(strongest.along)).toVar();
  };
  const walked = pass.parallax > 0 ? walk() : null;
  // Frame-local uv in each frame: the walked point, projected into all three so they read
  // the same point, else where the ray meets each frame's plane.
  const uvs: Each<Node<"vec2">> = walked
    ? each(({ origin, ray }) => origin.xy.add(ray.xy.mul(walked)).div(halfSize.mul(2)).add(0.5).toVar())
    : each((_, i) => planes[i].uv);
  const ats = each((view, i) => atlas(view.frame, uvs[i]).toVar());

  // Colour and coverage blend the three frames, each by its weight × its coverage, so a
  // frame that does not cover this pixel cannot bleed its colour into it.
  const bases = each((_, i) => read(maps.base, ats[i]).toVar());
  const covered = each(({ weight }, i) => weight.mul(inside(uvs[i])).mul(bases[i].a).toVar());
  const [c0, c1, c2] = covered;
  const cover = c0.add(c1).add(c2).toVar();
  const rgb = bases[0].rgb.mul(c0).add(bases[1].rgb.mul(c1)).add(bases[2].rgb.mul(c2)).div(max(cover, 1e-4));

  // Normal-depth, orm and emissive come from one of the three frames, picked with a chance
  // of its share of the coverage: each of those maps is read once. Each block of the
  // strongest frame's atlas texels draws one number: the hash of the block's corner, which
  // a share of the blocks keep when the block doubles. A block is a texel of the mip the
  // unbiased footprint selects, one to two pixels when minified, a texel when magnified.
  // The frames share [0, cover) in spans of their coverage, in the order of the views, and
  // the frame whose span holds the number wins.
  const block = exp2(ceil(max(log2(max(texels, 1e-4)), 0))).toVar();
  const strongestAt = choose(aStrongest, bStrongest, ats).toVar();
  const pick = hash12(floor(strongestAt.mul(frames).mul(cell).div(block)).mul(block))
    .mul(cover)
    .toVar();
  const inFirst = pick.lessThan(c0);
  const inSecond = pick.lessThan(c0.add(c1));
  const at = choose(inFirst, inSecond, ats).toVar();
  // where the number lies in the winning span, again uniform in [0, 1) and independent of the pick
  const within = () => pick.sub(choose(inFirst, inSecond, [float(0), c0, c0.add(c1)])).div(max(choose(inFirst, inSecond, covered), 1e-4));
  let sampled: Node<"vec4"> | undefined;
  const sample = () => (sampled ??= read(maps.normalDepth, at).toVar());
  // The distance along the ray to the surface: the walked point, else a frame's depth. Shadow
  // maps take the strongest frame's, so they do not change from block to block. Lit passes
  // take the picked frame's, whose texel lighting reads anyway, rather than read another.
  const run = () => {
    if (walked) return walked;
    const { t, along } = pass.lit ? planeOf(inFirst, inSecond) : planeOf(aStrongest, bStrongest);
    const texel = pass.lit ? sample() : read(maps.normalDepth, strongestAt);
    return t.add(texel.a.sub(0.5).mul(radius.mul(2)).div(along));
  };

  const minified = clamp(texels.sub(1), 0, 1);
  const grain = dither(screenCoordinate.xy.add(17));
  const threshold = mix(float(cutoff), grain, minified);
  // three.js builds a reconstructed depth (always in shadow maps) before its mask's discard.
  // Without parallax that depth reads a normal-depth texel; discarding empty pixels here
  // first lets the GPU skip it wherever a whole group of them is empty.
  if (!pass.multisampled) Discard(cover.lessThan(threshold));

  // Baked coverage to screen coverage. Magnified (a texel spans pixels), the edge is
  // sharpened around the cutoff, centred on it. Minified, a texel already holds a pixel's
  // worth of supersampled coverage, so it is kept and dithered: both alpha-to-coverage and
  // a plain cutoff round fractional coverage away, erasing branches, wires and sparse
  // foliage in the distance.
  let alpha: Node<"float">;
  let covers: Node<"bool">;
  if (pass.multisampled) {
    const sharp = clamp(
      cover
        .sub(cutoff)
        .div(max(fwidth(cover), 1e-4))
        .add(0.5),
      0,
      1,
    );
    // Dither by one sample step (4x MSAA), faded out toward 0 and 1 so empty stays empty
    // and solid stays solid. Hardware alpha-to-coverage rounds to a sample count, some
    // GPUs down, some to nearest; offsetting the noise by a quarter step keeps either
    // within 1/8 sample, where centred noise loses coverage.
    const dithered = clamp(
      cover.add(
        grain
          .sub(0.25)
          .mul(0.25)
          .mul(min(min(cover, cover.oneMinus()).mul(4), 1)),
      ),
      0,
      1,
    );
    alpha = mix(sharp, dithered, minified).toVar();
    covers = alpha.greaterThan(0);
  } else {
    alpha = float(1);
    covers = cover.greaterThanEqual(threshold);
  }

  let point: ReturnType<Surface["resolve"]> | undefined;
  const resolve = () => {
    if (point) return point;
    const s = run().toVar();
    const clip = cameraProjectionMatrix.mul(cameraViewMatrix).mul(vec4(card.worldPoint.add(card.worldRay.mul(s)), 1));
    // Stop short toward the camera by a texel and depth step: the light's and the camera's frames
    // resolve slightly different surfaces, otherwise the receiver shades itself.
    const short = s.sub(
      halfSize
        .mul(2 / cell)
        .add(radius.mul(2 / 255))
        .div(rayLength),
    );
    point = { depth: clip.z.div(clip.w), shadowPosition: card.worldPoint.add(card.worldRay.mul(short)) };
    return point;
  };

  let lighting: Lighting | undefined;
  const light = (): Lighting => {
    if (lighting) return lighting;
    const mean = sample().rgb.mul(2).sub(1).toVar();
    const orm = read(maps.orm, at).toVar();
    // How far the normals agree, kept above 0 for what divides by it.
    const agreed = clamp(length(mean), 1e-3, 1).toVar();
    // Toksvig: the spread of the averaged normal widens the specular lobe, so distant
    // foliage and bumpy rock stop sparkling.
    const roughness = sqrt(min(orm.g.mul(orm.g).add(agreed.oneMinus().div(agreed)), 1));
    // orm.a is the share shading with the normal rather than its opposite: pick one per block.
    const side = select(within().lessThan(orm.a), float(1), float(-1));
    const spread: Node<"vec3"> = card.toView(mean).mul(side).mul(agreed).toVar();
    // Lean the shading normal toward the view by what unit normals agreeing this little have beside their mean. A heuristic,
    // not their visible mean, whose lean grows with the view angle: what it fixes is the mean of grass pointing up, into
    // glare from a low sun ahead.
    const leaned = normalize(spread.add(positionViewDirection.mul(sqrt(agreed.mul(agreed).oneMinus()))));
    const emissive = maps.emissive ? read(maps.emissive, at).rgb : null;
    lighting = { normal: leaned, spread, roughness, metalness: orm.b, occlusion: orm.r, emissive };
    return lighting;
  };
  return {
    color: vec4(rgb, alpha),
    drawn: covers.and(keepsPixel()),
    resolve,
    light: pass.lit ? light : null,
  };
}

/**
 * The mean of saturate(dot(n, direction)) over the normals an averaged `normal` stands
 * for, whose length is how far they agree. Fitted to normals spread over the half of the
 * sphere that faces the camera (all a view shows of a surface), within 0.01: exact for
 * light along the mean and at length 1, where it is the clamped cosine.
 */
export function cosine(normal: Node<"vec3">, direction: Node<"vec3">): Node<"float"> {
  const along = dot(normal, direction);
  const agree = dot(normal, normal);
  return along
    .add(
      sqrt(
        along.mul(along).add(
          agree
            .oneMinus()
            .mul(along.mul(along).div(max(agree, 1e-8)).oneMinus())
            .div(3),
        ),
      ),
    )
    .mul(0.5);
}
