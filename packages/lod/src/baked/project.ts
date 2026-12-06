import {
  BufferAttribute,
  BufferGeometry,
  DoubleSide,
  HalfFloatType,
  Mesh,
  NearestFilter,
  NodeMaterial,
  OrthographicCamera,
  RenderTarget,
  Scene,
  SRGBColorSpace,
  UnsignedByteType,
  Vector3,
  Vector4,
  type Material,
  type Node,
  type Object3D,
  type Renderer,
} from "three/webgpu";
import { Fn, If, Loop, attribute, float, int, ivec2, max, min, mrt, normalize, positionGeometry, textureLoad, uniformArray, uv, vec3, vec4 } from "three/tsl";
import { at } from "../at.js";
import { bakeCopy, readBytes, readFloats, zeroes } from "../bake.js";
import { boundingBox, showDetail } from "../source/detail.js";
import { tangentFrame } from "../source/frame.js";
import { isGlass, swapMaterials } from "../impostor/bake/materials.js";
import { originalOf } from "../levels/material.js";
import { isLight, isMesh } from "../three.js";
import { nextTask } from "../task.js";
import type { Low } from "./low.js";

/** The baked maps, RGBA8 each but the glow, row 0 at v = 0. */
export interface Maps {
  /** sRGB base colour; alpha 255 where the surface is, 0 where it is cut out */
  color: Uint8Array;
  /** tangent-space normal, in the frame three derives from the low mesh's UVs */
  normal: Uint8Array;
  /** R occlusion, G roughness, B metalness */
  orm: Uint8Array;
  /** the glow: the light the surface has of its own, whatever the scene's lights, linear RGBA floats; null where it has none */
  glow: Float32Array | null;
  /**
   * sRGB response to the sky's light of what shows through glass, through the glass: the light it sends back under a
   * uniform sky of radiance 1, as its own materials, their occlusion included, reflect it, averaged over the views (see
   * `projection`); null where nothing does
   */
  through: Uint8Array | null;
}

/** The directions the source is seen from: toward the faces, edges and corners of a cube. */
const VIEWS = (() => {
  const views: Vector3[] = [];
  for (let x = -1; x <= 1; x++) for (let y = -1; y <= 1; y++) for (let z = -1; z <= 1; z++) if (x || y || z) views.push(new Vector3(x, y, z).normalize());
  return views;
})();

/** How the views lie side by side in one target: `COLUMNS` across, top row first. */
const COLUMNS = 6;
const ROWS = Math.ceil(VIEWS.length / COLUMNS);

/** Most pixels a view renders across: the targets hold every view, in half floats. */
const MAX_VIEW = 512;

/**
 * Project `source`'s surface onto `low`'s texels, `size` square, on `renderer`'s GPU. The source is rendered unlit with
 * its own materials (see `swapMaterials`) from each of `VIEWS`, orthographically; each texel takes what the view
 * facing its normal best sees there, from a view that sees the source at the texel or behind it: nothing of the
 * source in front of the low surface by more than `reach`. Over an open source such as a canopy of leaves, a texel
 * between them takes the leaves lower down that a viewer sees through the gap. A texel no view sees anything at is open:
 * cut out if `cutout`, as the source shows nothing there either, else (an opaque low mesh cannot show a hole) coloured
 * like its neighbours. Texels no surface was baked into are filled from their neighbours, so filtering and mips do not
 * pull in black at chart edges.
 *
 * Glass (see `isGlass`) bakes as itself. The source drawn with its own materials in no light, glass left out, shows the
 * light it has of its own, such as emissive lamps and light maps, and a material's own `envMap`'s reflection: its glow.
 * Behind glass, the texel takes that light by the share the glass lets through, and the response to a uniform sky of
 * what shows there, less that light, which the scene's indirect light scales (see `BakedMaterial`): a room behind a
 * window shows in its own light and the daylight its own occlusion lets in, never in the sun on the facade.
 */
export async function project(source: Object3D, low: Low, size: number, texelSize: number, reach: number, cutout: boolean, renderer: Renderer): Promise<Maps> {
  const copy = await bakeCopy(source);
  const root = copy.root;
  root.matrix.identity();
  root.matrix.decompose(root.position, root.quaternion, root.scale);
  root.updateMatrixWorld(true);
  root.visible = true;
  showDetail(root);
  const bounds = boundingBox(root);
  const centre = bounds.getCenter(new Vector3());
  const radius = bounds.getSize(new Vector3()).length() / 2;
  const distance = 2 * radius + 1e-3;
  const scene = new Scene().add(root);
  const camera = new OrthographicCamera(-radius, radius, radius, -radius, 0, 4 * radius + 1e-3);
  camera.matrixAutoUpdate = false;
  camera.layers.enableAll();
  const pixels = Math.min(MAX_VIEW, 2 ** Math.ceil(Math.log2((2 * radius) / texelSize)));
  const disposables: { dispose(): void }[] = [];
  /** A half-float target of every view, or of `side` texels square, with the outputs `names`. */
  const target = (names: readonly string[], side?: number) => {
    const made = new RenderTarget(side ?? pixels * COLUMNS, side ?? pixels * ROWS, {
      count: names.length,
      type: HalfFloatType,
      minFilter: NearestFilter,
      magFilter: NearestFilter,
      depthBuffer: !side,
    });
    names.forEach((name, i) => (at(made.textures, i).name = name));
    disposables.push(made);
    return made;
  };
  // What the views see of the source drawn with its own materials, glass left out: in no light, and under a uniform sky.
  const unlit = target(["light"]);
  const sky = target(["light"]);
  // The outermost surface, glass included, drawn as `swapMaterials` draws it.
  const front = target(["base", "normalDepth", "orm", "glass"]);
  const shot = new RenderTarget(size, size, { count: 4, type: UnsignedByteType, minFilter: NearestFilter, magFilter: NearestFilter });
  ["color", "normal", "orm", "through"].forEach((name, i) => (at(shot.textures, i).name = name));
  at(shot.textures, 0).colorSpace = at(shot.textures, 3).colorSpace = SRGBColorSpace;
  disposables.push(shot);
  const glowShot = target(["light"], size);
  const bases = VIEWS.map(basisOf);
  const previous = renderer.getRenderTarget();
  /** Draw every view into `views`. */
  const shoot = async (views: RenderTarget) => {
    const zero = zeroes(views.textures.map((texture) => texture.name));
    disposables.push(zero.material);
    renderer.setRenderTarget(views);
    renderer.clear(false, true, true);
    zero.quad.render(renderer);
    for (const [i, { direction, tangent, bitangent }] of bases.entries()) {
      // WebGPU counts viewport rows from the top, as the views lie.
      views.viewport.set((i % COLUMNS) * pixels, Math.floor(i / COLUMNS) * pixels, pixels, pixels);
      camera.matrix.makeBasis(tangent, bitangent, direction).setPosition(centre.clone().addScaledVector(direction, distance));
      camera.updateMatrixWorld(true);
      renderer.render(scene, camera);
      // Yield to the page between views, so that a long bake does not freeze it.
      await nextTask();
    }
  };
  try {
    // In no light: the source's own lights, which a source such as @drawcall/mesh's bakes into light maps, are put out.
    root.traverse((node) => {
      if (isLight(node)) node.visible = false;
    });
    const meshes: Mesh[] = [];
    root.traverse((node) => {
      if (isMesh(node)) meshes.push(node);
    });
    const own = meshes.map((mesh) => mesh.material);
    const hidden = new NodeMaterial();
    hidden.visible = false;
    disposables.push(hidden);
    const unglazed = (material: Material) => (isGlass(material) ? hidden : originalOf(material));
    for (const mesh of meshes) mesh.material = Array.isArray(mesh.material) ? mesh.material.map(unglazed) : unglazed(mesh.material);
    await shoot(unlit);
    // A uniform sky of radiance 1, which each material takes as it takes the scene's environment: by its aoMap and, in
    // a merged mesh, its baked AO. Lambert and Phong materials take the environment as a reflection alone, so behind
    // glass they show little of the scene's indirect light.
    scene.environmentNode = vec3(1);
    await shoot(sky);
    scene.environmentNode = null;
    meshes.forEach((mesh, i) => (mesh.material = at(own, i)));
    disposables.push(...swapMaterials(root, { distance, radius, textureBias: 0 }).materials);
    await shoot(front);
    const materials = projection({ front, unlit, sky }, pixels, bases, { centre, radius, reach });
    disposables.push(materials.maps, materials.glow);
    const shell = new Mesh(shellGeometry(low), materials.maps);
    disposables.push(shell.geometry);
    shell.frustumCulled = false;
    const shellScene = new Scene().add(shell);
    const zero = zeroes(["color", "normal", "orm", "through"]);
    disposables.push(zero.material);
    renderer.setRenderTarget(shot);
    zero.quad.render(renderer);
    renderer.render(shellScene, camera);
    renderer.setRenderTarget(glowShot);
    renderer.clear(true, false, false);
    shell.material = materials.glow;
    renderer.render(shellScene, camera);
    const [color, normal, orm, through] = await Promise.all([0, 1, 2, 3].map((i) => readBytes(renderer, shot, i)));
    if (!color || !normal || !orm || !through) throw new Error("bakeMesh: a baked map is missing");
    const glow = await readFloats(renderer, glowShot, 0);
    const maps = { color, normal, orm, glow: shows(glow, orm) ? glow : null, through: shows(through, orm) ? through : null };
    finish(maps, size, cutout);
    return maps;
  } finally {
    renderer.setRenderTarget(previous);
    for (const made of disposables) made.dispose();
    copy.dispose();
  }
}

/** Whether `layer`, RGBA per texel, has colour at a texel covered (orm's alpha). */
function shows(layer: Float32Array | Uint8Array, orm: Uint8Array): boolean {
  for (let t = 0; t < orm.length / 4; t++)
    if (orm[t * 4 + 3] && ((layer[t * 4] ?? 0) > 0 || (layer[t * 4 + 1] ?? 0) > 0 || (layer[t * 4 + 2] ?? 0) > 0)) return true;
  return false;
}

/** A view looking back along `direction`, with its right and up. */
interface View {
  direction: Vector3;
  tangent: Vector3;
  bitangent: Vector3;
}

function basisOf(direction: Vector3): View {
  const up = Math.abs(direction.y) > 0.99 ? new Vector3(0, 0, 1) : new Vector3(0, 1, 0);
  const tangent = new Vector3().crossVectors(up, direction).normalize();
  return { direction, tangent, bitangent: new Vector3().crossVectors(direction, tangent) };
}

/**
 * `low` as triangles of their own, laid out in UV space, each corner with the smoothed normal, the triangle's own and
 * the tangent frame three derives there for a normal map (see `tangentFrame`).
 */
function shellGeometry({ positions, normals, uvs, index }: Low): BufferGeometry {
  const count = index.length;
  const attributes = { position: 3, normal: 3, uv: 2, face: 3, tangent: 3, bitangent: 3 } as const;
  const data = Object.fromEntries(Object.entries(attributes).map(([name, size]) => [name, new Float32Array(count * size)])) as Record<
    keyof typeof attributes,
    Float32Array
  >;
  const p = [new Vector3(), new Vector3(), new Vector3()] as const;
  const e1 = new Vector3();
  const e2 = new Vector3();
  const face = new Vector3();
  const n = new Vector3();
  const t = new Vector3();
  const b = new Vector3();
  for (let i = 0; i < count; i += 3) {
    const corners = [index[i] ?? 0, index[i + 1] ?? 0, index[i + 2] ?? 0] as const;
    corners.forEach((v, k) => at(p, k).fromArray(positions, v * 3));
    e1.subVectors(p[1], p[0]);
    e2.subVectors(p[2], p[0]);
    face.crossVectors(e1, e2).normalize();
    const u = (k: number, c: number) => uvs[at(corners, k) * 2 + c] ?? 0;
    corners.forEach((v, k) => {
      const o = i + k;
      at(p, k).toArray(data.position, o * 3);
      n.fromArray(normals, v * 3)
        .normalize()
        .toArray(data.normal, o * 3);
      data.uv.set([u(k, 0), u(k, 1)], o * 2);
      face.toArray(data.face, o * 3);
      tangentFrame(e1, e2, u(1, 0) - u(0, 0), u(1, 1) - u(0, 1), u(2, 0) - u(0, 0), u(2, 1) - u(0, 1), n, t, b);
      t.toArray(data.tangent, o * 3);
      b.toArray(data.bitangent, o * 3);
    });
  }
  const geometry = new BufferGeometry();
  for (const [name, size] of Object.entries(attributes)) geometry.setAttribute(name, new BufferAttribute(data[name as keyof typeof attributes], size));
  return geometry;
}

/**
 * The materials that draw the low shell in UV space, each texel taking what the view facing it best sees there of
 * those that see the source at the texel or behind it (see `project`): one draws the maps, the other the glow. Every
 * view lies `pixels` square in each target.
 */
function projection(
  { front, unlit, sky }: { front: RenderTarget; unlit: RenderTarget; sky: RenderTarget },
  pixels: number,
  bases: readonly View[],
  { centre, radius, reach }: { centre: Vector3; radius: number; reach: number },
): { maps: NodeMaterial; glow: NodeMaterial } {
  const forwards = uniformArray<"vec4">(
    bases.map(({ direction }) => new Vector4(direction.x, direction.y, direction.z, 0)),
    "vec4",
  );
  const rights = uniformArray<"vec4">(
    bases.map(({ tangent }) => new Vector4(tangent.x, tangent.y, tangent.z, 0)),
    "vec4",
  );
  const ups = uniformArray<"vec4">(
    bases.map(({ bitangent }) => new Vector4(bitangent.x, bitangent.y, bitangent.z, 0)),
    "vec4",
  );
  const read = (views: RenderTarget, name: string, texel: Node<"ivec2">) => {
    const texture = views.textures.find((t) => t.name === name);
    if (!texture) throw new Error(`bakeMesh: no view output ${name}`);
    return textureLoad(texture, texel);
  };
  const point = positionGeometry;
  const smooth = normalize(attribute<"vec3">("normal", "vec3"));
  const face = normalize(attribute<"vec3">("face", "vec3"));
  // Rays follow the smoothed normal, so creases leave no gaps, unless smoothing broke down (back-to-back cards
  // welded). Which side faces out is the low triangle's.
  const out = smooth.dot(face).greaterThan(0.2).select(smooth, face);
  const local = point.sub(vec3(centre));
  /**
   * How view `i` faces the point, and its pixel there, top row first as the GPU stores it; whether it sees the source
   * there, with nothing of it in front of the low surface; and the share of light the glass seen there lets through.
   */
  const viewOf = (i: Node<"int">) => {
    const along = forwards.element(i).xyz;
    const x = local.dot(rights.element(i).xyz).div(radius).mul(0.5).add(0.5);
    const y = local.dot(ups.element(i).xyz).div(radius).mul(0.5).add(0.5);
    const corner = ivec2(i.mod(COLUMNS).mul(pixels), i.div(COLUMNS).mul(pixels));
    const texel = corner.add(ivec2(int(x.mul(pixels)), int(float(1).sub(y).mul(pixels))));
    // The depth the point would have there (see `swapMaterials`).
    const here = local.dot(along).div(radius).mul(0.5).add(0.5);
    const inside = x.greaterThanEqual(0).and(x.lessThan(1)).and(y.greaterThanEqual(0)).and(y.lessThan(1));
    const coverage = read(front, "base", texel).a;
    const sees = inside.and(coverage.greaterThan(0)).and(
      read(front, "normalDepth", texel)
        .a.div(max(coverage, 1e-6))
        .lessThanEqual(here.add(reach / radius / 2)),
    );
    // The share of light glass seen there lets through, 0 where it is no glass.
    return { facing: out.dot(along), texel, sees, through: read(front, "glass", texel).a.div(max(coverage, 1e-6)) };
  };
  // The view that sees the point and faces it best, and its pixel there: x, y and the view's index, or -1 for none.
  const choose = Fn(() => {
    const best = float(0).toVar();
    const chosen = vec3(-1).toVar();
    Loop(bases.length, ({ i }) => {
      const { facing, texel, sees } = viewOf(i);
      If(facing.greaterThan(best).and(sees), () => {
        best.assign(facing);
        chosen.assign(vec3(float(texel.x), float(texel.y), float(i)));
      });
    });
    return chosen;
  })();
  /**
   * The light `views` show at the point through whatever glass is there, averaged over every view that sees the point,
   * weighted by how it faces it: what a window shows depends on where it is seen from, the room's lit back wall straight
   * on, its reveal and dim sides at an angle, which a flat shell can only average over.
   */
  const averaged = (views: RenderTarget) =>
    Fn(() => {
      const sum = vec4(0).toVar();
      Loop(bases.length, ({ i }) => {
        const { facing, texel, sees, through } = viewOf(i);
        If(facing.greaterThan(0).and(sees), () => {
          sum.addAssign(vec4(read(views, "light", texel).rgb.mul(through.greaterThan(0).select(through, 1)).mul(facing), facing));
        });
      });
      return sum.rgb.div(max(sum.a, 1e-6));
    })();
  const found = choose.z.greaterThanEqual(0);
  const pixel = ivec2(int(choose.x), int(choose.y));
  const base = read(front, "base", pixel);
  const coverage = max(base.a, 1e-6);
  const seen = read(front, "normalDepth", pixel).div(coverage);
  // The glass seen: the light it gives off, and the share of light it lets through.
  const pane = read(front, "glass", pixel).div(coverage);
  const through = pane.a;
  const glass = through.greaterThan(0);
  const tangent = attribute<"vec3">("tangent", "vec3");
  const bitangent = attribute<"vec3">("bitangent", "vec3");
  // The seen object-space normal in the frame (tangent, bitangent, smooth), which need not be orthonormal.
  const n = seen.rgb.mul(2).sub(1);
  const det = tangent.dot(bitangent.cross(smooth));
  const solved = vec3(n.dot(bitangent.cross(smooth)), n.dot(smooth.cross(tangent)), n.dot(tangent.cross(bitangent))).div(det);
  const color = min(base.rgb.div(coverage), 1);
  const orm = read(front, "orm", pixel).rgb.div(coverage);
  const shown = averaged(unlit);
  // Glass glows by what lies behind it and by its own light.
  const glow = glass.select(shown.add(pane.rgb), read(unlit, "light", pixel).rgb);
  const response = max(averaged(sky).sub(shown), 0);
  const made = () => {
    const material = new NodeMaterial();
    material.side = DoubleSide;
    material.depthTest = material.depthWrite = false;
    // The shell's UVs are the target's texels: v = 0 is the bottom row, as the maps lie.
    material.vertexNode = vec4(uv().mul(2).sub(1), 0, 1);
    return material;
  };
  const maps = made();
  // A covered texel no view sees stays open: colour's alpha 0, orm's 1 (see `finish`).
  maps.mrtNode = mrt({
    color: found.select(vec4(color, 1), vec4(0)),
    normal: found.select(vec4(normalize(solved).mul(0.5).add(0.5), 1), vec4(0)),
    orm: found.select(vec4(orm, 1), vec4(0, 0, 0, 1)),
    through: found.and(glass).select(vec4(min(response, 1), 1), vec4(0, 0, 0, 1)),
  });
  const glowing = made();
  glowing.fragmentNode = found.select(vec4(glow, 1), vec4(0));
  return { maps, glow: glowing };
}

/** What a texel became: no low triangle covers it, a surface was baked, or no view saw anything there. */
const EMPTY = 0;
const BAKED = 1;
const OPEN = 2;

/**
 * Settle the maps as read back: colours and the glow spread over everything not baked, open texels included, so coverage
 * edges do not fringe; coverage spreads only into texels no triangle covers. A texel is covered where orm's alpha is,
 * baked where colour's is.
 */
function finish({ color, normal, orm, glow, through }: Maps, size: number, cutout: boolean): void {
  const count = size * size;
  const state = new Uint8Array(count);
  for (let t = 0; t < count; t++) state[t] = (color[t * 4 + 3] ?? 0) > 0 ? BAKED : (orm[t * 4 + 3] ?? 0) > 0 ? OPEN : EMPTY;
  dilate(
    state,
    (texel) => texel === BAKED,
    [color, normal, orm, glow, through].filter((layer) => layer !== null),
    0,
    3,
    size,
  );
  for (let texel = 0; texel < count; texel++) color[texel * 4 + 3] = state[texel] === BAKED ? 255 : 0;
  if (cutout) {
    dilate(state, (texel) => texel !== EMPTY, [color], 3, 1, size);
    // Coverage stays a decision: in or out, at 0.5.
    for (let i = 3; i < color.length; i += 4) color[i] = (color[i] ?? 0) >= 128 ? 255 : 0;
  } else for (let i = 3; i < color.length; i += 4) color[i] = 255;
  for (let i = 3; i < color.length; i += 4) normal[i] = orm[i] = 255;
  if (through) for (let i = 3; i < through.length; i += 4) through[i] = 255;
}

/**
 * Fill every texel `known` rejects with the mean of its known 8 neighbours, ring by ring outwards until the whole
 * texture is filled: `channels` channels from `first` of each layer.
 */
function dilate(
  state: Uint8Array,
  known: (state: number) => boolean,
  layers: (Uint8Array | Float32Array)[],
  first: number,
  channels: number,
  size: number,
): void {
  const done = new Uint8Array(state.length);
  const queued = new Uint8Array(state.length);
  let ring = new Int32Array(state.length);
  let next = new Int32Array(state.length);
  let length = 0;
  for (let i = 0; i < state.length; i++) done[i] = known(state[i] ?? EMPTY) ? 1 : 0;
  const enqueue = (i: number) => {
    const x = i % size;
    const y = (i - x) / size;
    for (let dy = -1; dy <= 1; dy++)
      for (let dx = -1; dx <= 1; dx++) {
        const nx = x + dx;
        const ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= size || ny >= size) continue;
        const j = ny * size + nx;
        if (done[j] || queued[j]) continue;
        queued[j] = 1;
        next[length++] = j;
      }
  };
  for (let i = 0; i < state.length; i++) if (done[i]) enqueue(i);
  while (length > 0) {
    [ring, next] = [next, ring];
    const count = length;
    length = 0;
    for (let r = 0; r < count; r++) {
      const i = ring[r] ?? 0;
      const x = i % size;
      const y = (i - x) / size;
      for (const layer of layers)
        for (let c = first; c < first + channels; c++) {
          let sum = 0;
          let n = 0;
          for (let dy = -1; dy <= 1; dy++)
            for (let dx = -1; dx <= 1; dx++) {
              const nx = x + dx;
              const ny = y + dy;
              if (nx < 0 || ny < 0 || nx >= size || ny >= size) continue;
              const j = ny * size + nx;
              if (!done[j]) continue;
              sum += layer[j * 4 + c] ?? 0;
              n++;
            }
          if (n > 0) layer[i * 4 + c] = layer instanceof Float32Array ? sum / n : Math.round(sum / n);
        }
    }
    // A ring becomes a source only for the next one.
    for (let r = 0; r < count; r++) done[ring[r] ?? 0] = 1;
    for (let r = 0; r < count; r++) enqueue(ring[r] ?? 0);
  }
}
