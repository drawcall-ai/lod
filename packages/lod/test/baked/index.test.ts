import {
  AmbientLight,
  BoxGeometry,
  DataTexture,
  DirectionalLight,
  Group,
  InstancedMesh,
  LinearFilter,
  Matrix4,
  Mesh,
  MeshBasicMaterial,
  MeshPhysicalMaterial,
  MeshStandardMaterial,
  PerspectiveCamera,
  PlaneGeometry,
  RGBAFormat,
  SRGBColorSpace,
  Scene,
  SphereGeometry,
  type BufferGeometry,
  type Object3D,
} from "three/webgpu";
import { describe, expect, it } from "vitest";
import { bakeMesh } from "../../src/baked/index.js";
import type { Impostor } from "../../src/impostor/impostor.js";
import { ImpostorMesh } from "../../src/impostor/mesh/index.js";
import { Lod } from "../../src/lod.js";
import { isStandardNode } from "../../src/three.js";
import { GPU_TIMEOUT, bakeRenderer, render as draw } from "../renderer.js";
import { lodOf } from "../instances.js";
import { emitting, house } from "../house.js";

/** A pattern of 8×8 colour blocks. */
function blocks(): DataTexture {
  const data = new Uint8Array(8 * 8 * 4);
  for (let i = 0; i < 64; i++) data.set([(i * 37) % 256, (i * 91) % 256, (i * 53 + 80) % 256, 255], i * 4);
  const map = new DataTexture(data, 8, 8, RGBAFormat);
  map.colorSpace = SRGBColorSpace;
  map.magFilter = LinearFilter;
  map.needsUpdate = true;
  return map;
}

const textured = (geometry: BufferGeometry) => new Mesh(geometry, new MeshStandardMaterial({ map: blocks(), roughness: 0.7 }));

/** `object` lit from one side, seen from `eye`, as RGBA pixels on a transparent background. */
function render(object: Object3D, eye: [number, number, number]): Promise<Uint8Array> {
  const sun = new DirectionalLight(0xffffff, 2);
  sun.position.set(1, 2, 3);
  const scene = new Scene().add(object, sun, new AmbientLight(0xffffff, 0.5));
  const camera = new PerspectiveCamera(40, 1, 0.1, 100);
  camera.position.set(...eye);
  camera.lookAt(0, 0, 0);
  return draw(scene, camera).finally(() => scene.remove(object));
}

/** Mean difference of the colour channels, in 8-bit steps, over the pixels `real` covers. */
function difference(real: Uint8Array, fake: Uint8Array): number {
  let sum = 0;
  let count = 0;
  for (let i = 0; i < real.length; i += 4) {
    if (real[i + 3] === 0) continue;
    for (let c = 0; c < 3; c++) sum += Math.abs((real[i + c] ?? 0) - (fake[i + c] ?? 0));
    count += 3;
  }
  return sum / count;
}

/** The baked base colour pixels of `mesh`. */
function colors(mesh: Mesh): Uint8Array {
  const { material } = mesh;
  if (Array.isArray(material) || !isStandardNode(material) || !(material.map instanceof DataTexture)) throw new Error("expected a baked material");
  const { data } = material.map.image;
  if (!(data instanceof Uint8Array)) throw new Error("expected 8-bit pixels");
  return data;
}

const EYES: Array<[number, number, number]> = [
  [2, 1.5, 2.5],
  [-2.5, 1, 1.5],
  [0.5, -2, -2.5],
];

describe("bakeMesh", { timeout: GPU_TIMEOUT }, () => {
  it("bakes a mesh that renders like its source", async () => {
    const source = textured(new BoxGeometry(1, 1, 1, 6, 6, 6));
    const baked = await bakeMesh(source, { renderer: bakeRenderer, textureSize: 256 });
    expect(baked.geometry.index?.count).toBeLessThan((source.geometry.index?.count ?? 0) / 4);
    for (const eye of EYES) {
      const real = await render(source, eye);
      // A plain grey box is off by 7 to 23 here.
      expect(difference(real, await render(baked, eye))).toBeLessThan(5);
    }
  });

  it("bakes the textures of a source in which some meshes have no UVs", async () => {
    const plain = new BoxGeometry(0.3, 0.3, 0.3);
    plain.deleteAttribute("uv");
    const corner = new Mesh(plain, new MeshStandardMaterial({ color: 0x806040 }));
    corner.position.set(0.6, 0.6, 0.6);
    const source = new Group().add(textured(new BoxGeometry(1, 1, 1, 6, 6, 6)), corner);
    const baked = await bakeMesh(source, { renderer: bakeRenderer, textureSize: 256 });
    for (const eye of EYES) expect(difference(await render(source, eye), await render(baked, eye))).toBeLessThan(6);
  });

  it("uses a low mesh's own UVs when they are usable, and unwraps it again when they overlap", async () => {
    const source = textured(new PlaneGeometry(1, 1, 8, 8));
    const plane = new PlaneGeometry(1, 1);
    const own = await bakeMesh(source, { renderer: bakeRenderer, low: new Mesh(plane), textureSize: 64 });
    expect(own.geometry.getAttribute("uv").array).toEqual(plane.getAttribute("uv").array);

    // Every face of a box spans all of 0..1.
    const box = new BoxGeometry(1, 1, 1);
    const unwrapped = await bakeMesh(textured(new BoxGeometry(1, 1, 1, 4, 4, 4)), { renderer: bakeRenderer, low: new Mesh(box), textureSize: 64 });
    expect(unwrapped.geometry.getAttribute("uv").array).not.toEqual(box.getAttribute("uv").array);
  });

  it("bakes every instance of a Lod or an InstancedMesh, as the same meshes placed by hand", async () => {
    const geometry = new BoxGeometry(1, 1, 1, 3, 3, 3);
    const material = new MeshStandardMaterial({ map: blocks() });
    const spots = [new Matrix4().makeTranslation(-1, 0, 0), new Matrix4().makeRotationY(0.5).setPosition(1, 0.3, 0), new Matrix4().makeTranslation(0, 0, 1.2)];
    const plain = new Group();
    for (const spot of spots) {
      const box = new Mesh(geometry, material);
      box.matrixAutoUpdate = false;
      // Instances hold their matrices in 32-bit floats: so do these, for an exact match.
      box.matrix.fromArray(Float32Array.from(spot.elements));
      plain.add(box);
    }
    const lod = lodOf([{ object: new Mesh(geometry, material) }, { object: new Mesh(new SphereGeometry(), material) }], spots);
    const instanced = new InstancedMesh(geometry, material, spots.length);
    spots.forEach((spot, i) => instanced.setMatrixAt(i, spot));
    const low = () => new Mesh(new BoxGeometry(3.2, 1.6, 3.2));
    const expected = colors(await bakeMesh(plain, { renderer: bakeRenderer, low: low(), textureSize: 64 }));
    expect(colors(await bakeMesh(new Group().add(lod), { renderer: bakeRenderer, low: low(), textureSize: 64 }))).toEqual(expected);
    expect(colors(await bakeMesh(instanced, { renderer: bakeRenderer, low: low(), textureSize: 64 }))).toEqual(expected);
  });

  it("refuses ImpostorMeshes, which have no surface to read", async () => {
    const impostor: Impostor = {
      version: 4,
      layout: "full",
      frames: 4,
      size: 16,
      box: [-1, 0, -1, 1, 2, 1],
      halfSize: 1.5,
      maps: ["base", "normalDepth", "orm"],
      layers: [0, 1, 2].map(() => ({ format: RGBAFormat, mipmaps: [16, 8, 4].map((size) => new Uint8Array(size * size * 4)) })),
    };
    await expect(bakeMesh(new Group().add(textured(new BoxGeometry()), new ImpostorMesh(impostor)), { renderer: bakeRenderer })).rejects.toThrow(
      /ImpostorMesh/,
    );
  });

  it("bakes normals that turn with an instance: a Lod turned by its instance looks like one turned whole", async () => {
    const baked = await bakeMesh(textured(new BoxGeometry(1, 1, 1, 4, 4, 4)), { renderer: bakeRenderer, textureSize: 128 });
    const turn = new Matrix4().makeRotationY(Math.PI / 2);
    const lod = new Lod([{ object: new Mesh(new BoxGeometry()) }, { object: baked.clone() }]);
    lod.forceLevel = 1;
    lod.quaternion.setFromRotationMatrix(turn);
    const instanced = lodOf([{ object: new Mesh(new BoxGeometry()) }, { object: baked.clone() }], [turn]);
    instanced.forceLevel = 1;
    const eye: [number, number, number] = [2, 1.5, 2.5];
    // A Lod's first render learns its renderer and draws nothing of it.
    for (const object of [lod, instanced]) await render(object, eye);
    expect(difference(await render(lod, eye), await render(instanced, eye))).toBeLessThan(1);
  });

  it("preserves a cut-out's coverage in the distance", async () => {
    // Sparse opaque cells, about 30%, like leaves: plain mips average them below the alpha test.
    const data = new Uint8Array(32 * 32 * 4).fill(255);
    let seed = 1;
    for (let i = 0; i < 32 * 32; i++) data[i * 4 + 3] = (seed = (seed * 16807) % 2147483647) / 2147483647 < 0.3 ? 255 : 0;
    const map = new DataTexture(data, 32, 32, RGBAFormat);
    map.needsUpdate = true;
    const plane = new PlaneGeometry(1, 1);
    const source = new Mesh(plane, new MeshStandardMaterial({ map, alphaTest: 0.5 }));
    const baked = await bakeMesh(source, { renderer: bakeRenderer, low: new Mesh(plane), textureSize: 64 });
    const covered = (pixels: Uint8Array) => pixels.filter((_, i) => i % 4 === 3 && pixels[i] !== 0).length;
    // About 8 px across. One nearest-filtered render of the source aliases badly: compare
    // coverage over subpixel phases, while the baked map samples its 8×8 mip.
    const pixel = (2 * Math.tan((20 * Math.PI) / 180) * 11) / 64;
    let far = 0;
    let reference = 0;
    for (let y = 0; y < 4; y++)
      for (let x = 0; x < 4; x++) {
        source.position.set((x / 4) * pixel, (y / 4) * pixel, 0);
        baked.position.copy(source.position);
        far += covered(await render(baked, [0, 0, 11]));
        reference += covered(await render(source, [0, 0, 11]));
      }
    expect(reference).toBeGreaterThan(160);
    expect(Math.abs(far - reference) / reference).toBeLessThan(0.35);
  });

  it("bakes what shows through the gaps of an open source, not the surface nearest the gap", async () => {
    // A canopy over half of the low plane, and far below the other half (beyond the
    // rays' first reach) the ground under the gap.
    const half = (color: number, y: number, cut = false) => {
      const material = new MeshStandardMaterial({ color, alphaTest: cut ? 0.5 : 0 });
      return new Mesh(new PlaneGeometry(1, 2).rotateX(-Math.PI / 2).translate(-0.5, y, 0), material);
    };
    const ground = half(0x0000ff, -1.5);
    ground.position.x = 1;
    const low = () => new Mesh(new PlaneGeometry(2, 2).rotateX(-Math.PI / 2));
    /** Mean RGBA of the baked texels over x > 0.6, the gap's far side. */
    const gap = async (source: Object3D) => {
      const data = colors(await bakeMesh(source, { renderer: bakeRenderer, low: low(), textureSize: 32 }));
      const sum = [0, 0, 0, 0];
      for (let y = 0; y < 32; y++) for (let x = 26; x < 32; x++) for (let c = 0; c < 4; c++) sum[c] = (sum[c] ?? 0) + (data[(y * 32 + x) * 4 + c] ?? 0);
      return sum.map((v) => v / (32 * 6));
    };
    const [r, , b] = await gap(new Group().add(half(0xff0000, 0), ground));
    expect(b).toBeGreaterThan(200);
    expect(r).toBeLessThan(50);
    // Where nothing shows through, a cut-out source leaves the texel cut out.
    expect((await gap(half(0xff0000, 0, true)))[3]).toBe(0);
  });

  it("bakes glass as itself, and the light the source has of its own, through the glass too, into its glow", async () => {
    const source = house().add(emitting());
    const baked = await bakeMesh(source, { renderer: bakeRenderer, low: new Mesh(new BoxGeometry(2, 2, 2)), textureSize: 128 });
    const { material } = baked;
    if (Array.isArray(material) || !isStandardNode(material)) throw new Error("expected a baked material");
    expect(material.emissiveMap).not.toBeNull();
    const eye: [number, number, number] = [0, 0.2, 4];
    const camera = new PerspectiveCamera(40, 1, 0.1, 100);
    camera.position.set(...eye);
    camera.lookAt(0, 0, 0);
    // In no light only the glowing wall shows, through the glass.
    const dark = (object: Object3D) => {
      const scene = new Scene().add(object);
      return draw(scene, camera).finally(() => scene.remove(object));
    };
    const light = await dark(baked);
    expect(difference(await dark(source), light)).toBeLessThan(4);
    expect(Math.max(...light.filter((_, i) => i % 4 === 0))).toBeGreaterThan(100);
    // Lit, the glass also shows its own colour and reflection over that light.
    expect(difference(await render(source, eye), await render(baked, eye))).toBeLessThan(8);
  });

  it("lights what shows through glass by the scene's indirect light alone", async () => {
    // A room behind the window: its back wall, facing it, near enough to fill it from every side a bake sees it from.
    const source = house().add(new Mesh(new PlaneGeometry(1.8, 1.8), new MeshStandardMaterial({ color: 0x8a8070 })).translateZ(0.7));
    const baked = await bakeMesh(source, { renderer: bakeRenderer, low: new Mesh(new BoxGeometry(2, 2, 2)), textureSize: 128 });
    const camera = new PerspectiveCamera(20, 1, 0.1, 100);
    camera.position.set(0, 0, 4);
    camera.lookAt(0, 0, 0);
    /** The window's pixels under `light`. */
    const pane = (object: Object3D, light: Object3D) => {
      const scene = new Scene().add(object, light);
      return draw(scene, camera).finally(() => scene.remove(object));
    };
    // Ambient light reaches the room behind the window as it does in the source.
    expect(difference(await pane(source, new AmbientLight(0xffffff, 2)), await pane(baked, new AmbientLight(0xffffff, 2)))).toBeLessThan(8);
    // The sun, straight in, lights the glass alone: the baked room adds nothing to the window then.
    const sun = () => {
      const light = new DirectionalLight(0xffffff, 2);
      light.position.set(0, 0, 1);
      return light;
    };
    const empty = await bakeMesh(house(), { renderer: bakeRenderer, low: new Mesh(new BoxGeometry(2, 2, 2)), textureSize: 128 });
    expect(difference(await pane(empty, sun()), await pane(baked, sun()))).toBeLessThan(2);
    expect(difference(await pane(empty, new AmbientLight(0xffffff, 2)), await pane(baked, new AmbientLight(0xffffff, 2)))).toBeGreaterThan(8);
  });

  it("bakes transmissive glass as dark as blended glass that lets as much through", async () => {
    const low = () => new Mesh(new BoxGeometry(2, 2, 2));
    const pane = async (glass: MeshStandardMaterial) => colors(await bakeMesh(house(glass), { renderer: bakeRenderer, low: low(), textureSize: 64 }));
    const clear = new MeshStandardMaterial({ color: 0xc8d8e0, roughness: 0.2, transparent: true, opacity: 0.25 });
    expect(await pane(new MeshPhysicalMaterial({ color: 0xc8d8e0, roughness: 0.2, transmission: 0.75 }))).toEqual(await pane(clear));
  });

  it("bakes an unlit surface, and glass that glows, as light of their own", async () => {
    const low = () => new Mesh(new BoxGeometry(2, 2, 2));
    const unlit = new Mesh(new BoxGeometry(2, 2, 2), new MeshBasicMaterial({ color: 0xc04020 }));
    const baked = await bakeMesh(unlit, { renderer: bakeRenderer, low: low(), textureSize: 64 });
    // Lit or not, it shows its colour, once.
    expect(difference(await render(unlit, [2, 1.5, 2.5]), await render(baked, [2, 1.5, 2.5]))).toBeLessThan(4);
    // Glass that glows, with nothing glowing behind it.
    const lantern = new MeshStandardMaterial({ color: 0xc8d8e0, transparent: true, opacity: 0.5, emissive: 0xffaa00 });
    const { material } = await bakeMesh(house(lantern), { renderer: bakeRenderer, low: low(), textureSize: 64 });
    expect(!Array.isArray(material) && isStandardNode(material) && material.emissiveMap !== null).toBe(true);
  });
});
