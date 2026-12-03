import {
  AmbientLight,
  BoxGeometry,
  BufferGeometry,
  DataTexture,
  DoubleSide,
  Float32BufferAttribute,
  InterleavedBuffer,
  InterleavedBufferAttribute,
  LinearFilter,
  LinearMipmapLinearFilter,
  Mesh,
  MeshStandardMaterial,
  MeshStandardNodeMaterial,
  PerspectiveCamera,
  PlaneGeometry,
  RepeatWrapping,
  Scene,
  SRGBColorSpace,
  Texture,
  type Material,
} from "three/webgpu";
import { color } from "three/tsl";
import { describe, expect, it } from "vitest";
import { disposeRecursive } from "../../src/dispose.js";
import { pack, unpack } from "../../src/codec/container.js";
import { decodeMeshAsync, encodeMeshAsync } from "../../src/codec/mesh.js";
import { decodeWebPs } from "../../src/codec/webp.js";
import { encodeMapsAsync } from "../../src/blocks/swap.js";
import { readMips } from "../../src/codec/readback.js";
import { sizeOf } from "../../src/textures.js";
import { finestMips } from "../../src/codec/density.js";
import { Foliage, foliage } from "../../src/foliage.js";
import { mipmaps } from "../../src/mips.js";
import { bakeMesh } from "../../src/baked/index.js";
import { InteriorMappingMaterial } from "../../src/baked/interior/material.js";
import { bakeRenderer, GPU_TIMEOUT, render, renderer } from "../renderer.js";
import { box } from "../box.js";
import { house, interior } from "../house.js";
import { must } from "../must.js";

/** A `size`² sRGB map of a colour gradient, its alpha 0 left of `cut` with its colour kept. */
function gradient(size: number, cut = 0): DataTexture {
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) data.set([(x * 255) / size, (y * 255) / size, 128, x < cut ? 0 : 255], (y * size + x) * 4);
  const map = new DataTexture(data, size, size);
  map.colorSpace = SRGBColorSpace;
  map.minFilter = LinearMipmapLinearFilter;
  map.magFilter = LinearFilter;
  map.generateMipmaps = true;
  map.needsUpdate = true;
  return map;
}

/** The peak signal-to-noise ratio (dB) of `pixels` against `reference`. */
function psnr(pixels: ArrayLike<number>, reference: ArrayLike<number>): number {
  let squared = 0;
  for (let i = 0; i < pixels.length; i++) squared += ((pixels[i] ?? 0) - (reference[i] ?? 0)) ** 2;
  return 10 * Math.log10((255 ** 2 * pixels.length) / squared);
}

/** Map `index` of the mesh file `bytes` as a texture of the images it stores, sampled as `like` is. */
async function storedImages(bytes: Uint8Array, like: Texture, index = 0): Promise<Texture> {
  const { header, files } = await unpack(bytes, (why) => {
    throw new Error(why);
  });
  const maps: unknown = Reflect.get(Object(header), "map");
  const images: unknown = Array.isArray(maps) ? Reflect.get(Object(maps[index]), "images") : undefined;
  if (!Array.isArray(images)) throw new Error(`no map ${index}`);
  const mips = await decodeWebPs(images.map((i: unknown) => must(files[Number(i)])));
  const texture = new Texture(mips[0]);
  Reflect.set(texture, "mipmaps", mips);
  texture.generateMipmaps = false;
  texture.flipY = false;
  texture.colorSpace = like.colorSpace;
  texture.needsUpdate = true;
  return texture;
}

const decodedMesh = async (bytes: Uint8Array): Promise<Mesh> => {
  const decoded = await decodeMeshAsync(bytes);
  if (!(decoded instanceof Mesh)) throw new Error("expected a decoded mesh");
  return decoded;
};

const standard = (material: Material | Material[]): MeshStandardMaterial => {
  if (!(material instanceof MeshStandardMaterial)) throw new Error("expected a standard material");
  return material;
};

describe("mesh codec", () => {
  it("preserves a Scene root and placement when decoding a subarray", async () => {
    const source = new Scene().add(new Mesh(new BoxGeometry(2, 3, 4), new MeshStandardMaterial()), new Mesh(new BoxGeometry(), new MeshStandardMaterial()));
    source.position.set(5, 6, 7);
    const encoded = await encodeMeshAsync(source, { renderer: bakeRenderer });
    const storage = new Uint8Array(encoded.byteLength + 19).fill(255);
    const bytes = storage.subarray(7, 7 + encoded.byteLength);
    bytes.set(encoded);
    const restored = await decodeMeshAsync(bytes);
    expect(restored).toBeInstanceOf(Scene);
    expect(restored.position.toArray()).toEqual([5, 6, 7]);
    const mesh = must(restored.children[0]);
    if (!(mesh instanceof Mesh)) throw new Error("expected a decoded mesh");
    expect(mesh.geometry.boundingBox?.min.toArray()).toEqual([-1, -1.5, -2]);
    expect(mesh.geometry.boundingBox?.max.toArray()).toEqual([1, 1.5, 2]);
    disposeRecursive(restored);
    disposeRecursive(source);
  });

  it("stores each material's values and class, and its maps from the finest mip level maxPixels shows", async () => {
    const map = gradient(64);
    map.wrapS = RepeatWrapping;
    map.anisotropy = 4;
    const material = new MeshStandardMaterial({ name: "painted", color: 0x336699, roughness: 0.3, metalness: 0.2, emissive: 0x110000, alphaTest: 0.4 });
    material.setValues({ map, side: DoubleSide, transparent: true, opacity: 0.8, vertexColors: false });
    material.normalScale.set(0.5, -1);
    material.userData.surface = { texture: "brick" };
    // A unit square: 64 texels over a diagonal of √2, so 16 √2 pixels show 16 texels a side, mip level 2.
    const plane = new Mesh(new PlaneGeometry(1, 1), material);
    for (const [maxPixels, size] of [
      [16 * Math.SQRT2, 16],
      [Infinity, 64],
    ] as const) {
      const file = await encodeMeshAsync(plane, { renderer: bakeRenderer, maxPixels });
      const decoded = await decodedMesh(file);
      const restored = standard(decoded.material);
      expect(restored).not.toBe(material);
      expect(Object.getPrototypeOf(restored)).toBe(MeshStandardMaterial.prototype);
      const values = (m: MeshStandardMaterial) => [
        m.name,
        m.color.getHex(),
        m.roughness,
        m.metalness,
        m.emissive.getHex(),
        m.alphaTest,
        m.side,
        m.transparent,
        m.opacity,
        m.normalScale.toArray(),
        m.userData,
      ];
      expect(values(restored)).toEqual(values(material));
      const stored = must(restored.map);
      expect([sizeOf(stored).width, stored.wrapS, stored.anisotropy, stored.colorSpace]).toEqual([size, RepeatWrapping, 4, SRGBColorSpace]);
      // Within WebP's loss of the level the GPU would sample there.
      const level = Math.log2(64 / size);
      const images = await storedImages(file, stored);
      const [read] = await readMips(images, 0, bakeRenderer);
      images.dispose();
      const [expected] = mipmaps({ data: Uint8ClampedArray.from(map.image.data ?? []), width: 64, height: 64 }, true).slice(level);
      expect(psnr(must(read).data, must(expected).data)).toBeGreaterThan(35);
      disposeRecursive(decoded);
    }
    disposeRecursive(plane);
  });

  it("keeps a cut-out's alpha exactly and the colour under it", async () => {
    const map = gradient(16, 8);
    const plane = new Mesh(new PlaneGeometry(1, 1), new MeshStandardMaterial({ map, alphaTest: 0.5 }));
    const file = await encodeMeshAsync(plane, { renderer: bakeRenderer });
    const decoded = await decodedMesh(file);
    const images = await storedImages(file, must(standard(decoded.material).map));
    const [read] = await readMips(images, 0, bakeRenderer);
    images.dispose();
    const pixels = must(read).data;
    const original = must(map.image.data);
    for (let i = 3; i < pixels.length; i += 4) expect(pixels[i]).toBe(original[i]);
    const colours = (data: ArrayLike<number>) => Array.from(data).filter((_, i) => i % 4 !== 3);
    expect(psnr(colours(pixels), colours(original))).toBeGreaterThan(35);
    disposeRecursive(decoded);
    disposeRecursive(plane);
  });

  it("refuses a material it cannot store faithfully, saying why", async () => {
    class Custom extends MeshStandardMaterial {}
    const nodes = new MeshStandardNodeMaterial();
    nodes.colorNode = color(0xff0000);
    for (const [material, reason] of [
      [new Custom(), /class of its own/],
      [nodes, /node colorNode.*dropNodes/],
      [Object.assign(new MeshStandardMaterial(), { tint: 1 }), /tint, which its class does not have/],
    ] as const)
      await expect(encodeMeshAsync(new Mesh(new BoxGeometry(), material), { renderer: bakeRenderer })).rejects.toThrow(reason);
  });

  it("stores foliage as its values, and node materials without their nodes when asked to", async () => {
    // Foliage makes its nodes again.
    const leaf = foliage(new Foliage().copy(new MeshStandardMaterial({ map: gradient(4), alphaTest: 0.5 })), { translucency: 0.4 });
    const leaves = await decodedMesh(await encodeMeshAsync(new Mesh(new PlaneGeometry(), leaf), { renderer: bakeRenderer }));
    if (!(leaves.material instanceof Foliage)) throw new Error("expected foliage");
    expect([leaves.material.translucency, leaves.material.tint.getHex(), leaves.material.opacityNode === null]).toEqual([0.4, leaf.tint.getHex(), false]);
    disposeRecursive(leaves);
    // The app adds the nodes back.
    const nodes = new MeshStandardNodeMaterial({ roughness: 0.25 });
    nodes.colorNode = color(0xff0000);
    const plain = await decodedMesh(await encodeMeshAsync(new Mesh(new BoxGeometry(), nodes), { renderer: bakeRenderer, dropNodes: true }));
    if (!(plain.material instanceof MeshStandardNodeMaterial)) throw new Error("expected a node material");
    expect([plain.material.colorNode, plain.material.roughness]).toEqual([null, 0.25]);
    disposeRecursive(plain);
  });

  it("sizes a map to the next finer mip where only that one has whole 4-texel blocks", () => {
    // A unit square 6 √2 pixels tall shows 6 texels a side: mip 2 of 24 and mip 3 of 56. 24's mip 1 is whole blocks,
    // 56's mip 2 is not, so it keeps mip 3.
    const levels = [24, 56].map((size) => {
      const map = new DataTexture(new Uint8Array(size * size * 4), size, size);
      return must(finestMips(new Mesh(new PlaneGeometry(1, 1), new MeshStandardMaterial({ map })), 6 * Math.SQRT2).get(map));
    });
    expect(levels).toEqual([1, 3]);
  });

  it("restores interleaved and custom attributes and geometry data", async () => {
    const buffer = new InterleavedBuffer(new Float32Array([1, 2, 3, 7, 4, 5, 6, 8, 7, 8, 9, 9]), 4);
    const geometry = new BufferGeometry();
    geometry.setAttribute("position", new InterleavedBufferAttribute(buffer, 3, 0));
    geometry.setAttribute("cityShadowPart", new InterleavedBufferAttribute(buffer, 1, 3));
    geometry.setIndex([0, 1, 2]);
    geometry.userData.diameters = [2, 5];
    const restored = await decodedMesh(await encodeMeshAsync(new Mesh(geometry, new MeshStandardNodeMaterial()), { renderer: bakeRenderer }));
    expect(restored.material).toBeInstanceOf(MeshStandardNodeMaterial);
    const attribute = restored.geometry.getAttribute("cityShadowPart");
    expect(Array.from({ length: attribute.count }, (_, index) => attribute.getX(index))).toEqual([7, 8, 9]);
    expect(restored.geometry.userData.diameters).toEqual([2, 5]);
    expect(restored.geometry.boundingBox?.min.toArray()).toEqual([1, 2, 3]);
    disposeRecursive(restored);
    geometry.dispose();
  });

  it("stores a mesh simplified to no vertices, which has no bounds", async () => {
    const empty = new BufferGeometry().setAttribute("position", new Float32BufferAttribute([], 3)).setIndex([]);
    const restored = await decodedMesh(await encodeMeshAsync(new Mesh(empty, new MeshStandardMaterial()), { renderer: bakeRenderer }));
    expect(restored.geometry.getAttribute("position").count).toBe(0);
    disposeRecursive(restored);
  });

  it("decodes floats within 2^-17 of their magnitude and indices exactly, and rejects a corrupt file", async () => {
    const geometry = new BoxGeometry(1.2345678, 2, 3, 4, 4, 4);
    const source = new Mesh(geometry, new MeshStandardMaterial());
    const bytes = await encodeMeshAsync(source, { renderer: bakeRenderer });
    const restored = await decodedMesh(bytes);
    const before = geometry.getAttribute("position").array;
    const after = restored.geometry.getAttribute("position").array;
    expect(after.length).toBe(before.length);
    for (let i = 0; i < before.length; i++) expect(Math.abs((after[i] ?? 0) - (before[i] ?? 0))).toBeLessThanOrEqual(Math.abs(before[i] ?? 0) * 2 ** -17);
    // The index codec may rotate a triangle's corners, preserving its winding.
    const triangles = (index: ArrayLike<number>) =>
      Array.from({ length: index.length / 3 }, (_, t) => {
        const corners = [index[3 * t] ?? 0, index[3 * t + 1] ?? 0, index[3 * t + 2] ?? 0];
        const first = corners.indexOf(Math.min(...corners));
        return [0, 1, 2].map((k) => corners[(first + k) % 3]).join();
      });
    expect(triangles(restored.geometry.index?.array ?? [])).toEqual(triangles(geometry.index?.array ?? []));
    const corrupt = bytes.slice();
    corrupt[bytes.length >> 1] = (corrupt[bytes.length >> 1] ?? 0) ^ 0x10;
    await expect(decodeMeshAsync(corrupt)).rejects.toThrow(/Invalid mesh file/);
    disposeRecursive(restored);
    disposeRecursive(source);
  });

  it("stores a decoded mesh's maps again as their WebP images, and refuses to bake them before they are encoded", async () => {
    const plane = new Mesh(new PlaneGeometry(1, 1), new MeshStandardMaterial({ map: gradient(16) }));
    const file = await encodeMeshAsync(plane, { renderer: bakeRenderer });
    const decoded = await decodedMesh(file);
    const images = async (bytes: Uint8Array) => {
      const { header, files } = await unpack(bytes, (why) => {
        throw new Error(why);
      });
      const [map] = Reflect.get(Object(header), "map");
      return Reflect.get(map, "images").map((index: number) => files[index]);
    };
    expect(await images(await encodeMeshAsync(decoded, { renderer: bakeRenderer }))).toEqual(await images(file));
    await expect(bakeMesh(decoded, { renderer: bakeRenderer, low: decoded, textureSize: 16 })).rejects.toThrow(/a stored map without texels until encoded/);
    disposeRecursive(decoded);
    disposeRecursive(plane);
  });

  it("rejects a map whose mips do not halve", async () => {
    const plane = new Mesh(new PlaneGeometry(1, 1), new MeshStandardMaterial({ map: gradient(64) }));
    const { header, files } = await unpack(await encodeMeshAsync(plane, { renderer: bakeRenderer }), (why) => {
      throw new Error(why);
    });
    const [map] = Reflect.get(Object(header), "map");
    Reflect.get(map, "images").reverse();
    await expect(decodeMeshAsync(await pack(header, files))).rejects.toThrow(/Invalid mesh file \(invalid mip chain\)/);
    disposeRecursive(plane);
  });

  it(
    "renders decoded interior and cut-out bakes as baked",
    async () => {
      const rooms = interior();
      const building = await bakeMesh(house().add(rooms), { low: box(), textureSize: 32, interior: rooms, renderer: bakeRenderer });
      const plane = new Mesh(new PlaneGeometry(2, 2), new MeshStandardMaterial({ map: gradient(32, 12), alphaTest: 0.5, side: DoubleSide }));
      const cutout = await bakeMesh(plane, { renderer: bakeRenderer, low: plane, textureSize: 32 });
      const camera = new PerspectiveCamera(35, 1, 0.1, 50);
      camera.position.set(2, 0.5, 5);
      camera.lookAt(0, 0, 0);
      const scene = new Scene().add(new AmbientLight(0xffffff, 2));
      const drawn = async (object: Mesh) => {
        scene.add(object);
        const pixels = await render(scene, camera);
        scene.remove(object);
        return pixels;
      };
      for (const original of [building, cutout]) {
        const restored = await decodedMesh(await encodeMeshAsync(original, { renderer: bakeRenderer }));
        await encodeMapsAsync(restored, renderer);
        expect(restored.material instanceof InteriorMappingMaterial).toBe(original.material instanceof InteriorMappingMaterial);
        const before = await drawn(original);
        expect(psnr(await drawn(restored), before)).toBeGreaterThan(35);
        disposeRecursive(original);
        disposeRecursive(restored);
      }
    },
    GPU_TIMEOUT,
  );
});
