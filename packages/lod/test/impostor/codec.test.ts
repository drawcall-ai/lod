import { AmbientLight, CompressedTexture, DirectionalLight, IcosahedronGeometry, Mesh, MeshStandardMaterial, PerspectiveCamera, Scene } from "three/webgpu";
import { describe, expect, it, vi } from "vitest";
import { encodeMaps } from "../../src/blocks/swap.js";
import { bakeImpostor } from "../../src/impostor/bake/index.js";
import { pack, unpack } from "../../src/codec/container.js";
import { decodeImpostorAsync, encodeImpostorAsync, storedTexelPixels } from "../../src/impostor/codec.js";
import { texelPixels, type Impostor, type ImpostorMap } from "../../src/impostor/impostor.js";
import { ImpostorMesh } from "../../src/impostor/mesh/index.js";
import { GPU_TIMEOUT, bakeRenderer, render, renderer } from "../renderer.js";

/** An atlas of smooth gradients, as baked maps are, `size` square with `frames` per side. */
function make(maps: ImpostorMap[], size = 64, frames = 8): Impostor {
  const level = (width: number, i: number) => {
    const data = new Uint8Array(width * width * 4);
    for (let y = 0; y < width; y++)
      for (let x = 0; x < width; x++) data.set([(x * 255) / width, (y * 255) / width, i * 60, 255 - (x * 128) / width], (y * width + x) * 4);
    return data;
  };
  return {
    version: 5,
    layout: "hemi",
    frames,
    size,
    box: [-1, 0, -0.5, 1, 2.25, 0.5],
    halfSize: 1.6,
    maps,
    layers: maps.map((_, i) => Array.from({ length: Math.log2(size / frames) + 1 }, (_, m) => level(size >> m, i))),
  };
}

describe("impostor codec", () => {
  it("decodes the metadata as encoded and every map's levels as images", async () => {
    const source = make(["base", "normalDepth", "orm", "emissive"]);
    source.specular = [0.03, 0.06, 0.08, 1];
    const { layers: _, ...meta } = source;
    const file = await encodeImpostorAsync(source);
    const padded = new Uint8Array(file.length + 17);
    padded.set(file, 17);
    const decoded = await decodeImpostorAsync(padded.subarray(17));
    const { layers, ...decodedMeta } = decoded;
    expect(decodedMeta).toEqual(meta);
    expect(layers.map((layer) => layer.map((level) => level instanceof ImageBitmap && level.width))).toEqual(Array(4).fill([64, 32, 16, 8]));
    // A decoded impostor holds images, which only a bake's texels encode from.
    await expect(encodeImpostorAsync(decoded)).rejects.toThrow(/encode a baked impostor/);
  });

  it("reads the texel size without decoding the maps, as Node does without createImageBitmap", async () => {
    const source = make(["base", "normalDepth", "orm"]);
    const file = await encodeImpostorAsync(source);
    vi.stubGlobal("createImageBitmap", undefined);
    try {
      expect(await storedTexelPixels(file)).toBe(texelPixels(source));
      await expect(decodeImpostorAsync(file)).rejects.toThrow(/needs createImageBitmap/);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("rejects corrupt and truncated files", async () => {
    const file = await encodeImpostorAsync(make(["base", "normalDepth", "orm"]));
    const flipped = file.slice();
    flipped[file.length >> 1] = (flipped[file.length >> 1] ?? 0) ^ 0x10;
    await expect(decodeImpostorAsync(flipped)).rejects.toThrow(/Invalid impostor file: corrupt/);
    await expect(decodeImpostorAsync(file.subarray(0, file.length - 9))).rejects.toThrow(/Invalid impostor file: corrupt/);
    await expect(decodeImpostorAsync(new Uint8Array(64))).rejects.toThrow(/Invalid impostor file/);
    const { layers: _, ...meta } = make(["base", "normalDepth", "orm"]);
    await expect(decodeImpostorAsync(await pack({ ...meta, version: 4 }, []))).rejects.toThrow(/unsupported version 4; bake it again/);
  });

  it("closes the images it decoded when another fails to decode", async () => {
    const { header, files } = await unpack(await encodeImpostorAsync(make(["base", "normalDepth", "orm"])), (why) => {
      throw new Error(why);
    });
    files[1] = new Uint8Array(16);
    const close = vi.spyOn(ImageBitmap.prototype, "close");
    try {
      await expect(decodeImpostorAsync(await pack(header, files))).rejects.toThrow(/Invalid impostor file: an image does not decode/);
      expect(close).toHaveBeenCalledTimes(files.length - 1);
    } finally {
      close.mockRestore();
    }
  });

  it("closes a decoded impostor's images as encodeMaps encodes them, so only clones of that mesh draw on", { timeout: GPU_TIMEOUT }, async () => {
    const decoded = await decodeImpostorAsync(await encodeImpostorAsync(make(["base", "normalDepth", "orm"])));
    const mesh = new ImpostorMesh(decoded);
    const other = new ImpostorMesh(decoded);
    await encodeMaps(mesh, renderer);
    await expect(encodeMaps(other, renderer)).rejects.toThrow(/no open image bitmaps/);
    other.dispose();
    expect(mesh.material.textures.every((texture) => texture instanceof CompressedTexture)).toBe(true);
    expect(decoded.layers.flat().every((image) => image instanceof ImageBitmap && image.width === 0)).toBe(true);
    expect(() => new ImpostorMesh(decoded)).toThrow(/must be an open 64² ImageBitmap/);
    // A Lod draws a level's copies as clones, which share its material and so need no images.
    const clone = mesh.clone();
    expect(clone.material).toBe(mesh.material);
    clone.dispose();
    mesh.dispose();
  });

  it("lights a decoded impostor as its bake, drawn as images and encoded to blocks alike", { timeout: GPU_TIMEOUT }, async () => {
    const source = new Mesh(new IcosahedronGeometry(1, 3), new MeshStandardMaterial({ color: 0xc08060, roughness: 0.4 }));
    const baked = await bakeImpostor(source, bakeRenderer, { frames: 8, resolution: 64 });
    const file = await encodeImpostorAsync(baked);
    const camera = new PerspectiveCamera(35, 1, 0.1, 50);
    camera.position.set(2, 1.5, 4);
    camera.lookAt(0, 0, 0);
    const light = new DirectionalLight(0xffffff, 3);
    light.position.set(-3, 2, 1);
    const scene = new Scene().add(light, new AmbientLight(0xffffff, 0.3));
    const draw = async (mesh: ImpostorMesh) => {
      scene.add(mesh);
      try {
        return await render(scene, camera);
      } finally {
        scene.remove(mesh);
        mesh.dispose();
      }
    };
    const expected = await draw(new ImpostorMesh(baked));
    const asImages = await draw(new ImpostorMesh(await decodeImpostorAsync(file)));
    const encoded = new ImpostorMesh(await decodeImpostorAsync(file));
    await encodeMaps(encoded, renderer);
    const asBlocks = await draw(encoded);
    for (const image of [asImages, asBlocks]) {
      let sum = 0;
      let covered = 0;
      for (let i = 0; i < image.length; i += 4) {
        if (!image[i + 3] && !expected[i + 3]) continue;
        covered++;
        for (let c = 0; c < 3; c++) sum += Math.abs((image[i + c] ?? 0) - (expected[i + c] ?? 0));
      }
      expect(covered).toBeGreaterThan(200);
      // WebP, and blocks of it, hold texels within a few levels; a wrong colour space or normal decode moves them by tens.
      expect(sum / covered / 3).toBeLessThan(3);
    }
  });
});
