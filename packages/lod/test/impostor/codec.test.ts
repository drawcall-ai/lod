import { AmbientLight, DirectionalLight, IcosahedronGeometry, Mesh, MeshStandardMaterial, PerspectiveCamera, RGBAFormat, Scene } from "three/webgpu";
import { KHR_SUPERCOMPRESSION_ZLIB, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, VK_FORMAT_BC7_UNORM_BLOCK, read } from "ktx-parse";
import { describe, expect, it } from "vitest";
import { BLOCK_FORMATS, adapterFormat, threeFormat } from "../../src/blocks/index.js";
import { bakeImpostor } from "../../src/impostor/bake/index.js";
import { readKtx2, writeKtx2 } from "../../src/codec/ktx2.js";
import { impostorFile, readImpostorFile } from "../../src/impostor/codec.js";
import type { Impostor, ImpostorMap } from "../../src/impostor/impostor.js";
import { ImpostorMesh } from "../../src/impostor/mesh/index.js";
import { GPU_TIMEOUT, bakeRenderer, render } from "../renderer.js";

const decode = async (bytes: Uint8Array) =>
  readImpostorFile(
    await readKtx2(bytes, (why) => {
      throw new Error(`Invalid impostor file: ${why}`);
    }),
  );

/** An atlas of smooth gradients, as baked maps are, `size` square with `frames` per side. */
function make(maps: ImpostorMap[], size = 64, frames = 8): Impostor {
  const level = (width: number, i: number) => {
    const data = new Uint8Array(width * width * 4);
    for (let y = 0; y < width; y++)
      for (let x = 0; x < width; x++) data.set([(x * 255) / width, (y * 255) / width, i * 60, 255 - (x * 128) / width], (y * width + x) * 4);
    return data;
  };
  return {
    layout: "hemi",
    frames,
    size,
    box: [-1, 0, -0.5, 1, 2.25, 0.5],
    halfSize: 1.6,
    maps,
    layers: maps.map((_, i) => ({ format: RGBAFormat, mipmaps: Array.from({ length: Math.log2(size / frames) + 1 }, (_, m) => level(size >> m, i)) })),
  };
}

describe("impostor codec", () => {
  it("writes a KTX2 array texture with a layer per map and the format's blocks", async () => {
    for (const format of BLOCK_FORMATS) {
      const file = read(await writeKtx2(await impostorFile(make(["base", "normalDepth", "orm"]), bakeRenderer, format)));
      expect(file.vkFormat).toBe(format === "bc7" ? VK_FORMAT_BC7_UNORM_BLOCK : VK_FORMAT_ASTC_4x4_UNORM_BLOCK);
      expect([file.pixelWidth, file.pixelHeight, file.layerCount, file.levelCount]).toEqual([64, 64, 3, 4]);
      expect(file.supercompressionScheme).toBe(KHR_SUPERCOMPRESSION_ZLIB);
      expect(file.levels.map((level) => level.uncompressedByteLength)).toEqual([4096, 1024, 256, 64].map((bytes) => bytes * 3));
    }
  });

  it("decodes the metadata as encoded and every map's levels as the blocks of the format it was encoded in", async () => {
    const source = make(["base", "normalDepth", "orm", "emissive"]);
    source.specular = [0.03, 0.06, 0.08, 1];
    const { layers: _, ...meta } = source;
    for (const format of BLOCK_FORMATS) {
      const file = await writeKtx2(await impostorFile(source, bakeRenderer, format));
      const padded = new Uint8Array(file.length + 17);
      padded.set(file, 17);
      const decoded = await decode(padded.subarray(17));
      const { layers, ...decodedMeta } = decoded;
      expect(decodedMeta).toEqual(meta);
      expect(layers.map((layer) => [layer.format, layer.mipmaps.length])).toEqual(Array(4).fill([threeFormat(format), 4]));
      // A decoded impostor holds blocks, which only a bake's texels encode from.
      await expect(impostorFile(decoded, bakeRenderer, format)).rejects.toThrow(/encode a baked impostor/);
    }
  });

  it("rejects corrupt and truncated files", async () => {
    const file = await writeKtx2(await impostorFile(make(["base", "normalDepth", "orm"]), bakeRenderer, "bc7"));
    const flipped = file.slice();
    flipped[file.length >> 1] = (flipped[file.length >> 1] ?? 0) ^ 0x10;
    await expect(decode(flipped)).rejects.toThrow(/Invalid impostor file: corrupt/);
    await expect(decode(file.subarray(0, file.length - 9))).rejects.toThrow(/Invalid impostor file: corrupt/);
    await expect(decode(new Uint8Array(64))).rejects.toThrow(/Invalid impostor file/);
  });

  it("lights a decoded impostor as its bake, compressed normals included", { timeout: GPU_TIMEOUT }, async () => {
    const source = new Mesh(new IcosahedronGeometry(1, 3), new MeshStandardMaterial({ color: 0xc08060, roughness: 0.4 }));
    const baked = await bakeImpostor(source, bakeRenderer, { frames: 8, resolution: 64 });
    const decoded = await decode(await writeKtx2(await impostorFile(baked, bakeRenderer, await adapterFormat())));
    const camera = new PerspectiveCamera(35, 1, 0.1, 50);
    camera.position.set(2, 1.5, 4);
    camera.lookAt(0, 0, 0);
    const light = new DirectionalLight(0xffffff, 3);
    light.position.set(-3, 2, 1);
    const scene = new Scene().add(light, new AmbientLight(0xffffff, 0.3));
    const images = [];
    for (const impostor of [baked, decoded]) {
      const mesh = new ImpostorMesh(impostor);
      scene.add(mesh);
      images.push(await render(scene, camera));
      scene.remove(mesh);
      mesh.dispose();
    }
    const [a, b] = images;
    if (!a || !b) throw new Error("missing renders");
    let sum = 0;
    let covered = 0;
    for (let i = 0; i < a.length; i += 4) {
      if (!a[i + 3] && !b[i + 3]) continue;
      covered++;
      for (let c = 0; c < 3; c++) sum += Math.abs((a[i + c] ?? 0) - (b[i + c] ?? 0));
    }
    expect(covered).toBeGreaterThan(200);
    // Blocks hold texels within a few levels; a wrong colour space or normal decode moves them by tens.
    expect(sum / covered / 3).toBeLessThan(3);
  });
});
