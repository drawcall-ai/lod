import { AmbientLight, DirectionalLight, IcosahedronGeometry, Mesh, MeshStandardMaterial, PerspectiveCamera, Scene } from "three/webgpu";
import { describe, expect, it, vi } from "vitest";
import { encodeMapsAsync } from "../../src/blocks/swap.js";
import { bakeImpostor } from "../../src/impostor/bake/index.js";
import { pack, unpack } from "../../src/codec/container.js";
import { decodeImpostorAsync, encodeImpostorAsync } from "../../src/impostor/codec.js";
import { texelPixels, type Impostor, type ImpostorMap } from "../../src/impostor/impostor.js";
import { ImpostorMesh } from "../../src/impostor/mesh/index.js";
import { GPU_TIMEOUT, bakeRenderer, render, renderer } from "../renderer.js";
import { must } from "../must.js";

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
  it("decodes the metadata as encoded and every map's levels as their WebP images, which encode again as they are", async () => {
    const source = make(["base", "normalDepth", "orm", "emissive"]);
    source.specular = [0.03, 0.06, 0.08, 1];
    const { layers: _, ...meta } = source;
    const file = await encodeImpostorAsync(source);
    const padded = new Uint8Array(file.length + 17);
    padded.set(file, 17);
    const decoded = await decodeImpostorAsync(padded.subarray(17));
    const { layers, ...decodedMeta } = decoded;
    expect(decodedMeta).toEqual(meta);
    expect(layers.map((layer) => ("webp" in layer ? layer.webp.length : 0))).toEqual([4, 4, 4, 4]);
    expect(await encodeImpostorAsync(decoded)).toEqual(file);
  });

  it("decodes without createImageBitmap, as Node does: its images decode only as they encode", async () => {
    const source = make(["base", "normalDepth", "orm"]);
    const file = await encodeImpostorAsync(source);
    vi.stubGlobal("createImageBitmap", undefined);
    try {
      expect(texelPixels(await decodeImpostorAsync(file))).toBe(texelPixels(source));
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

  it("fails to encode a map whose image does not decode, closing the images of it that did", { timeout: GPU_TIMEOUT }, async () => {
    const { header, files } = await unpack(await encodeImpostorAsync(make(["base", "normalDepth", "orm"])), (why) => {
      throw new Error(why);
    });
    // Its header stays: the file decodes, and the image does not.
    files[1] = must(files[1]).slice(0, 40);
    const mesh = new ImpostorMesh(await decodeImpostorAsync(await pack(header, files)));
    const close = vi.spyOn(ImageBitmap.prototype, "close");
    try {
      await expect(encodeMapsAsync(mesh, renderer)).rejects.toThrow(/a stored map's image does not decode/);
      // The other mips of the failed map; the other maps close theirs as they encode in their turns.
      expect(close).toHaveBeenCalledTimes(files.length / 3 - 1);
    } finally {
      close.mockRestore();
      mesh.dispose();
    }
  });

  it("lights a decoded impostor, encoded to blocks, as its bake", { timeout: GPU_TIMEOUT }, async () => {
    const source = new Mesh(new IcosahedronGeometry(1, 3), new MeshStandardMaterial({ color: 0xc08060, roughness: 0.4 }));
    const baked = await bakeImpostor(source, bakeRenderer, { frames: 8, resolution: 64 });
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
    const encoded = new ImpostorMesh(await decodeImpostorAsync(await encodeImpostorAsync(baked)));
    await encodeMapsAsync(encoded, renderer);
    const image = await draw(encoded);
    let sum = 0;
    let covered = 0;
    for (let i = 0; i < image.length; i += 4) {
      if (!image[i + 3] && !expected[i + 3]) continue;
      covered++;
      for (let c = 0; c < 3; c++) sum += Math.abs((image[i + c] ?? 0) - (expected[i + c] ?? 0));
    }
    expect(covered).toBeGreaterThan(200);
    // Blocks of WebP hold texels within a few levels; a wrong colour space or normal decode moves them by tens.
    expect(sum / covered / 3).toBeLessThan(3);
  });
});
