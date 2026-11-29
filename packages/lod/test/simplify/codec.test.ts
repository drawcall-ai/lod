import {
  CompressedTexture,
  DataTexture,
  LinearFilter,
  LinearMipmapLinearFilter,
  Mesh,
  MeshBasicMaterial,
  OrthographicCamera,
  PlaneGeometry,
  RepeatWrapping,
  Scene,
  SRGBColorSpace,
} from "three/webgpu";
import { expect, it } from "vitest";
import { adapterFormat } from "../../src/blocks/index.js";
import { disposeRecursive } from "../../src/dispose.js";
import { decodeSimplifiedAsync, encodeSimplifiedAsync } from "../../src/simplify/codec.js";
import { bakeRenderer, GPU_TIMEOUT, render } from "../renderer.js";

/** The peak signal-to-noise ratio (dB) of `pixels` against `reference`. */
function psnr(pixels: Uint8Array, reference: Uint8Array): number {
  const squared = pixels.reduce((sum, value, i) => sum + (value - (reference[i] ?? 0)) ** 2, 0);
  return 10 * Math.log10((255 ** 2 * pixels.length) / squared);
}

it("draws with copies of the source's materials holding its maps as blocks, sampled as the source samples them", { timeout: GPU_TIMEOUT }, async () => {
  // Red across, green up: any flip or colour-space change shows. Wider than tall, so it is resampled to a square.
  const [width, height] = [32, 16];
  const data = Uint8Array.from({ length: width * height * 4 }, (_, i) => {
    const [x, y, channel] = [(i >> 2) % width, Math.floor(i / 4 / width), i % 4];
    return [(x * 255) / (width - 1), (y * 255) / (height - 1), 64, 255][channel] ?? 0;
  });
  const map = new DataTexture(data, width, height);
  map.colorSpace = SRGBColorSpace;
  map.minFilter = LinearMipmapLinearFilter;
  map.magFilter = LinearFilter;
  map.generateMipmaps = true;
  map.wrapS = RepeatWrapping;
  map.repeat.set(2, 1);
  map.needsUpdate = true;
  const material = new MeshBasicMaterial({ map });
  const source = new Mesh(new PlaneGeometry(2, 2), material);

  const level = await decodeSimplifiedAsync(await encodeSimplifiedAsync(source, [material], bakeRenderer, await adapterFormat()), [material]);
  if (!(level instanceof Mesh) || !(level.material instanceof MeshBasicMaterial)) throw new Error("expected a mesh with a basic material");
  expect(level.material).not.toBe(material);
  expect(material.map).toBe(map);
  const stored = level.material.map;
  if (!(stored instanceof CompressedTexture)) throw new Error("expected blocks");
  expect([stored.image.width, stored.image.height, stored.wrapS, stored.repeat.x]).toEqual([32, 32, RepeatWrapping, 2]);

  const camera = new OrthographicCamera(-1, 1, 1, -1, 0.1, 10);
  camera.position.z = 1;
  const before = await render(new Scene().add(source), camera);
  const after = await render(new Scene().add(level), camera);
  // Blocks are lossy, and the rows are resampled: within a few levels per channel.
  expect(psnr(after, before)).toBeGreaterThan(40);
  disposeRecursive(level);
  disposeRecursive(source);
});
