import {
  AmbientLight,
  CompressedTexture,
  DataTexture,
  Mesh,
  MeshBasicNodeMaterial,
  PerspectiveCamera,
  PlaneGeometry,
  Scene,
  SRGBColorSpace,
  Texture,
} from "three/webgpu";
import { texture } from "three/tsl";
import { expect, it } from "vitest";
import { encodeMapsAsync } from "../../src/blocks/swap.js";
import { decodeMeshAsync, encodeMeshAsync } from "../../src/codec/mesh.js";
import { disposeRecursive } from "../../src/dispose.js";
import { bakeRenderer, GPU_TIMEOUT, render, renderer } from "../renderer.js";
import { must } from "../must.js";

/** A plane drawing `map`. */
const plane = (map: Texture) => new Mesh(new PlaneGeometry(2, 2), new MeshBasicNodeMaterial({ map }));

/** `plane(map)` stored and decoded. */
async function decoded(map: Texture): Promise<{ mesh: Mesh; material: MeshBasicNodeMaterial }> {
  const mesh = await decodeMeshAsync(await encodeMeshAsync(plane(map), { renderer: bakeRenderer }));
  if (!(mesh instanceof Mesh) || !(mesh.material instanceof MeshBasicNodeMaterial)) throw new Error("expected a decoded plane");
  return { mesh, material: mesh.material };
}

it(
  "replaces decoded maps with blocks on the renderer that draws them, in material slots and nodes alike",
  async () => {
    const data = Uint8Array.from({ length: 32 * 32 * 4 }, (_, i) => [((i >> 2) % 32) * 8, (i >> 7) * 8, 128, 255][i % 4] ?? 0);
    const map = new DataTexture(data, 32, 32);
    map.colorSpace = SRGBColorSpace;
    map.needsUpdate = true;
    const camera = new PerspectiveCamera(40, 1, 0.1, 10);
    camera.position.z = 3;
    const source = plane(map);
    const before = await render(new Scene().add(new AmbientLight(), source), camera);
    const { mesh, material } = await decoded(map);
    // Its colour node samples the map too.
    const node = texture(must(material.map));
    material.colorNode = node;
    const scene = new Scene().add(new AmbientLight(), mesh);
    await encodeMapsAsync(mesh, renderer);
    expect([material.map, node.value].map((value) => value instanceof CompressedTexture)).toEqual([true, true]);
    const after = await render(scene, camera);
    let squared = 0;
    for (let i = 0; i < after.length; i++) squared += ((after[i] ?? 0) - (before[i] ?? 0)) ** 2;
    expect(10 * Math.log10((255 ** 2 * after.length) / squared)).toBeGreaterThan(30);
    // The blocks dropped their bytes once uploaded: another renderer cannot draw them.
    await expect(encodeMapsAsync(mesh, bakeRenderer)).rejects.toThrow(/each renderer needs levels of its own/);
    disposeRecursive(mesh);
    disposeRecursive(source);
  },
  GPU_TIMEOUT,
);

it("draws a map whose sides are not whole blocks as its images", async () => {
  const { mesh, material } = await decoded(new Texture(await createImageBitmap(new ImageData(6, 6))));
  await encodeMapsAsync(mesh, renderer);
  expect([material.map instanceof CompressedTexture, material.map?.image instanceof ImageBitmap]).toEqual([false, true]);
  disposeRecursive(mesh);
});
