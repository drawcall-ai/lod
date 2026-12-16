import { validateBytes } from "gltf-validator";
import { AmbientLight, CompressedTexture, DoubleSide, Mesh, MeshStandardMaterial, PerspectiveCamera, PlaneGeometry, Scene } from "three/webgpu";
import { expect, it } from "vitest";
import { encodeMaps } from "../../src/blocks/swap.js";
import { decodeBakedAsync, encodeBakedAsync } from "../../src/baked/codec.js";
import { bakeMesh } from "../../src/baked/index.js";
import { disposeRecursive } from "../../src/dispose.js";
import { bakeRenderer, GPU_TIMEOUT, render, renderer } from "../renderer.js";
import { box } from "../box.js";
import { house } from "../house.js";
import { gradient, psnr } from "../images.js";

it(
  "stores glowing, glazed and cut-out bakes as GLBs the Khronos validator passes, drawn as baked, and as blocks once encoded",
  async () => {
    const wall = new Mesh(new PlaneGeometry(1.8, 1.8), new MeshStandardMaterial({ color: 0x8a8070, emissive: 0x802000 })).translateZ(0.7);
    const plane = new Mesh(new PlaneGeometry(2, 2), new MeshStandardMaterial({ map: gradient(32, 12), alphaTest: 0.5, side: DoubleSide }));
    const bakes = [
      await bakeMesh(house().add(wall), { low: box(), textureSize: 128, renderer: bakeRenderer }),
      await bakeMesh(plane, { renderer: bakeRenderer, low: plane, textureSize: 32 }),
    ];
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
    for (const original of bakes) {
      const bytes = await encodeBakedAsync(original, { renderer: bakeRenderer });
      // Viewers make the normal map's tangents, as three does: on a baked shell's flat triangles, the frame its UVs give.
      const issues = (await validateBytes(bytes)).issues.messages.filter(({ severity }) => severity <= 1).map(({ code }) => code);
      expect(issues).toEqual(["MESH_PRIMITIVE_GENERATED_TANGENT_SPACE"]);
      const restored = await decodeBakedAsync(bytes);
      expect([restored.position, restored.castShadow, restored.receiveShadow]).toEqual([original.position, original.castShadow, original.receiveShadow]);
      const before = await drawn(original);
      expect(psnr(await drawn(restored), before)).toBeGreaterThan(35);
      await encodeMaps(restored, renderer);
      expect(restored.material).toHaveProperty("map", expect.any(CompressedTexture));
      expect(psnr(await drawn(restored), before)).toBeGreaterThan(30);
      disposeRecursive(original);
      disposeRecursive(restored);
    }
  },
  GPU_TIMEOUT,
);
