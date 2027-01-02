import { Mesh, MeshBasicNodeMaterial, MeshStandardMaterial, OrthographicCamera, PlaneGeometry, Scene } from "three/webgpu";
import { uniform, vec3 } from "three/tsl";
import { describe, expect, it } from "vitest";
import { levelMaterial, originalOf } from "../../src/levels/material.js";
import { GPU_TIMEOUT, render } from "../renderer.js";

/** Draws every instance, still. */
const PLAIN = { settled: false, swaying: false };

describe("levelMaterial", { timeout: GPU_TIMEOUT }, () => {
  it("makes one node copy of a material, swaying or not, for every level that draws it", () => {
    const material = new MeshStandardMaterial({ color: 0x336699, roughness: 0.4 });
    const copy = levelMaterial(material, PLAIN);
    expect(copy.isNodeMaterial).toBe(true);
    expect(copy).toBe(levelMaterial(material, PLAIN));
    expect(levelMaterial(copy, PLAIN)).toBe(copy);
    expect(originalOf(copy)).toBe(material);
    const swaying = levelMaterial(material, { settled: false, swaying: true });
    expect(swaying).not.toBe(copy);
    expect(originalOf(swaying)).toBe(material);
    expect(copy.uuid).not.toBe(material.uuid);
    expect(Reflect.get(copy, "roughness")).toBe(0.4);
  });

  it("shares default shader nodes across originals while keeping custom camera and shadow positions", () => {
    const a = new MeshBasicNodeMaterial();
    const b = new MeshBasicNodeMaterial();
    const still = levelMaterial(a, PLAIN);
    const windy = levelMaterial(b, { settled: false, swaying: true });
    expect(still.maskNode).toBe(windy.maskNode);
    expect(still.positionNode).toBe(levelMaterial(b, PLAIN).positionNode);
    expect(still.castShadowPositionNode).toBe(levelMaterial(b, PLAIN).castShadowPositionNode);
    expect(windy.positionNode).toBe(levelMaterial(a, { settled: false, swaying: true }).positionNode);
    expect(still.positionNode).not.toBe(windy.positionNode);
    const custom = new MeshBasicNodeMaterial({ castShadowPositionNode: vec3(1) });
    expect(levelMaterial(custom, PLAIN).positionNode).toBe(still.positionNode);
    expect(levelMaterial(custom, PLAIN).castShadowPositionNode).not.toBe(still.castShadowPositionNode);
    const displaced = new MeshBasicNodeMaterial({ positionNode: vec3(2) });
    expect(levelMaterial(displaced, PLAIN).castShadowPositionNode).not.toBe(still.castShadowPositionNode);
    for (const material of [a, b, custom, displaced]) material.dispose();
  });

  it("preserves a node material's own mask and alpha test, and is freed with the original", async () => {
    const material = new MeshBasicNodeMaterial({ alphaTest: 0.5 });
    const mask = uniform(true);
    material.maskNode = mask;
    const copy = levelMaterial(material, PLAIN);
    const geometry = new PlaneGeometry(2, 2);
    const scene = new Scene().add(new Mesh(geometry, copy));
    const camera = new OrthographicCamera(-1, 1, 1, -1, 0.1, 10);
    camera.position.z = 2;
    const coverage = async () => (await render(scene, camera)).filter((_, i) => i % 4 === 3).some((alpha) => alpha > 0);
    expect(await coverage()).toBe(true);
    mask.value = false;
    expect(await coverage()).toBe(false);
    // Three's node-material copy omits alphaTest, which controls baked cutouts.
    expect(copy.alphaTest).toBe(0.5);
    let freed = false;
    copy.addEventListener("dispose", () => void (freed = true));
    material.dispose();
    expect(freed).toBe(true);
    geometry.dispose();
  });
});
