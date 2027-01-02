import { BoxGeometry, CubeTexture, DataTexture, Group, Mesh, MeshBasicNodeMaterial, RGBAFormat } from "three/webgpu";
import { expect, it, vi } from "vitest";
import { ImpostorMesh } from "../../src/impostor/mesh/index.js";
import { uploadTextures } from "../../src/levels/upload.js";
import { must } from "../must.js";
import { GPU_TIMEOUT, renderer } from "../renderer.js";

it("uploads every texture a level draws, waiting a frame after each 16 MiB", { timeout: GPU_TIMEOUT }, async () => {
  // 2048² RGBA bytes: 16 MiB. A cube of six 1024² faces: 24 MiB.
  const map = new DataTexture(new Uint8Array(2048 * 2048 * 4), 2048, 2048);
  map.needsUpdate = true;
  const face = () => new DataTexture(new Uint8Array(1024 * 1024 * 4), 1024, 1024);
  const cube = new CubeTexture([face(), face(), face(), face(), face(), face()]);
  cube.generateMipmaps = false;
  cube.needsUpdate = true;
  const held = new DataTexture(new Uint8Array(4), 1, 1);
  const materials = [new MeshBasicNodeMaterial({ map }), Object.assign(new MeshBasicNodeMaterial({ envMap: cube }), { userData: { held } })];
  const geometry = new BoxGeometry();
  // An impostor holds its atlases where only its nodes reach them.
  const card = new ImpostorMesh({
    layout: "full",
    frames: 4,
    size: 16,
    box: [-1, -1, -1, 1, 1, 1],
    halfSize: 1.5,
    maps: ["base", "normalDepth", "orm"],
    layers: [0, 1, 2].map(() => ({ format: RGBAFormat, mipmaps: [16, 8, 4].map((size) => new Uint8Array(size * size * 4)) })),
  });
  const object = new Group().add(new Mesh(geometry, materials), card);
  const uploads: { texture: string; time: number }[] = [];
  const init = renderer.initTexture.bind(renderer);
  vi.spyOn(renderer, "initTexture").mockImplementation((texture) => {
    const name = texture === map ? "map" : texture === cube ? "cube" : card.material.textures.includes(texture) ? "atlas" : "other";
    uploads.push({ texture: name, time: performance.now() });
    init(texture);
  });
  try {
    await uploadTextures(renderer, object);
    expect(uploads.map(({ texture }) => texture)).toEqual(["map", "cube", "atlas", "atlas", "atlas"]);
    const [first, second, third] = uploads.map(({ time }) => time);
    // A timer may fire a little early.
    expect(must(second) - must(first)).toBeGreaterThan(12);
    expect(must(third) - must(second)).toBeGreaterThan(12);
  } finally {
    vi.restoreAllMocks();
    geometry.dispose();
    for (const material of materials) material.dispose();
    for (const texture of [map, cube, held]) texture.dispose();
    card.dispose();
  }
});
