import {
  AmbientLight,
  ArrayCamera,
  BackSide,
  BoxGeometry,
  Color,
  DataTexture,
  DataUtils,
  DirectionalLight,
  DoubleSide,
  EquirectangularReflectionMapping,
  Group,
  Matrix4,
  Mesh,
  MeshBasicMaterial,
  MeshPhysicalMaterial,
  MeshPhysicalNodeMaterial,
  MeshStandardNodeMaterial,
  PerspectiveCamera,
  PlaneGeometry,
  PointLight,
  Scene,
  Vector3,
  Vector4,
  type Object3D,
} from "three/webgpu";
import { float, vec3 } from "three/tsl";
import { CSMShadowNode } from "three/addons/csm/CSMShadowNode.js";
import { describe, expect, it, vi } from "vitest";
import { bakeMesh } from "../../../src/baked/index.js";
import { disposeRecursive } from "../../../src/dispose.js";
import { Lod } from "../../../src/lod.js";
import { box } from "../../box.js";
import { house, room } from "../../house.js";
import { InteriorMappingMaterial } from "../../../src/baked/interior/material.js";
import { isStandardNode } from "../../../src/three.js";
import { GPU_TIMEOUT, bakeRenderer, render as draw, renderer } from "../../renderer.js";
import { must } from "../../must.js";
import { lodOf } from "../../instances.js";
import { drawnMeshes } from "../../instanced/fixture.js";

const SIZE = 96;

/**
 * `object` seen from `eye` looking at `at`, as RGBA pixels, in ambient light of
 * `ambient`, and with a sun shining from `sun` if given (which would light the source's
 * room through its walls: no shadows here).
 */
function render(object: Object3D, eye: Vector3, at = new Vector3(0, 0, 1), ambient = 0.6, sun?: Vector3): Promise<Uint8Array> {
  const scene = new Scene().add(object, new AmbientLight(0xffffff, ambient));
  if (sun) scene.add(new DirectionalLight(0xffffff, 3).translateX(sun.x).translateY(sun.y).translateZ(sun.z));
  const camera = new PerspectiveCamera(30, 1, 0.1, 100);
  camera.position.copy(eye);
  camera.lookAt(at);
  return draw(scene, camera, SIZE).finally(() => scene.remove(object));
}

/** Mean colour of the pixels within `radius` of the image centre, where the window is. */
function windowColor(pixels: Uint8Array, radius = 4): [number, number, number] {
  const sum = [0, 0, 0];
  let count = 0;
  for (let y = SIZE / 2 - radius; y < SIZE / 2 + radius; y++)
    for (let x = SIZE / 2 - radius; x < SIZE / 2 + radius; x++) {
      for (let c = 0; c < 3; c++) sum[c] = (sum[c] ?? 0) + (pixels[(y * SIZE + x) * 4 + c] ?? 0);
      count++;
    }
  return [(sum[0] ?? 0) / count, (sum[1] ?? 0) / count, (sum[2] ?? 0) / count];
}

const distance = (a: number[], b: number[]) => Math.max(...a.map((v, i) => Math.abs(v - (b[i] ?? 0))));

/** The windows texture of a baked mesh: per texel, room + 1 and the glass's coverage. */
function windows(mesh: Mesh): Uint8Array {
  const { material } = mesh;
  if (!(material instanceof InteriorMappingMaterial) || !material.rooms) throw new Error("expected a baked material with rooms");
  const { data } = material.rooms.windows.image;
  if (!(data instanceof Uint8Array)) throw new Error("expected 8-bit windows");
  return data;
}

/** The baked base colour pixels of `mesh`. */
function colors(mesh: Mesh): Uint8Array {
  const { material } = mesh;
  if (Array.isArray(material) || !isStandardNode(material) || !(material.map instanceof DataTexture)) throw new Error("expected a baked material");
  const { data } = material.map.image;
  if (!(data instanceof Uint8Array)) throw new Error("expected 8-bit pixels");
  return data;
}

describe("interiors", { timeout: GPU_TIMEOUT }, () => {
  it("bakes the exterior alone and flags the glass texels as windows into the room behind", async () => {
    const plain = await bakeMesh(house(), { renderer: bakeRenderer, low: box(), textureSize: 64 });
    const source = house();
    const inside = room();
    source.add(inside);
    const baked = await bakeMesh(source, { renderer: bakeRenderer, low: box(), textureSize: 64, interior: [inside] });
    expect(inside.visible).toBe(true);
    expect(colors(baked)).toEqual(colors(plain));
    const data = windows(baked);
    const shares = data.filter((_, i) => i % 2 === 1 && data[i] !== 0);
    // The window is 1/24 of the box's surface: about that share of the covered texels.
    expect(shares.length).toBeGreaterThan(20);
    // Glass of opacity 0.25 shows 0.75 of the room.
    expect(new Set(shares)).toEqual(new Set([191]));
    // Every texel names the room, so filtering across the window's edge finds it.
    expect(new Set(data.filter((_, i) => i % 2 === 0))).toEqual(new Set([1]));
  });

  it("bakes glass whose opacity is a node as glass of that opacity", async () => {
    const plain = room();
    const expected = await bakeMesh(house().add(plain), { renderer: bakeRenderer, low: box(), textureSize: 64, interior: [plain] });
    const glass = new MeshStandardNodeMaterial({ color: 0xc8d8e0, roughness: 0.2, transparent: true });
    glass.opacityNode = float(0.25);
    const noded = room();
    const baked = await bakeMesh(house(glass).add(noded), { renderer: bakeRenderer, low: box(), textureSize: 64, interior: [noded] });
    expect(colors(baked)).toEqual(colors(expected));
    expect(windows(baked)).toEqual(windows(expected));
  });

  it("shows the room through the window, its far wall head-on and a side wall from aside", async () => {
    const inside = room();
    const source = house().add(inside);
    const baked = await bakeMesh(source, { renderer: bakeRenderer, low: box(), textureSize: 128, interior: [inside] });
    const front = new Vector3(0, 0, 5);
    const aside = new Vector3(3.5, 0, 3.6);
    // Head-on, the far wall: lit by the light reaching the window, at any intensity.
    for (const ambient of [0.6, 2.5]) {
      const [real, fake] = [await render(source, front, undefined, ambient), await render(baked, front, undefined, ambient)];
      expect(distance(windowColor(real), windowColor(fake))).toBeLessThan(6);
    }
    const fake = await render(baked, front);
    const [realAside, fakeAside] = [await render(source, aside), await render(baked, aside)];
    expect(distance(windowColor(realAside), windowColor(fakeAside))).toBeLessThan(6);
    // Parallax: from aside the window shows another wall.
    expect(distance(windowColor(fake), windowColor(fakeAside))).toBeGreaterThan(40);
  });

  it("looks into the rooms of a moved source placed in its levels, from a Lod turned whole and one turned by its instance", async () => {
    const inside = room();
    const source = house().add(inside);
    source.position.set(0.3, 0, 0);
    const baked = await bakeMesh(source, { renderer: bakeRenderer, low: box(), textureSize: 128, interior: [inside] });
    const turn = new Matrix4().makeRotationY(0.4);
    // Turned in its levels' objects and turned back by the Lod, which turns it by `turn` in all.
    const placed = (object: Object3D) => new Group().rotateY(0.5).add(object);
    const lod = new Lod([{ object: placed(source.clone()) }, { object: placed(baked.clone()) }]);
    lod.quaternion.setFromRotationMatrix(new Matrix4().makeRotationY(-0.5).premultiply(turn));
    lod.updateMatrixWorld(true);
    const instanced = lodOf([{ object: source.clone() }, { object: baked.clone() }], [turn]);
    instanced.forceLevel = 1;
    const window = new Vector3(0.3, 0, 1).applyMatrix4(turn);
    // A Lod's first render learns its renderer and draws nothing of it.
    for (const object of [lod, instanced]) await render(object, window.clone().add(new Vector3(0, 0, 4)), window);
    for (const offset of [new Vector3(0, 0, 4), new Vector3(2.5, 0.5, 3)]) {
      const eye = window.clone().add(offset);
      lod.forceLevel = 0;
      const real = windowColor(await render(lod, eye, window));
      lod.forceLevel = 1;
      const fake = windowColor(await render(lod, eye, window));
      expect(distance(real, fake)).toBeLessThan(12);
      expect(distance(fake, windowColor(await render(instanced, eye, window)))).toBeLessThan(2);
    }
  });

  it("leaves a headset's fragment stage the instance's placement to the vertex stage, for a coloured, double-sided, shadowed level", async () => {
    const inside = room();
    const baked = await bakeMesh(house().add(inside), { low: box(), textureSize: 32, interior: [inside], renderer: bakeRenderer });
    baked.traverse((node) => {
      if (node instanceof Mesh) for (const material of [node.material].flat()) material.side = DoubleSide;
    });
    const lod = lodOf([{ object: house() }, { object: baked }], [new Matrix4()], { colors: [new Color(1, 0.8, 0.6)] });
    lod.forceLevel = 1;
    lod.traverse((node) => (node.receiveShadow = true));
    const sun = new DirectionalLight(0xffffff, 3);
    sun.position.set(2, 6, 4);
    sun.castShadow = true;
    // three draws an ArrayCamera's eyes into their viewports, as it draws a headset's.
    const eyes = [0, 32].map((x) => {
      const eye = new PerspectiveCamera(40, 1, 0.1, 50);
      eye.position.set(0, 1, 8);
      eye.updateMatrixWorld();
      eye.viewport = new Vector4(x, 0, 32, 64);
      return eye;
    });
    const camera = new ArrayCamera(eyes);
    camera.position.set(0, 1, 8);
    camera.updateMatrixWorld();
    camera.projectionMatrix.copy(must(eyes[0]).projectionMatrix);
    const scene = new Scene().add(lod, sun, new AmbientLight());
    // image-based light, which lights the rooms' walls by their normals too
    const sky = new DataTexture(new Uint8Array(4 * 4 * 2).fill(200), 4, 2);
    sky.mapping = EquirectangularReflectionMapping;
    sky.needsUpdate = true;
    scene.environment = sky;
    renderer.shadowMap.enabled = true;
    try {
      // The first render tells the Lod its renderer, and draws nothing of it.
      for (let i = 0; i < 2; i++) await draw(scene, camera);
      const mesh = must(drawnMeshes(lod).find((drawn) => drawn.material instanceof InteriorMappingMaterial));
      const { fragmentShader } = await renderer.debug.getShaderAsync(scene, camera, mesh);
      // The rooms' ray and normals come from the vertex stage: the fragment stage neither reads the instance, which
      // would pass its index on in varyings, of the 16 inputs a Quest takes, nor inverts its matrix.
      expect(must(fragmentShader)).not.toContain("lodInstanceMatrices");
      const inputs = must(must(fragmentShader).match(/fn main\(([^{]*)\)/)?.[1]);
      // the eye's index alone
      expect(inputs.match(/: u32/g)).toHaveLength(1);
    } finally {
      renderer.shadowMap.enabled = false;
      lod.dispose();
      sky.dispose();
    }
  });

  it("takes the derivatives that pick a room's mip where every pixel of a quad takes them", async () => {
    const inside = room();
    const baked = await bakeMesh(house().add(inside), { low: box(), textureSize: 128, interior: [inside], renderer: bakeRenderer });
    const scene = new Scene().add(baked, new AmbientLight());
    const camera = new PerspectiveCamera(30, 1, 0.1, 100);
    camera.position.set(6, 1.5, 14);
    // Outside uniform control flow a derivative reads neighbours that skipped the branch, whatever their registers
    // held, so renders differ from process to process; three turns the check off, and the shader must pass it on.
    const shader = must((await renderer.debug.getShaderAsync(scene, camera, baked)).fragmentShader);
    const strict = shader.replace("diagnostic( off, derivative_uniformity );", "diagnostic( error, derivative_uniformity );");
    expect(strict).not.toBe(shader);
    const { device } = renderer.backend as unknown as { device: GPUDevice };
    const { messages } = await device.createShaderModule({ code: strict }).getCompilationInfo();
    expect(messages.filter((message) => message.type === "error").map((message) => message.message)).toEqual([]);
  });

  it("reports an environment node it cannot light the rooms with", async () => {
    const inside = room();
    const baked = await bakeMesh(house().add(inside), { low: box(), textureSize: 32, interior: [inside], renderer: bakeRenderer });
    const scene = new Scene().add(baked);
    scene.environmentNode = vec3(1);
    const camera = new PerspectiveCamera(30, 1, 0.1, 100);
    camera.position.set(0, 0, 5);
    // three draws a failed build with a plain material and logs why.
    const logged = vi.spyOn(console, "error").mockImplementation(() => {});
    try {
      await renderer.debug.getShaderAsync(scene, camera, baked);
      expect(logged.mock.calls.flat().join(" ")).toContain("not a scene's environmentNode");
    } finally {
      logged.mockRestore();
    }
  });

  it("shows the next room through a doorway in the room behind the window", async () => {
    const grey = new MeshBasicMaterial({ color: 0x808080, side: BackSide });
    // Room A behind the window, its back wall (z = 0) a frame around a 0.6 m doorway.
    const shell = new BoxGeometry(1.8, 1.8, 0.9);
    const index = shell.index?.array ?? [];
    shell.setIndex(shell.groups.filter((_, i) => i !== 5).flatMap((g) => Array.from(index.slice(g.start, g.start + g.count)))).clearGroups();
    const front = new Group().add(new Mesh(shell, grey).translateZ(0.45));
    const frame = new MeshBasicMaterial({ color: 0x808080 });
    for (const [x, y, w, h] of [
      [0, 0.6, 1.8, 0.6],
      [0, -0.6, 1.8, 0.6],
      [-0.6, 0, 0.6, 0.6],
      [0.6, 0, 0.6, 0.6],
    ] as const)
      front.add(new Mesh(new PlaneGeometry(w, h), frame).translateX(x).translateY(y));
    // Room B behind it, blue.
    const back = new Mesh(new BoxGeometry(1.8, 1.8, 0.9), new MeshBasicMaterial({ color: 0x2040d0, side: BackSide })).translateZ(-0.45);
    const source = house().add(front, back);
    const baked = await bakeMesh(source, { renderer: bakeRenderer, low: box(), textureSize: 128, interior: [front, back] });
    const eye = new Vector3(0, 0, 5);
    const [real, fake] = [windowColor(await render(source, eye)), windowColor(await render(baked, eye))];
    expect(fake[2]).toBeGreaterThan(fake[0] + 60);
    expect(distance(real, fake)).toBeLessThan(6);
  });

  it("bakes glass whose transmission is a node as glass of that transmission", async () => {
    const plain = room();
    const expected = await bakeMesh(house(new MeshPhysicalMaterial({ transmission: 1 })).add(plain), {
      renderer: bakeRenderer,
      low: box(),
      textureSize: 64,
      interior: [plain],
    });
    const glass = new MeshPhysicalNodeMaterial();
    glass.transmissionNode = float(1);
    const noded = room();
    const baked = await bakeMesh(house(glass).add(noded), { renderer: bakeRenderer, low: box(), textureSize: 64, interior: [noded] });
    expect(windows(baked)).toEqual(windows(expected));
  });

  it("draws the reflection of fully transmissive glass over the room", async () => {
    const inside = room();
    const source = house(new MeshPhysicalMaterial({ roughness: 0.3, transmission: 1 })).add(inside);
    const baked = await bakeMesh(source, { renderer: bakeRenderer, low: box(), textureSize: 64, interior: [inside] });
    const eye = new Vector3(0, 0, 5);
    // A sun behind the eye: its highlight sits on the glass, the room is not lit by it.
    const dull = windowColor(await render(baked, eye, undefined, 0.6));
    const sunny = windowColor(await render(baked, eye, undefined, 0.6, eye));
    expect(Math.min(...sunny.map((v, i) => v - (dull[i] ?? 0)))).toBeGreaterThan(10);
  });

  it.each([false, true])("draws the room under a shadow-casting sun (cascaded: %s)", async (cascaded) => {
    const inside = room();
    const baked = await bakeMesh(house().add(inside), { low: box(), textureSize: 64, interior: [inside], renderer: bakeRenderer });
    const eye = new Vector3(0, 0, 5);
    const sun = new DirectionalLight(0xffffff, 3);
    sun.position.set(2, 4, 5);
    sun.castShadow = true;
    if (cascaded) sun.shadow.shadowNode = new CSMShadowNode(sun, { cascades: 2, maxFar: 40 });
    const camera = new PerspectiveCamera(30, 1, 0.1, 100);
    camera.position.copy(eye);
    camera.lookAt(0, 0, 1);
    const scene = new Scene().add(baked, sun, new AmbientLight(0xffffff, 0.6));
    renderer.shadowMap.enabled = true;
    try {
      const pixels = await draw(scene, camera, SIZE);
      expect(pixels[((SIZE / 2) * SIZE + SIZE / 2) * 4 + 3]).toBeGreaterThan(200);
    } finally {
      renderer.shadowMap.enabled = false;
      sun.dispose();
    }
  });

  it("shares one program between the materials of buildings with as many rooms", async () => {
    const bake = async (tint?: number) => {
      const inside = room();
      if (tint !== undefined)
        inside.traverse((object) => {
          if (!(object instanceof Mesh)) return;
          for (const material of [object.material].flat()) if ("color" in material && material.color instanceof Color) material.color.setHex(tint);
        });
      return bakeMesh(house().add(inside), { low: box(), textureSize: 64, interior: [inside], renderer: bakeRenderer });
    };
    const [a, b] = [await bake(), await bake(0xd08020)];
    const scene = new Scene().add(a, new AmbientLight());
    const camera = new PerspectiveCamera(30, 1, 0.1, 100);
    camera.position.set(0, 0, 12);
    // Alpha on the middle row where b stands, right of a.
    const there = (pixels: Uint8Array) => pixels[(32 * 64 + 52) * 4 + 3];
    try {
      expect(there(await draw(scene, camera))).toBe(0);
      const programs = renderer.info.memory.programs;
      scene.add(b.translateX(2));
      expect(there(await draw(scene, camera))).toBe(255);
      expect(renderer.info.memory.programs).toBe(programs);
      // Each shows its own rooms through its window.
      const [ownA, ownB] = [windowColor(await render(a, new Vector3(0, 0, 5))), windowColor(await render(b, new Vector3(2, 0, 5), new Vector3(2, 0, 1)))];
      expect(distance(ownA, ownB)).toBeGreaterThan(10);
    } finally {
      disposeRecursive(a);
      disposeRecursive(b);
    }
  });

  it("keeps the light a light map bakes into a room, however faint", async () => {
    const lightMap = new DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
    lightMap.needsUpdate = true;
    const glow = async (intensity: number) => {
      const material = new MeshPhysicalMaterial({ lightMap, lightMapIntensity: intensity, side: BackSide });
      const baked = await bakeMesh(house(), {
        renderer: bakeRenderer,
        low: box(),
        textureSize: 32,
        interior: [new Mesh(new BoxGeometry(1.8, 1.8, 1.8), material)],
      });
      try {
        const { data } = must(baked.material instanceof InteriorMappingMaterial ? baked.material.rooms?.glow : null).image;
        if (!(data instanceof Uint16Array)) throw new Error("expected half floats");
        const reds = Array.from(
          data.filter((_, i) => i % 4 === 0),
          (bits) => DataUtils.fromHalfFloat(bits),
        );
        return reds.reduce((a, b) => a + b) / reds.length;
      } finally {
        disposeRecursive(baked);
      }
    };
    const [faint, bright] = [await glow(1e-3), await glow(1)];
    lightMap.dispose();
    expect(faint).toBeGreaterThan(0);
    expect(bright / faint).toBeCloseTo(1000, -1);
  });

  it("refuses lights and hidden rooms in the interior, and fails when no glass looks into a room", async () => {
    const lit = room();
    lit.add(new PointLight());
    await expect(bakeMesh(house().add(lit), { low: box(), textureSize: 32, interior: [lit], renderer: bakeRenderer })).rejects.toThrow(/light/);
    const hidden = new Group().add(room());
    hidden.visible = false;
    await expect(bakeMesh(house().add(hidden), { low: box(), textureSize: 32, interior: hidden.children, renderer: bakeRenderer })).rejects.toThrow(/hidden/);
    const away = new Mesh(new BoxGeometry(0.5, 0.5, 0.5), new MeshBasicMaterial()).translateX(5);
    await expect(bakeMesh(house(), { renderer: bakeRenderer, low: box(), textureSize: 32, interior: [away] })).rejects.toThrow(/no glass/);
  });
});
