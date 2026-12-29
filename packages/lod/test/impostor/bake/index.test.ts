import {
  AdditiveBlending,
  Box3,
  BoxGeometry,
  BufferGeometry,
  DataTexture,
  DoubleSide,
  Float32BufferAttribute,
  Group,
  LinearMipmapLinearFilter,
  Matrix4,
  Mesh,
  MeshPhysicalMaterial,
  MeshStandardMaterial,
  NearestFilter,
  PerspectiveCamera,
  PlaneGeometry,
  PointLight,
  RGBAFormat,
  Scene,
  SRGBColorSpace,
  IcosahedronGeometry,
  SphereGeometry,
  StorageInstancedBufferAttribute,
  TorusKnotGeometry,
  Vector3,
  type Object3D,
} from "three/webgpu";
import { describe, expect, it, vi } from "vitest";
import { foliageModel } from "../../../src/foliage.js";
import { Lod } from "../../../src/lod.js";
import { bakeCopy } from "../../../src/bake.js";
import { bakeImpostor } from "../../../src/impostor/bake/index.js";
import { texelPixels, type Impostor } from "../../../src/impostor/impostor.js";
import { frameDirection } from "../../../src/impostor/octahedral.js";
import { ImpostorMesh } from "../../../src/impostor/mesh/index.js";
import { GPU_TIMEOUT, bakeRenderer, render, renderer } from "../../renderer.js";
import { disposeCopies } from "../../../src/dispose.js";
import { lodOf } from "../../instances.js";

const bake = (object: Object3D, layout: Impostor["layout"] = "full") => bakeImpostor(object, bakeRenderer, { layout, resolution: 32 });

/** Mip level `m` of the base layer. */
const base = (impostor: Impostor, m = 0) => {
  const level = impostor.layers[0]?.mipmaps[m];
  if (!level) throw new Error(`no base level ${m}`);
  return level;
};

/** Share of atlas texels with any coverage. */
const coverage = (impostor: Impostor) => {
  const level = base(impostor);
  let covered = 0;
  for (let i = 3; i < level.length; i += 4) if (level[i] !== 0) covered++;
  return covered / (level.length / 4);
};

/** Mean red of base mip level `m`, each texel weighted by its coverage, which averaging the level above keeps. */
const red = (impostor: Impostor, m: number) => {
  const level = base(impostor, m);
  let sum = 0;
  let covered = 0;
  for (let i = 0; i < level.length; i += 4) {
    sum += (level[i] ?? 0) * (level[i + 3] ?? 0);
    covered += level[i + 3] ?? 0;
  }
  return sum / covered;
};

/**
 * Per frame of mip level `m` (`frames` square cells), the texel at the cell's centre:
 * the frame's direction, its coverage, decoded normal and front share.
 */
const centres = (impostor: Impostor, m: number) => {
  const [colour, normalDepth, orm] = [0, 1, 2].map((i) => impostor.layers[i]?.mipmaps[m]);
  if (!colour || !normalDepth || !orm) throw new Error(`no level ${m}`);
  const size = impostor.size >> m;
  const cell = size / impostor.frames;
  return Array.from({ length: impostor.frames ** 2 }, (_, f) => {
    const [col, row] = [f % impostor.frames, Math.floor(f / impostor.frames)];
    const i = ((row * cell + Math.floor(cell / 2)) * size + col * cell + Math.floor(cell / 2)) * 4;
    const normal = [0, 1, 2].map((k) => (normalDepth[i + k] ?? 0) / 127.5 - 1);
    return { direction: frameDirection(impostor.layout, impostor.frames, col, row), cover: colour[i + 3] ?? 0, normal, front: (orm[i + 3] ?? 0) / 255 };
  });
};
const dot = (a: number[], b: number[]) => a.reduce((sum, x, i) => sum + x * (b[i] ?? 0), 0);

describe("bakeImpostor", { timeout: GPU_TIMEOUT }, () => {
  it("resolves alpha-to-coverage once across all MSAA sheet passes", async () => {
    const material = new MeshStandardMaterial({ color: 0x408020, emissive: 0x208040, alphaToCoverage: true, opacity: 0.5 });
    const panel = new Mesh(new PlaneGeometry(2, 2), material);
    try {
      const atlas = await bakeImpostor(panel, bakeRenderer, { layout: "hemi", frames: 2, resolution: 16, supersample: "msaa" });
      // The centre of the +Z frame covers two samples. Base and emission are
      // resolved in separate passes and must both retain their full colour.
      const centre = (24 * atlas.size + 24) * 4;
      const colour = base(atlas, 0);
      expect(colour[centre + 3]).toBeCloseTo(128, -1);
      expect(colour[centre + 1]).toBeCloseTo(128, -1);
      expect(atlas.layers[3]?.mipmaps[0]?.[centre + 1]).toBeCloseTo(128, -1);
      expect(centres(atlas, 0).at(-1)?.normal[2]).toBeCloseTo(1, 2);
    } finally {
      panel.geometry.dispose();
      material.dispose();
    }
  });

  it("keeps the roughness from changing vertex normals even at one sample per texel", async () => {
    const material = new MeshStandardMaterial({ roughness: 0.2 });
    const centre = async (geometry: BufferGeometry) => {
      const atlas = await bakeImpostor(new Mesh(geometry, material), bakeRenderer, { layout: "hemi", frames: 2, resolution: 16, supersample: 1 });
      // +Z is the last cell. Its centre has one surface, so no spread from averaging normals.
      const orm = atlas.layers[2]?.mipmaps[0];
      return (orm?.[(24 * atlas.size + 24) * 4 + 1] ?? 0) / 255;
    };
    expect(await centre(new PlaneGeometry(2, 2))).toBeCloseTo(0.2, 2);
    expect(await centre(new SphereGeometry(1, 32, 16))).toBeGreaterThan(0.25);
  });

  it("bakes colour, normal+depth and ORM, and emissive only when something visible emits", async () => {
    const knot = new Mesh(new TorusKnotGeometry(1, 0.3, 64, 8), new MeshStandardMaterial({ color: 0xd06030 }));
    const plain = await bake(knot);
    expect(plain.maps).toEqual(["base", "normalDepth", "orm"]);
    expect(coverage(plain)).toBeGreaterThan(0.2);

    const glowing = new Group().add(knot.clone(), new Mesh(new SphereGeometry(0.2), new MeshStandardMaterial({ emissive: 0xffaa00 })));
    expect((await bake(glowing)).maps).toEqual(["base", "normalDepth", "orm", "emissive"]);

    const hidden = new Mesh(new SphereGeometry(0.2), new MeshStandardMaterial({ emissive: 0xffaa00 }));
    hidden.visible = false;
    expect((await bake(new Group().add(knot.clone(), hidden))).maps).toEqual(["base", "normalDepth", "orm"]);
  });

  it("bakes the mean specular only when a material changes it, which the impostor lights with", async () => {
    const sphere = (material: MeshStandardMaterial) => new Mesh(new SphereGeometry(1, 32, 16), material);
    expect((await bake(sphere(new MeshStandardMaterial()))).specular).toBeUndefined();

    const impostor = await bake(sphere(new MeshPhysicalMaterial({ specularColor: 0x202020 })));
    const [r = 1, g = 1, b = 1, f90 = 0] = impostor.specular ?? [];
    // three's 0.04 scaled by the linear specularColor
    for (const f0 of [r, g, b]) expect(f0).toBeCloseTo(0.04 * 0.0144, 3);
    expect(f90).toBeCloseTo(1, 2);

    const mesh = new ImpostorMesh(impostor);
    const errors = vi.spyOn(console, "error");
    try {
      const camera = new PerspectiveCamera();
      camera.position.set(0, 0, 4);
      renderer.render(new Scene().add(mesh, new PointLight(0xffffff, 10)), camera);
      expect(errors).not.toHaveBeenCalled();
    } finally {
      errors.mockRestore();
      mesh.dispose();
    }
  });

  it("stores the normals three shades with: turned around for the share in orm.a", async () => {
    // A two-sided card with its own normals, which three turns toward the camera, and one
    // painted to face away from its front, which three turns away on either side.
    const real = new PlaneGeometry(2, 2);
    const painted = real.clone();
    const normals = painted.getAttribute("normal");
    for (let i = 0; i < normals.count; i++) normals.setZ(i, -normals.getZ(i));
    for (const [geometry, toCamera] of [
      [real, 1],
      [painted, -1],
    ] as const) {
      const seen = centres(await bake(new Mesh(geometry, new MeshStandardMaterial({ side: DoubleSide }))), 0);
      const facing = seen.filter((c) => c.cover > 0 && Math.abs(c.direction[2]) > 0.5);
      expect(facing.length).toBeGreaterThan(4);
      for (const c of facing) expect(toCamera * (c.front * 2 - 1) * dot(c.normal, c.direction)).toBeGreaterThan(0.45);
    }
  });

  it("bakes leaves facing every which way without their normals cancelling out", async () => {
    // Strips far narrower than a texel's samples, at irregular widths, each facing +z or -z
    // at random as real leaves do: three turns all of them toward the camera, while their
    // own normals cancel out wherever a texel's samples hit both.
    const positions: number[] = [];
    const normals: number[] = [];
    let seed = 7;
    const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    for (let a = -1; a < 1;) {
      const b = Math.min(1, a + 0.002 + random() * 0.01);
      const up = random() < 0.5;
      const quad = up ? [a, -1, b, -1, b, 1, a, -1, b, 1, a, 1] : [a, -1, a, 1, b, 1, a, -1, b, 1, b, -1];
      for (let v = 0; v < 6; v++) {
        positions.push(quad[v * 2] ?? 0, quad[v * 2 + 1] ?? 0, 0);
        normals.push(0, 0, up ? 1 : -1);
      }
      a = b;
    }
    const geometry = new BufferGeometry()
      .setAttribute("position", new Float32BufferAttribute(positions, 3))
      .setAttribute("normal", new Float32BufferAttribute(normals, 3));
    const strips = new Mesh(geometry, new MeshStandardMaterial({ side: DoubleSide }));
    const seen = centres(await bakeImpostor(strips, bakeRenderer, { resolution: 32, supersample: 4 }), 0);
    const facing = seen.filter((c) => c.cover > 0 && Math.abs(c.direction[2]) > 0.5);
    expect(facing.length).toBeGreaterThan(4);
    // how much of the shading normal (+-z, toward the camera) is left, on average
    const held = facing.reduce((sum, c) => sum + ((c.front * 2 - 1) * dot(c.normal, c.direction)) / Math.abs(c.direction[2]), 0) / facing.length;
    expect(held).toBeGreaterThan(0.95);
  });

  it("stores how far the normals it averages agree as the normal's length", async () => {
    const facets = await bake(new Mesh(new IcosahedronGeometry(1, 1), new MeshStandardMaterial({ flatShading: true })));
    const length = (c: { normal: number[] }) => Math.hypot(...c.normal);
    // Up close a texel sees one facet; one texel per frame sees half the ball.
    for (const c of centres(facets, 0)) expect(length(c)).toBeGreaterThan(0.95);
    const last = (facets.layers[0]?.mipmaps.length ?? 1) - 1;
    for (const c of centres(facets, last)) expect(length(c)).toBeLessThan(0.85);
  });

  it("preserves grazing leaf normals in the finest mip and area averages below it", async () => {
    // At +Z the first texel right of centre covers both strips. The narrow one faces across the view.
    const material = new MeshStandardMaterial({ alphaTest: 0.5 });
    const grazing = new Mesh(new PlaneGeometry(0.25, 2), material);
    grazing.position.x = 0.125;
    const normals = grazing.geometry.getAttribute("normal");
    for (let i = 0; i < normals.count; i++) normals.setXYZ(i, 1, 0, 0);
    const flat = new Mesh(new PlaneGeometry(0.75, 2), material);
    flat.position.x = 0.625;
    const left = new Mesh(new PlaneGeometry(1, 2), material);
    left.position.x = -0.5;
    const leaves = new Group().add(left, grazing, flat);
    try {
      const atlas = await bakeImpostor(leaves, bakeRenderer, { layout: "hemi", frames: 4, resolution: 4, supersample: 4 });
      expect(centres(atlas, 0).at(-1)?.normal[0]).toBeGreaterThan(0.8);
      // Six sample columns hit the strips at this fitted size, one of them grazing.
      expect(centres(atlas, 1).at(-1)?.normal[0]).toBeCloseTo(1 / 6, 2);
    } finally {
      for (const mesh of [left, grazing, flat]) mesh.geometry.dispose();
      material.dispose();
    }
  });

  it("ignores the material's blending: additive bakes the same atlas", async () => {
    const make = (blending?: typeof AdditiveBlending) =>
      new Mesh(new SphereGeometry(1, 16, 8), new MeshStandardMaterial({ color: 0x3080c0, ...(blending ? { blending } : {}) }));
    const [normal, additive] = await Promise.all([bake(make()), bake(make(AdditiveBlending))]);
    const same = (a: Uint8Array, b: Uint8Array | undefined) => a.length === b?.length && a.every((byte, i) => byte === b[i]);
    normal.layers.forEach((layer, i) => layer.mipmaps.forEach((level, m) => expect(same(level, additive.layers[i]?.mipmaps[m])).toBe(true)));
  });

  it("renders the top mip level, at maxPixels if larger, and averages every smaller level from it", async () => {
    // A texture whose own mip levels darken, as leaves with dark texels around them do.
    const mipmaps = Array.from({ length: 9 }, (_, m) => {
      const size = 256 >> m;
      const data = new Uint8Array(size * size * 4).fill(255 - 28 * m);
      for (let i = 3; i < data.length; i += 4) data[i] = 255;
      return { data, width: size, height: size };
    });
    const map = new DataTexture(mipmaps[0]?.data, 256, 256, RGBAFormat);
    map.mipmaps = mipmaps;
    map.generateMipmaps = false;
    map.minFilter = LinearMipmapLinearFilter;
    map.needsUpdate = true;
    const plane = new Mesh(new PlaneGeometry(2, 2), new MeshStandardMaterial({ map, side: DoubleSide }));
    const impostor = await bake(plane, "hemi");
    // Averaged from level 0, every level keeps its brightness.
    expect(Math.abs(red(impostor, 3) - red(impostor, 0))).toBeLessThan(2);
    // Drawn up to 8 times its sharp height, the top level reads the texture 3 levels finer, and the levels below follow.
    const sharp = texelPixels(impostor);
    const close = await bakeImpostor(plane, bakeRenderer, { layout: "hemi", resolution: 32, maxPixels: 8 * sharp });
    expect(red(close, 0) - red(impostor, 0)).toBeGreaterThan(40);
    expect(Math.abs(red(close, 3) - red(close, 0))).toBeLessThan(2);
  });

  it("bakes the cut-out of alpha-to-coverage materials", async () => {
    // Left half opaque, right half transparent.
    const map = new DataTexture(new Uint8Array([255, 255, 255, 255, 255, 255, 255, 0]), 2, 1, RGBAFormat);
    map.magFilter = map.minFilter = NearestFilter;
    map.colorSpace = SRGBColorSpace;
    map.needsUpdate = true;
    const card = (cut: boolean) => new Mesh(new PlaneGeometry(2, 2), new MeshStandardMaterial({ map, side: DoubleSide, alphaToCoverage: cut }));
    const [solid, cut] = await Promise.all([bake(card(false), "hemi"), bake(card(true), "hemi")]);
    expect(coverage(cut) / coverage(solid)).toBeGreaterThan(0.35);
    expect(coverage(cut) / coverage(solid)).toBeLessThan(0.65);
  });

  it("filters needle colour and normals at the switch while preserving full-detail alpha", async () => {
    // Needles: every fourth texel column opaque. The smaller mips average them to a uniform quarter, below the cutoff.
    const mipmaps = Array.from({ length: 9 }, (_, m) => {
      const size = 256 >> m;
      const data = new Uint8Array(size * size * 4).fill(m > 0 ? 64 : 255);
      for (let i = 0; i < size * size; i++) data[i * 4 + 3] = m > 0 ? 64 : i % 4 === 0 ? 255 : 0;
      return { data, width: size, height: size };
    });
    const map = new DataTexture(mipmaps[0]?.data, 256, 256, RGBAFormat);
    map.mipmaps = mipmaps;
    map.generateMipmaps = false;
    map.minFilter = LinearMipmapLinearFilter;
    map.needsUpdate = true;
    // The supersampled bake sees mip 2 (+Z), but the viewer at the switch sees mip 4 (+X).
    const normalMap = map.clone();
    normalMap.mipmaps = mipmaps.map(({ width, height }, m) => {
      const data = new Uint8Array(width * height * 4);
      for (let i = 0; i < data.length; i += 4) data.set(m < 4 ? [128, 128, 255, 255] : [255, 128, 128, 255], i);
      return { data, width, height };
    });
    const card = (alphaTest: number) => new Mesh(new PlaneGeometry(2, 2), new MeshStandardMaterial({ map, normalMap, alphaTest, side: DoubleSide }));
    const [solid, needles] = await Promise.all([bake(card(0), "hemi"), bake(card(0.5), "hemi")]);
    // A runtime conversion before baking should give the same atlas as conversion in onLevel.
    const plant = card(0.5);
    foliageModel(plant, { translucency: 0.6 });
    const converted = await bake(plant, "hemi");
    for (const [i, layer] of needles.layers.entries()) {
      expect(layer.mipmaps[0]?.every((byte, j) => byte === converted.layers[i]?.mipmaps[0]?.[j])).toBe(true);
    }
    expect(centres(needles, 0).at(-1)?.normal[0]).toBeGreaterThan(0.9);
    // Summed coverage: partial texels count by their share.
    const cover = (impostor: Impostor, m: number) => base(impostor, m).reduce((sum, v, i) => (i % 4 === 3 ? sum + v : sum), 0);
    for (const m of [0, 2]) {
      expect(Math.abs(red(needles, m) - red(solid, m))).toBeLessThan(3);
      expect(cover(needles, m) / cover(solid, m)).toBeGreaterThan(0.15);
      expect(cover(needles, m) / cover(solid, m)).toBeLessThan(0.35);
    }
  });

  it("bakes glass as a dark opaque pane, not a hole, and a blended texture's cut-out as cut out", async () => {
    const glass = await bake(
      new Mesh(new PlaneGeometry(2, 2), new MeshStandardMaterial({ color: 0xffffff, transparent: true, opacity: 0.25, side: DoubleSide })),
    );
    expect(coverage(glass)).toBeGreaterThan(0.2);
    const level = base(glass);
    const covered = level.filter((_, i) => i % 4 === 3 && level[i] !== 0);
    // Inside the pane, whole; only the silhouette's edge texels are partial.
    expect(covered.filter((a) => a === 255).length / covered.length).toBeGreaterThan(0.8);
    // 0.25 of white, as sRGB.
    expect(Math.abs(red(glass, 0) - 137)).toBeLessThan(8);
    const data = new Uint8Array(4 * 4 * 4).fill(255);
    for (let i = 0; i < 8; i++) data[i * 4 + 3] = 0;
    const map = new DataTexture(data, 4, 4, RGBAFormat);
    map.needsUpdate = true;
    const half = await bake(new Mesh(new PlaneGeometry(2, 2), new MeshStandardMaterial({ map, transparent: true, opacity: 0.5, side: DoubleSide })));
    expect(coverage(half)).toBeLessThan(coverage(glass) * 0.75);
  });

  it("rejects bad options and objects without extent", async () => {
    const knot = new Mesh(new TorusKnotGeometry(), new MeshStandardMaterial());
    await expect(bakeImpostor(knot, bakeRenderer, { frames: 1 })).rejects.toThrow(/frames/);
    await expect(bakeImpostor(knot, bakeRenderer, { resolution: 0 })).rejects.toThrow(/resolution/);
    await expect(bakeImpostor(knot, bakeRenderer, { supersample: 1.5 })).rejects.toThrow(/supersample/);
    await expect(bakeImpostor(knot, bakeRenderer, { maxPixels: 0 })).rejects.toThrow(/maxPixels/);
    const point = new BufferGeometry().setAttribute("position", new Float32BufferAttribute([1, 1, 1, 1, 1, 1, 1, 1, 1], 3));
    await expect(bakeImpostor(new Mesh(point, new MeshStandardMaterial()), bakeRenderer)).rejects.toThrow(/no extent/);
  });

  it("rejects a renderer that clears on its own", async () => {
    // The page's renderer clears before every render (autoClear), which would clear all but the last frame of a sheet.
    await expect(bakeImpostor(new Mesh(new TorusKnotGeometry(), new MeshStandardMaterial()), renderer)).rejects.toThrow(/autoClear.*createBakeRenderer/);
  });

  it("bakes a Lod the app draws with every instance at full detail, as the same meshes placed by hand", async () => {
    const material = new MeshStandardMaterial({ color: 0x40a060 });
    const spots = [new Matrix4().makeTranslation(-1.5, 0, 0), new Matrix4().makeTranslation(1.5, 0.5, 0), new Matrix4().makeTranslation(0, 0, 1.5)];
    const plain = new Group();
    for (const spot of spots) {
      const box = new Mesh(new BoxGeometry(), material);
      box.applyMatrix4(spot);
      plain.add(box);
    }
    // Its level 1 would draw a sphere, at any height.
    const field = lodOf([{ object: new Mesh(new BoxGeometry(), material) }, { object: new Mesh(new SphereGeometry(), material) }], spots);
    field.forceLevel = 1;
    const group = new Group().add(field);
    const scene = new Scene().add(group);
    const camera = new PerspectiveCamera(50, 1, 0.1, 100);
    camera.position.z = 8;
    // The app's renderer draws it, then the bake's renderer draws a copy; the app's draws on after.
    await render(scene, camera);
    const [a, b] = [await bake(plain), await bake(group)];
    await render(scene, camera);
    expect(field.error).toBeUndefined();
    field.dispose();
    expect(b.box).toEqual(a.box);
    const [left, right] = [base(a), base(b)];
    let differing = 0;
    for (let i = 0; i < left.length; i++) if (Math.abs((left[i] ?? 0) - (right[i] ?? 0)) > 8) differing++;
    expect(differing / left.length).toBeLessThan(0.01);
  });

  it("bakes a copy of the Lods in it, at level 0, holding their levels only while it bakes", { timeout: GPU_TIMEOUT }, async () => {
    let held = 0;
    const hold = () => {
      held++;
      return () => void held--;
    };
    const material = new MeshStandardMaterial();
    const lod = new Lod([{ object: new Mesh(new BoxGeometry(), material), hold }]);
    const field = lodOf([{ object: new Mesh(new BoxGeometry(), material) }], [new Matrix4().makeTranslation(2, 0, 0)]);
    const subject = new Group().add(lod, new Group().add(field));
    // The copy draws plain meshes: nothing sorts.
    const sorts = vi.spyOn(bakeRenderer, "compute");
    try {
      await bake(subject);
      expect(sorts).not.toHaveBeenCalled();
      expect(held).toBe(1);
    } finally {
      sorts.mockRestore();
      disposeCopies(subject);
    }
    expect(held).toBe(0);
  });

  it("gives back the deferred level 0 it loads once baked, holding it meanwhile, a failed bake's too", { timeout: GPU_TIMEOUT }, async () => {
    const material = new MeshStandardMaterial();
    const box = new Box3(new Vector3(-0.5, -0.5, -0.5), new Vector3(0.5, 0.5, 0.5));
    let held = 0;
    const hold = () => {
      held++;
      return () => void held--;
    };
    const made: Mesh[] = [];
    const load = async () => {
      const mesh = new Mesh(new BoxGeometry(), material);
      made.push(mesh);
      return mesh;
    };
    const unload = vi.fn(() => expect(held).toBeGreaterThan(1));
    const lod = new Lod([{ load, unload, hold, maxPixels: Infinity, box }]);
    const failing = new Lod([{ load: () => Promise.reject(new Error("no source")), maxPixels: Infinity, box }]);
    try {
      await bake(new Group().add(lod));
      expect(unload.mock.calls).toEqual([[made[0]]]);
      await expect(bake(new Group().add(lod, failing))).rejects.toThrow("no source");
      expect(unload.mock.calls).toEqual([[made[0]], [made[1]]]);
      // The Lod's own hold alone is left.
      expect(held).toBe(1);
    } finally {
      lod.dispose();
      failing.dispose();
    }
  });

  it("lets go of every level 0 it holds once its copy is disposed, though an unload throws", async () => {
    const box = new Box3(new Vector3(-0.5, -0.5, -0.5), new Vector3(0.5, 0.5, 0.5));
    let held = 0;
    const hold = () => {
      held++;
      return () => void held--;
    };
    const failure = new Error("unload failed");
    const unload = () => {
      throw failure;
    };
    const lods = [0, 1].map(() => new Lod([{ load: async () => new Mesh(new BoxGeometry()), unload, hold, maxPixels: Infinity, box }]));
    try {
      const copy = await bakeCopy(new Group().add(...lods));
      expect(() => copy.dispose()).toThrow(AggregateError);
      // The Lods' own holds alone are left.
      expect(held).toBe(2);
    } finally {
      for (const lod of lods) lod.dispose();
    }
  });

  it("loads the deferred level 0 of a Lod in it, and refuses a Lod whose instances are in storage", async () => {
    const material = new MeshStandardMaterial();
    const box = new Box3(new Vector3(-0.5, -0.5, -0.5), new Vector3(0.5, 0.5, 0.5));
    const lod = new Lod([{ load: async () => new Mesh(new BoxGeometry(), material), maxPixels: Infinity, box }]);
    try {
      expect(coverage(await bake(new Group().add(lod)))).toBeGreaterThan(0.1);
      lod.instanceMatrix = new StorageInstancedBufferAttribute(new Float32Array(16), 16);
      await expect(bake(lod)).rejects.toThrow(/storage instanceMatrix/);
    } finally {
      lod.dispose();
    }
  });

  it("refuses ImpostorMeshes, which have no surface to bake", async () => {
    const impostor = await bake(new Mesh(new SphereGeometry(), new MeshStandardMaterial()));
    await expect(bake(new Group().add(new ImpostorMesh(impostor)))).rejects.toThrow(/ImpostorMesh/);
  });
});
