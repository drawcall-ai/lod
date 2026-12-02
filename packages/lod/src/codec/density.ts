import { Matrix4, Triangle, Vector2, Vector3, type BufferAttribute, type InterleavedBufferAttribute, type Object3D, type Texture } from "three/webgpu";
import { boundingBox } from "../source/detail.js";
import { isMesh } from "../three.js";
import { materialMaps, sizeOf } from "../textures.js";

// How many texels a map needs: those a level drawn at most so tall can show.

/**
 * The share of a map's surface, by area, whose texels may be sampled coarser than the screen's pixels: UV seams and
 * slivers stretch a few triangles far beyond the rest, which would size the whole map for them.
 */
const SPARED = 0.05;

/**
 * The mip level of each map of `object`'s materials that is the finest it draws when at most `maxPixels` tall, measured
 * as a Lod measures heights (by the diagonal of its box); where its sides are not whole 4-texel blocks but the next finer
 * mip's are, that one. A map it has none for, at any height or shown by no triangle, keeps level 0.
 */
export function finestMips(object: Object3D, maxPixels: number): Map<Texture, number> {
  if (!Number.isFinite(maxPixels)) return new Map();
  if (object.matrixAutoUpdate) object.updateMatrix();
  const diagonal = boundingBox(object).applyMatrix4(object.matrix).getSize(new Vector3()).length();
  const density = maxPixels / diagonal;
  const needs = new Map<Texture, { pixels: number; area: number }[]>();
  visit(object, new Matrix4(), (texture, pixels, area) => {
    let found = needs.get(texture);
    if (!found) needs.set(texture, (found = []));
    found.push({ pixels, area });
  });
  const levels = new Map<Texture, number>();
  for (const [texture, found] of needs) {
    const { width, height } = sizeOf(texture);
    const coarsest = Math.floor(Math.log2(Math.max(width, height)));
    // The pixels per UV unit, at one pixel per world unit, all of the surface but the SPARED share of its area that needs
    // the most shows.
    found.sort((a, b) => b.pixels - a.pixels);
    const total = found.reduce((sum, { area }) => sum + area, 0);
    let covered = 0;
    const needed = found.find(({ area }) => (covered += area) >= total * SPARED)?.pixels ?? 0;
    const level = Math.min(Math.max(Math.floor(Math.log2(Math.sqrt(width * height) / (needed * density))), 0), coarsest);
    // The next finer mip where only it has sides of whole 4-texel blocks, which GPU block formats need: at a byte a texel
    // against an image's four, blocks of twice the side cost as much, any finer more.
    const whole = (mip: number) => (width >> mip) % 4 === 0 && (height >> mip) % 4 === 0;
    levels.set(texture, !whole(level) && level > 0 && whole(level - 1) ? level - 1 : level);
  }
  return levels;
}

const a = new Vector3(),
  b = new Vector3(),
  c = new Vector3();
const ua = new Vector2(),
  ub = new Vector2(),
  uc = new Vector2();
const triangle = new Triangle();

/**
 * Call `need` for each triangle of each mesh under `node`, placed by `placement`, and each map its material samples:
 * the pixels per UV unit it shows at one pixel per world unit, and its world area.
 */
function visit(node: Object3D, placement: Matrix4, need: (texture: Texture, pixels: number, area: number) => void): void {
  if (node.matrixAutoUpdate) node.updateMatrix();
  const placed = placement.clone().multiply(node.matrix);
  for (const child of node.children) visit(child, placed, need);
  if (!isMesh(node)) return;
  const { geometry } = node;
  const position = geometry.getAttribute("position");
  if (!position) return;
  const count = geometry.index ? geometry.index.count : position.count;
  const corner = (i: number) => (geometry.index ? geometry.index.getX(i) : i);
  const groups = geometry.groups.length ? geometry.groups : [{ start: 0, count, materialIndex: 0 }];
  for (const group of groups) {
    const material = Array.isArray(node.material) ? node.material[group.materialIndex ?? 0] : node.material;
    if (!material) continue;
    for (const texture of materialMaps(material)) {
      const uv = geometry.getAttribute(texture.channel === 0 ? "uv" : `uv${texture.channel}`);
      if (!uv) continue;
      if (texture.matrixAutoUpdate) texture.updateMatrix();
      const [m0 = 1, m1 = 0, , m3 = 0, m4 = 1] = texture.matrix.elements;
      const scale = Math.abs(m0 * m4 - m1 * m3);
      const end = Math.min(group.start + group.count, count);
      for (let i = group.start; i + 2 < end; i += 3) {
        const [i0, i1, i2] = [corner(i), corner(i + 1), corner(i + 2)];
        triangle.set(corner3(a, position, i0, placed), corner3(b, position, i1, placed), corner3(c, position, i2, placed));
        const area = triangle.getArea();
        const uvArea = uvAreaOf(uv, i0, i1, i2) * scale;
        if (area > 0 && uvArea > 0) need(texture, Math.sqrt(area / uvArea), area);
      }
    }
  }
}

type Attribute = BufferAttribute | InterleavedBufferAttribute;

/** Vertex `i` of `position`, placed by `placement`, into `out`. */
const corner3 = (out: Vector3, position: Attribute, i: number, placement: Matrix4) =>
  out.set(position.getX(i), position.getY(i), position.getZ(i)).applyMatrix4(placement);

function uvAreaOf(uv: Attribute, i0: number, i1: number, i2: number): number {
  ua.set(uv.getX(i0), uv.getY(i0));
  ub.set(uv.getX(i1), uv.getY(i1)).sub(ua);
  uc.set(uv.getX(i2), uv.getY(i2)).sub(ua);
  return Math.abs(ub.cross(uc)) / 2;
}
