import { NoBlending, NoColorSpace, NodeMaterial, QuadMesh, RenderTarget, SRGBColorSpace, UnsignedByteType, type Renderer, type Texture } from "three/webgpu";
import { float, texture as sample, uv, vec2 } from "three/tsl";
import { readBytes } from "../bake.js";
import { inTurn } from "../turn.js";
import { mipmaps, type Mip } from "../mips.js";
import { sizeOf } from "../textures.js";

// Reading a map's texels back from the GPU, which samples every texture three can draw alike: images, data and blocks.

/**
 * `map`'s mips from `first` on, down to 1×1, as `renderer` samples them, rows in the order a material
 * samples them: its own as far as it has them, then those `mipmaps` filters from the last, an sRGB map's averaged in
 * linear values.
 */
export async function readMips(map: Texture, first: number, renderer: Renderer): Promise<Mip[]> {
  const start = Math.min(first, Math.max(map.mipmaps.length - 1, 0));
  const own: Mip[] = [];
  for (let m = start; m < Math.max(map.mipmaps.length, 1); m++) own.push(await read(map, m, renderer));
  const last = own.pop();
  if (!last) throw new Error(`@drawcall/lod: the map "${map.name}" has no mip ${start}`);
  return [...own, ...mipmaps(last, map.colorSpace === SRGBColorSpace)].slice(first - start);
}

/** Mip `level` of `map` as `renderer` samples it. */
async function read(map: Texture, level: number, renderer: Renderer): Promise<Mip> {
  const size = sizeOf(map);
  const [width, height] = [Math.max(1, size.width >> level), Math.max(1, size.height >> level)];
  const colorSpace = map.colorSpace === SRGBColorSpace ? SRGBColorSpace : NoColorSpace;
  const target = new RenderTarget(width, height, { type: UnsignedByteType, colorSpace, depthBuffer: false });
  const material = new NodeMaterial();
  material.depthTest = material.depthWrite = false;
  // Alpha written as sampled: cut-outs keep it, and the colour under it.
  material.blending = NoBlending;
  // A quad's v counts the target's rows from the top, and readBytes lays them out bottom first.
  material.fragmentNode = sample(map, vec2(uv().x, uv().y.oneMinus())).level(float(level));
  const quad = new QuadMesh(material);
  try {
    const data = await inTurn(renderer, async () => {
      // The drawing renderer may have outputs of its own set; the target has one.
      const [previous, mrt] = [renderer.getRenderTarget(), renderer.getMRT()];
      renderer.setRenderTarget(target);
      renderer.setMRT(null);
      quad.render(renderer);
      renderer.setRenderTarget(previous);
      renderer.setMRT(mrt);
      return readBytes(renderer, target, 0);
    });
    return { data: new Uint8ClampedArray(data.buffer, data.byteOffset, data.byteLength), width, height };
  } finally {
    target.dispose();
    material.dispose();
  }
}
