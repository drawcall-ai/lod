import { ExternalTexture, type Renderer, type Texture } from "three/webgpu";
import { at } from "../at.js";
import { deviceOf } from "../levels/renderer.js";

// Encoded maps drop their CPU bytes on upload. Three r187 only exposes the uploaded texture through its backend.
function uploaded(renderer: Renderer, map: Texture): GPUTexture {
  renderer.initTexture(map);
  const backend = renderer.backend;
  const data: unknown = Reflect.apply(Reflect.get(backend, "get"), backend, [map]);
  const texture: unknown = data && typeof data === "object" && Reflect.get(data, "texture");
  if (!isTexture(texture)) throw new Error("Lod: missing uploaded level texture");
  return texture;
}

const isTexture = (value: unknown): value is GPUTexture => typeof value === "object" && value !== null && "createView" in value && "format" in value;

/** One fixed array per map, with the same layer for an asset in every array. */
export function arraysOf(renderer: Renderer, layers: readonly (readonly Texture[])[]): ExternalTexture[] {
  const device = deviceOf(renderer);
  const encoder = device.createCommandEncoder();
  const arrays = at(layers, 0).map((map, i) => {
    const sources = layers.map((layer) => uploaded(renderer, at(layer, i)));
    const { width, height, format, mipLevelCount } = at(sources, 0);
    const array = device.createTexture({
      size: [width, height, layers.length],
      format,
      mipLevelCount,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    // The last mip of BC7 and ASTC still occupies a full 4x4 block.
    const block = format.startsWith("bc7") || format.startsWith("astc") ? 4 : 1;
    sources.forEach((texture, z) => {
      for (let mipLevel = 0; mipLevel < mipLevelCount; mipLevel++) {
        const side = (size: number) => block * Math.ceil(Math.max(1, size >> mipLevel) / block);
        encoder.copyTextureToTexture({ texture, mipLevel }, { texture: array, mipLevel, origin: [0, 0, z] }, [side(width), side(height), 1]);
      }
    });
    const result = new ExternalTexture(array);
    result.isArrayTexture = true;
    result.wrapS = map.wrapS;
    result.wrapT = map.wrapT;
    result.minFilter = map.minFilter;
    result.magFilter = map.magFilter;
    result.anisotropy = map.anisotropy;
    result.addEventListener("dispose", () => array.destroy());
    return result;
  });
  device.queue.submit([encoder.finish()]);
  return arrays;
}
