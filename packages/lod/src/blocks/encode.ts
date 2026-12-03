import type { Encoder } from "gputex";
import type { Renderer } from "three/webgpu";
import type { BlockFormat } from "./index.js";

// Encoding maps to blocks with gputex's compute shaders, on the device of the renderer that draws them.

/** gputex's encoders per device, one per format, each made and compiled at its first encode. */
const encoders = new WeakMap<GPUDevice, Map<BlockFormat, Promise<Encoder>>>();

/**
 * `mips`, a mip chain, as blocks of `format` encoded on `device`, one level each; closes the images. Maps encode one at a
 * time, so a map waiting its turn holds only its images, not their texels on the GPU too.
 */
export async function encodeImages(device: GPUDevice, format: BlockFormat, mips: readonly ImageBitmap[]): Promise<Uint8Array[]> {
  const encoder = await encoderOf(device, format);
  return inOrder(encoder, async () => {
    const chain = upload(device, mips);
    // The copies took the images' texels as they were queued.
    for (const mip of mips) mip.close();
    try {
      const { levels } = await encoder.encodeMipChainFromTexture(chain);
      return levels.map(({ data }) => data);
    } finally {
      chain.destroy();
    }
  });
}

/** `mips` as an RGBA8 texture on `device` that gputex encodes. */
function upload(device: GPUDevice, mips: readonly ImageBitmap[]): GPUTexture {
  const [base] = mips;
  if (!base) throw new Error("@drawcall/lod: a map has no mips");
  const texture = device.createTexture({
    size: [base.width, base.height],
    format: "rgba8unorm",
    mipLevelCount: mips.length,
    usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  mips.forEach((source, mipLevel) => device.queue.copyExternalImageToTexture({ source }, { texture, mipLevel }, [source.width, source.height]));
  return texture;
}

/** Each encoder's encodes, run one at a time: an encoder reads back through staging buffers of its own. */
const queues = new WeakMap<Encoder, Promise<unknown>>();

function inOrder<T>(encoder: Encoder, encode: () => Promise<T>): Promise<T> {
  const next = (queues.get(encoder) ?? Promise.resolve()).then(encode);
  // The queue goes on past a failed encode; its caller has the failure.
  queues.set(
    encoder,
    next.catch(() => {}),
  );
  return next;
}

function encoderOf(device: GPUDevice, format: BlockFormat): Promise<Encoder> {
  let made = encoders.get(device);
  if (!made) encoders.set(device, (made = new Map()));
  let encoder = made.get(format);
  if (!encoder) {
    encoder = import("gputex").then(({ BC7Encoder, ASTC4x4Encoder }) => (format === "bc7" ? new BC7Encoder({ device }) : new ASTC4x4Encoder({ device })));
    made.set(format, encoder);
  }
  return encoder;
}

/** The GPUDevice a WebGPURenderer draws with, which three's backend types leave out. */
export function deviceOf(renderer: Renderer): GPUDevice {
  const device: unknown = Reflect.get(renderer.backend, "device");
  if (!isDevice(device)) throw new Error("@drawcall/lod: maps encode on a WebGPURenderer's device; initialise one with WebGPU");
  return device;
}

const isDevice = (value: unknown): value is GPUDevice => typeof value === "object" && value !== null && "queue" in value && "createComputePipeline" in value;
