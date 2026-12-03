import type { Encoder } from "gputex";
import type { Renderer } from "three/webgpu";
import type { BlockFormat } from "./index.js";

// Encoding maps to blocks with gputex's compute shaders, on the device of the renderer that draws them.

/**
 * Each device's encodes to each format: its gputex encoder, made and compiled at the first, the queue they run in one at
 * a time, as an encoder reads back through staging buffers of its own, and how many wait in it.
 */
interface Turns {
  encoder: Promise<Encoder>;
  queue: Promise<unknown>;
  waiting: number;
}

const turns = new WeakMap<GPUDevice, Map<BlockFormat, Turns>>();

/**
 * Run `job` in its turn among `device`'s encodes to `format`, which run one at a time, so that only one map's texels
 * are decoded at once however many maps wait; `job` encodes a mip chain of images with the encode it is given.
 */
export async function encodeInTurn<T>(
  device: GPUDevice,
  format: BlockFormat,
  job: (encode: (mips: readonly ImageBitmap[]) => Promise<Uint8Array[]>) => Promise<T>,
): Promise<T> {
  const made = turns.get(device) ?? new Map<BlockFormat, Turns>();
  turns.set(device, made);
  const own = made.get(format) ?? { encoder: newEncoder(device, format), queue: Promise.resolve(), waiting: 0 };
  made.set(format, own);
  own.waiting++;
  const turn = own.queue.then(async () => {
    const encoder = await own.encoder;
    return job((mips) => encodeChain(device, encoder, mips));
  });
  // The queue goes on past a failed encode; its caller has the failure.
  own.queue = turn.catch(() => {});
  try {
    return await turn;
  } finally {
    // An encoder keeps buffers the size of the largest map it encoded: once no map waits, it goes, and they with it.
    if (--own.waiting === 0) {
      made.delete(format);
      // An encoder that could not be made failed the encodes that waited for it.
      void own.encoder.then((encoder) => encoder.destroy()).catch(() => {});
    }
  }
}

/** `mips`, a mip chain, as blocks encoded by `encoder`, one level each, through an RGBA8 texture on `device`. */
async function encodeChain(device: GPUDevice, encoder: Encoder, mips: readonly ImageBitmap[]): Promise<Uint8Array[]> {
  const [base] = mips;
  if (!base) throw new Error("@drawcall/lod: a map has no mips");
  const chain = device.createTexture({
    size: [base.width, base.height],
    format: "rgba8unorm",
    mipLevelCount: mips.length,
    usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  try {
    mips.forEach((source, mipLevel) => device.queue.copyExternalImageToTexture({ source }, { texture: chain, mipLevel }, [source.width, source.height]));
    const { levels } = await encoder.encodeMipChainFromTexture(chain);
    return levels.map(({ data }) => data);
  } finally {
    chain.destroy();
  }
}

/** A gputex encoder to `format` on `device`. */
const newEncoder = (device: GPUDevice, format: BlockFormat): Promise<Encoder> =>
  import("gputex").then(({ BC7Encoder, ASTC4x4Encoder }) => (format === "bc7" ? new BC7Encoder({ device }) : new ASTC4x4Encoder({ device })));

/** The GPUDevice a WebGPURenderer draws with, which three's backend types leave out. */
export function deviceOf(renderer: Renderer): GPUDevice {
  const device: unknown = Reflect.get(renderer.backend, "device");
  if (!isDevice(device)) throw new Error("@drawcall/lod: maps encode on a WebGPURenderer's device; initialise one with WebGPU");
  return device;
}

const isDevice = (value: unknown): value is GPUDevice => typeof value === "object" && value !== null && "queue" in value && "createComputePipeline" in value;
