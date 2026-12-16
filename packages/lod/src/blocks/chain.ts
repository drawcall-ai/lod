import { at } from "../at.js";
import { own } from "../bytes.js";
import type { Mip } from "../mips.js";

// A map's RGBA8 mip chain on the GPU, for gputex to encode: a decoded map's mips as they are, those the GPU makes of an
// image, each filtered from the one before, an sRGB map's averaged in linear values, as three's mipmaps are, or for a
// cut-out map those that keep its coverage.

/** A decoded map's mips, its images, as an `rgba8unorm` texture on `device`; the caller destroys it. */
export function heldChain(device: GPUDevice, images: readonly ImageBitmap[]): GPUTexture {
  const [base] = images;
  if (!base) throw new Error("@drawcall/lod: a map has no mips");
  const texture = device.createTexture({
    size: [base.width, base.height],
    format: "rgba8unorm",
    mipLevelCount: images.length,
    usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  images.forEach((source, mipLevel) => device.queue.copyExternalImageToTexture({ source }, { texture, mipLevel }, [source.width, source.height]));
  return texture;
}

/**
 * Draws one mip from the mip before: the bilinear sample at a texel's centre averages the 2×2 texels it halves where the
 * side is even, and where it is odd the texels nearest that centre, weighted by distance.
 */
const HALVE = /* wgsl */ `
@group(0) @binding(0) var mips: sampler;
@group(0) @binding(1) var finer: texture_2d<f32>;

struct Corner {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
}

@vertex fn corner(@builtin(vertex_index) index: u32) -> Corner {
  let uv = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
  return Corner(vec4f(uv.x * 2 - 1, 1 - uv.y * 2, 0, 1), uv);
}

@fragment fn halve(at: Corner) -> @location(0) vec4f {
  return textureSampleLevel(finer, mips, at.uv, 0);
}
`;

/** Per device, the pipeline that halves into each view format, made at its first use. */
const pipelines = new WeakMap<GPUDevice, Map<GPUTextureFormat, GPURenderPipeline>>();

/** Per device, the sampler the halving pipelines read with. */
const samplers = new WeakMap<GPUDevice, GPUSampler>();

function halving(device: GPUDevice, format: GPUTextureFormat): GPURenderPipeline {
  let made = pipelines.get(device);
  if (!made) pipelines.set(device, (made = new Map()));
  let pipeline = made.get(format);
  if (!pipeline) {
    const module = device.createShaderModule({ code: HALVE });
    pipeline = device.createRenderPipeline({
      layout: "auto",
      vertex: { module, entryPoint: "corner" },
      fragment: { module, entryPoint: "halve", targets: [{ format }] },
    });
    made.set(format, pipeline);
  }
  return pipeline;
}

/**
 * A source's `image` and the mips the GPU makes of it, down to 1×1, as an `rgba8unorm` texture on `device`, flipped
 * vertically given `flipY`, the colour of an `srgb` one averaged in linear values; the caller destroys it.
 */
export function madeChain(device: GPUDevice, image: ImageBitmap, flipY: boolean, srgb: boolean): GPUTexture {
  const { width, height } = image;
  const count = Math.floor(Math.log2(Math.max(width, height))) + 1;
  const format: GPUTextureFormat = srgb ? "rgba8unorm-srgb" : "rgba8unorm";
  const texture = device.createTexture({
    size: [width, height],
    format: "rgba8unorm",
    viewFormats: srgb ? [format] : [],
    mipLevelCount: count,
    usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  device.queue.copyExternalImageToTexture({ source: image, flipY }, { texture }, [width, height]);
  const pipeline = halving(device, format);
  let sampler = samplers.get(device);
  if (!sampler) samplers.set(device, (sampler = device.createSampler({ minFilter: "linear", magFilter: "linear" })));
  const view = (mip: number) => texture.createView({ format, baseMipLevel: mip, mipLevelCount: 1 });
  const commands = device.createCommandEncoder();
  for (let mip = 1; mip < count; mip++) {
    const pass = commands.beginRenderPass({ colorAttachments: [{ view: view(mip), loadOp: "clear", storeOp: "store" }] });
    pass.setPipeline(pipeline);
    pass.setBindGroup(
      0,
      device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: sampler },
          { binding: 1, resource: view(mip - 1) },
        ],
      }),
    );
    pass.draw(3);
    pass.end();
  }
  device.queue.submit([commands.finish()]);
  return texture;
}

/** `mips`, the base first, as an `rgba8unorm` texture on `device`; the caller destroys it. */
export function writtenChain(device: GPUDevice, mips: Mip[]): GPUTexture {
  const { width, height } = at(mips, 0);
  const texture = device.createTexture({
    size: [width, height],
    format: "rgba8unorm",
    mipLevelCount: mips.length,
    usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  for (const [mipLevel, { data, width, height }] of mips.entries())
    device.queue.writeTexture({ texture, mipLevel }, own(new Uint8Array(data.buffer, data.byteOffset, data.byteLength)), { bytesPerRow: width * 4 }, [
      width,
      height,
    ]);
  return texture;
}
