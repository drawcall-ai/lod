import { RGBA_ASTC_4x4_Format, RGBA_BPTC_Format, type CompressedPixelFormat } from "three/webgpu";

// The GPU block formats maps are drawn as: stored levels' maps are encoded to them when a Lod first draws them. Every
// WebGPU adapter samples one of them: the spec guarantees texture-compression-bc, or texture-compression-etc2 and
// texture-compression-astc together.

export type BlockFormat = "bc7" | "astc";

/** three's format of `format`'s blocks. */
export const threeFormat = (format: BlockFormat): CompressedPixelFormat => (format === "bc7" ? RGBA_BPTC_Format : RGBA_ASTC_4x4_Format);

/**
 * The block format `device` samples: BC7 where it has BC, else ASTC 4x4, which it then has if it was requested with the
 * adapter's compression features, as three requests them.
 */
export const formatOf = (device: GPUDevice): BlockFormat => (device.features.has("texture-compression-bc") ? "bc7" : "astc");
