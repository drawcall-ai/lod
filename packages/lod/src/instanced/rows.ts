import { StorageBufferAttribute } from "three/webgpu";
import { MAX_LEVELS } from "../levels/draw.js";

// What a Lod sorts by for one camera, as the sort reads it (see update.ts): its row, of u32s and of f32s, and
// after the row's u32s, in their buffer, the blocks of instances it sorts.

/** The instance lists of a camera: per level, that of its settled instances, then that of its fading ones. */
export const LISTS = MAX_LEVELS * 2;

/** vec4s of the row's u32s and of its f32s. */
const INT_ROW = 12;
const FLOAT_ROW = 12;

/**
 * Where each vec4 of the row lies. Of its u32s (`INTS_AT`): `levels`, the level count, the coarsest level and the forced
 * level as `forcedWord` writes it; `masks`, the levels that draw nothing, whether they fade (1 or 0), those loaded and
 * those loaded before; `flags`, whether the camera is orthographic and cullDistance is set (1 or 0); `starts`, per list
 * (see `LISTS`) its first slot; `draws`, per list its first indirect draw, which the next list's follow, and after the
 * last list where its draws end.
 * Of its f32s (`FLOATS_AT`): maxPixels of levels 0 to 3 and 4 to 7, the camera in the Lod's space (eye and pixels per
 * unit of subtense, or of size, ortho), one instance's source sphere, the arrival's progress, the reach of every level
 * and its sway, cullDistance's near and far, cullDistance's camera, and the frustum's six planes.
 */
export const INTS_AT = { levels: 0, masks: 1, flags: 2, starts: 3, draws: 7 } as const;
export const FLOATS_AT = { low: 0, high: 1, eye: 2, source: 3, values: 4, cullEye: 5, planes: 6 } as const;

/** The forced level as the row holds it: one more, so that 0 is none (-1). */
export const forcedWord = (forced: number) => forced + 1;

/** Where the blocks start among the u32s: `BLOCK_WORDS` per block, its first instance and its range's end. */
export const BLOCKS_AT = INT_ROW * 4;
export const BLOCK_WORDS = 2;

/** The row's u32s and room for `blocks` blocks, one at least. */
export const wordsBuffer = (blocks: number) => new StorageBufferAttribute(new Uint32Array(BLOCKS_AT + Math.max(blocks, 1) * BLOCK_WORDS), 1);
export const floatsBuffer = () => new StorageBufferAttribute(new Float32Array(FLOAT_ROW * 4), 4);
