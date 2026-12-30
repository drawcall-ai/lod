import { StorageInstancedBufferAttribute, type InstancedBufferAttribute } from "three/webgpu";

/**
 * The storage attribute the GPU reads one of a Lod's CPU attributes through, uploading what the app marks changed in it,
 * as three uploads an InstancedMesh's: binding the app's own attribute through storage() would flag it as a storage
 * attribute, which three then pads (an RGB colour to four floats) and treats as one wherever else the app draws it. It
 * takes and clears the source's update ranges, so an InstancedMesh also drawing the source uploads it whole.
 *
 * Matrices are read from the source's own array; RGB colours are copied into one padded to the four floats a storage
 * colour holds.
 */
export class Mirror {
  readonly attribute: StorageInstancedBufferAttribute;
  /** The source's version it last took in. */
  private version: number;

  constructor(private readonly source: InstancedBufferAttribute) {
    const { array, count, itemSize } = source;
    const floats = itemSize === 3 ? 4 : itemSize;
    // No instances still take room for one: WebGPU binds no empty buffer, and a level compiles before any are added.
    const own = itemSize === 3 || count === 0;
    this.attribute = new StorageInstancedBufferAttribute(own ? new Float32Array(Math.max(count, 1) * floats) : array, floats);
    if (itemSize === 3) this.pad(0, count);
    this.version = source.version;
  }

  /**
   * Take in the source's edits: all of it while `whole`, before the GPU first holds it, else the instances of the ranges
   * the app marked changed, all of it without any. Whether it changed.
   */
  refresh(whole: boolean): boolean {
    const { source, attribute } = this;
    if (!whole && source.version === this.version) return false;
    this.version = source.version;
    // Ranges still waiting for an upload, as while the Lod is off screen, become one of it all rather than pile up.
    const waiting = attribute.updateRanges.length > 0;
    const ranges = !whole && source.updateRanges.length > 0 ? source.updateRanges : [{ start: 0, count: source.array.length }];
    for (const { start, count } of ranges) {
      const first = Math.floor(start / source.itemSize);
      const end = Math.min(Math.ceil((start + count) / source.itemSize), source.count);
      if (source.itemSize === 3) this.pad(first, end);
      attribute.addUpdateRange(first * attribute.itemSize, (end - first) * attribute.itemSize);
    }
    if (waiting) {
      attribute.clearUpdateRanges();
      attribute.addUpdateRange(0, attribute.array.length);
    }
    // Making the GPU's buffer uploads all of it but keeps the ranges, which would go up again with the next edit.
    if (whole) attribute.clearUpdateRanges();
    source.clearUpdateRanges();
    attribute.needsUpdate = true;
    return true;
  }

  dispose(): void {
    this.attribute.dispose();
  }

  /** Copy the colours of instances `first` to `end` (exclusive), white's alpha padding them. */
  private pad(first: number, end: number): void {
    const from = this.source.array;
    const to = this.attribute.array;
    for (let i = first; i < end; i++) {
      to[i * 4] = from[i * 3] ?? 0;
      to[i * 4 + 1] = from[i * 3 + 1] ?? 0;
      to[i * 4 + 2] = from[i * 3 + 2] ?? 0;
      to[i * 4 + 3] = 1;
    }
  }
}
