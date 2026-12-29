import type { SortInputs } from "./sort.js";

/** The values something last ran with, written again in place each time it may run, telling whether any differs. */
export class Key {
  private readonly values: number[] = [];
  private length = 0;
  private dirty = false;

  /** Ignore camera motion when every cluster is inside and it cannot change the chosen levels. */
  changed({ view, version, onlyLevel, frustum, eye, scale, ortho, levels, cull, source, loaded, before, progress, reach }: SortInputs): boolean {
    this.length = 0;
    this.dirty = false;
    const inside = view.inside && !cull;
    const fixed = inside && onlyLevel !== 0;
    const moving = !inside || !ortho;
    this.put(fixed ? 0 : moving ? 1 : 2)
      .put(version)
      .put(view.ranges.length);
    for (const value of view.ranges) this.put(value);
    if (fixed) this.put(onlyLevel);
    else {
      if (!view.inside) {
        for (const { normal, constant } of frustum.planes) this.put(normal.x).put(normal.y).put(normal.z).put(constant);
      }
      if (moving) this.put(eye.x).put(eye.y).put(eye.z);
      this.put(scale).put(Number(ortho));
      this.put(levels.count).put(levels.empty).put(levels.coarsest).put(levels.forced).put(levels.fades);
      for (const pixels of levels.maxPixels) this.put(pixels);
      this.put(Number(cull !== null));
      if (cull) this.put(cull.eye.x).put(cull.eye.y).put(cull.eye.z).put(cull.near).put(cull.far).put(Number(cull.survivors));
      this.put(source.center.x).put(source.center.y).put(source.center.z).put(source.radius);
      this.put(loaded).put(before).put(progress).put(reach);
    }
    const changed = this.dirty || this.length !== this.values.length;
    this.values.length = this.length;
    return changed;
  }

  private put(value: number): this {
    if (this.values[this.length] !== value) {
      this.values[this.length] = value;
      this.dirty = true;
    }
    this.length++;
    return this;
  }
}
