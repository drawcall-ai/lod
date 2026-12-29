import type { Camera, Renderer } from "three/webgpu";
import type { Lod } from "../lod.js";
import type { Group, GroupDraw, Member } from "./group.js";
import type { SortPasses } from "./update.js";

export type Pass = SortPasses["update"];
export interface Batch {
  renderer: Renderer;
  call: number;
  lods: Set<Lod>;
  groups: Map<Group, { draw: GroupDraw; visible: Set<Member> }>;
}

// Three projects the Lods before drawing any of them. A nested shadow render advances render.calls,
// so compare it only during projection. Each camera keeps its own batch until its first draw.
const batches = new WeakMap<Camera, Batch>();

export function collect(renderer: Renderer, camera: Camera, lod: Lod): Batch {
  let batch = batches.get(camera);
  const call = renderer.info.render.calls;
  if (!batch || batch.renderer !== renderer || batch.call !== call) {
    if (batch) finish(camera, batch);
    const next: Batch = { renderer, call, lods: new Set(), groups: new Map() };
    batches.set(camera, next);
    batch = next;
    // A render can end without drawing any of the projected meshes.
    queueMicrotask(() => {
      if (batches.get(camera) === next) finish(camera, next);
    });
  }
  batch.lods.add(lod);
  return batch;
}

/** Three has captured its render list. Leave individual meshes ready for manual updates and shadow passes. */
function finish(camera: Camera, batch: Batch) {
  batches.delete(camera);
  for (const { draw, visible } of batch.groups.values()) {
    draw.proxy.removeFromParent();
    for (const { mesh } of visible) mesh.visible = true;
  }
}

/** A manual update or a sort made due after projection runs at its own draw. */
export function take(camera: Camera, lod: Lod): Batch | undefined {
  const batch = batches.get(camera);
  if (!lod.autoUpdate || !batch?.lods.has(lod)) return;
  finish(camera, batch);
  return batch;
}
