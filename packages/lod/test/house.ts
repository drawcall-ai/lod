import { BoxGeometry, Group, Mesh, MeshStandardMaterial, PlaneGeometry, type Material } from "three/webgpu";

// A house with a window, and what may show through it, for the tests of what glass shows.

/** A 2 m box with a 1 m window of clear glass in its +z face, blended unless `glass` is given. */
export function house(glass: Material = new MeshStandardMaterial({ color: 0xc8d8e0, roughness: 0.2, transparent: true, opacity: 0.25 })): Group {
  const wall = new MeshStandardMaterial({ color: 0x8a8070, roughness: 0.9 });
  const box = new BoxGeometry(2, 2, 2);
  const index = box.index?.array ?? [];
  // BoxGeometry groups: +x, -x, +y, -y, +z, -z; the +z face gets a hole.
  box.setIndex(box.groups.filter((_, i) => i !== 4).flatMap((g) => Array.from(index.slice(g.start, g.start + g.count)))).clearGroups();
  const group = new Group().add(new Mesh(box, wall));
  for (const [x, y, w, h] of [
    [0, 0.75, 2, 0.5],
    [0, -0.75, 2, 0.5],
    [-0.75, 0, 0.5, 1],
    [0.75, 0, 0.5, 1],
  ] as const)
    group.add(new Mesh(new PlaneGeometry(w, h), wall).translateX(x).translateY(y).translateZ(1));
  group.add(new Mesh(new PlaneGeometry(1, 1), glass).translateZ(0.98));
  return group;
}

/**
 * A wall just behind the window, filling it from every side a bake sees it from, that gives off red light of its own and
 * reflects none.
 */
export const emitting = (): Mesh => new Mesh(new PlaneGeometry(1.8, 1.8), new MeshStandardMaterial({ color: 0x000000, emissive: 0xff2000 })).translateZ(0.7);
