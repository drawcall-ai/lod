import { Box3, Vector3, type Matrix4, type Object3D } from "three/webgpu";
import { forEachVertex } from "../../source/detail.js";
import { isLight } from "../../three.js";

/** Most rooms an interior may have: six faces each in texture arrays of at most 256 layers. */
const MAX_ROOMS = 42;

/** Share of the smaller box two rooms may overlap by: walls that meet, not rooms inside rooms. */
const OVERLAP = 0.02;

/** A room to bake: its object, where it sits in the source's own space, and whether it is shown. */
export interface Room {
  object: Object3D;
  placement: Matrix4;
  visible: boolean;
}

/**
 * The boxes of `rooms`, in the source's own space: the bounds of what each draws.
 *
 * Lights are refused: wherever the source draws they would be scene lights, so every
 * switch to or from it changes the scene's light count (and recompiles every lit
 * material), and a Lod's templates light nothing. Light baked into the rooms' materials,
 * as a light map, or emissive lamps, shows as it is instead.
 */
export function readBoxes(rooms: readonly Room[]): Box3[] {
  for (const { object } of rooms)
    object.traverse((node) => {
      if (isLight(node))
        throw new Error(
          `bakeMesh: the interior has a light ("${node.name}"); bake the lamps' light into the rooms' materials, as a light map, or give lamps emissive materials`,
        );
    });
  if (rooms.length === 0) throw new Error("bakeMesh: the interior has no rooms (an asset interior's rooms are its scene's children)");
  if (rooms.length > MAX_ROOMS) throw new Error(`bakeMesh: the interior has ${rooms.length} rooms, at most ${MAX_ROOMS} are supported`);
  const name = (i: number) => `${i} ("${rooms[i]?.object.name}")`;
  const boxes = rooms.map(({ object, placement }, i) => {
    const box = new Box3();
    forEachVertex(object, (p) => box.expandByPoint(p.applyMatrix4(placement)));
    if (box.isEmpty()) throw new Error(`bakeMesh: room ${name(i)} of the interior draws nothing`);
    return box;
  });
  boxes.forEach((a, i) =>
    boxes.slice(i + 1).forEach((b, k) => {
      const shared = volume(a.clone().intersect(b));
      if (shared > OVERLAP * Math.min(volume(a), volume(b)))
        throw new Error(`bakeMesh: rooms ${name(i)} and ${name(i + k + 1)} of the interior overlap: each room fills a box of its own`);
    }),
  );
  return boxes;
}

function volume(box: Box3): number {
  if (box.isEmpty()) return 0;
  const { x, y, z } = box.getSize(new Vector3());
  return x * y * z;
}

/**
 * How far behind glass a room may begin: half the thinnest room's smallest side. A wall
 * between glass and room is thinner than any room; a ray that met no room within half a
 * room's size is not looking into one through this glass.
 */
export function windowDepth(boxes: readonly Box3[]): number {
  const size = new Vector3();
  return Math.min(...boxes.map((box) => Math.min(...box.getSize(size).toArray()))) / 2;
}
