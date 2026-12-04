import { BoxGeometry, Matrix4, Mesh } from "three/webgpu";
import { expect, it } from "vitest";
import { readBoxes } from "../../../src/baked/interior/rooms.js";

it("reads each room's box where it is placed, and refuses rooms that overlap or draw nothing", () => {
  const room = (x: number) => ({ object: new Mesh(new BoxGeometry(1, 2, 1)), placement: new Matrix4().makeTranslation(x, 1, 0) });
  const boxes = readBoxes([room(-0.5), room(0.5)]);
  expect(boxes.map(({ min, max }) => [...min.toArray(), ...max.toArray()])).toEqual([
    [-1, 0, -0.5, 0, 2, 0.5],
    [0, 0, -0.5, 1, 2, 0.5],
  ]);
  expect(() => readBoxes([room(0), room(0.5)])).toThrow(/overlap/);
  expect(() => readBoxes([])).toThrow(/no rooms/);
  const hidden = room(0);
  hidden.object.visible = false;
  expect(() => readBoxes([hidden])).toThrow(/draws nothing/);
});
