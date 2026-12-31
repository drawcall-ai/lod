import { InstancedBufferAttribute } from "three/webgpu";
import { expect, it } from "vitest";
import { Mirror } from "../../src/instanced/mirror.js";

it.each([16, 3])("holds one range for edits of %i floats per instance waiting for an upload", (itemSize) => {
  const source = new InstancedBufferAttribute(new Float32Array(4 * itemSize), itemSize);
  const mirror = new Mirror(source);
  const { attribute } = mirror;
  const edit = (...instances: number[]) => {
    for (const i of instances) source.setX(i, source.getX(i) + 1).addUpdateRange(i * itemSize, itemSize);
    source.needsUpdate = true;
    mirror.refresh(false);
  };
  const one = (i: number) => ({ start: i * attribute.itemSize, count: attribute.itemSize });
  const all = { start: 0, count: attribute.array.length };
  edit(1, 3);
  expect(attribute.updateRanges).toEqual([one(1), one(3)]);
  for (const instances of [[2], [], [0]]) {
    edit(...instances);
    expect(attribute.updateRanges).toEqual([all]);
  }
  expect([0, 1, 2, 3].map((i) => attribute.getX(i))).toEqual([1, 1, 1, 1]);
  attribute.clearUpdateRanges();
  edit(2);
  expect(attribute.updateRanges).toEqual([one(2)]);
});
