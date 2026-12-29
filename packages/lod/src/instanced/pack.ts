import { Matrix4, StorageBufferAttribute, StorageInstancedBufferAttribute, type Camera } from "three/webgpu";
import { Fn, If, Return, atomicAdd, atomicStore, instanceIndex, storage, uint, uniform, vec4 } from "three/tsl";
import { white, type InstanceSlots, type DrawnInstances } from "../levels/fade.js";
import { at } from "../at.js";
import { argsBuffer, DRAW_BYTES } from "./rows.js";
import type { Pass } from "./batch.js";
import { isLod, isStorageInstanced } from "../three.js";
import type { Member } from "./group.js";

/** A group's draw buffers. Cards append to one quad draw. Each baked geometry has its own fixed range. */
export function pack(assets: Member[][], cards: boolean) {
  const capacity = assets.flat().reduce((sum, m) => sum + m.capacity, 0);
  const instances: DrawnInstances = {
    matrices: new StorageInstancedBufferAttribute(capacity, 16),
    colors: new StorageInstancedBufferAttribute(capacity * 2, 4),
  };
  const draws = cards ? 1 : assets.length;
  const args = argsBuffer(draws);
  const output = storage(args, "uint", 0).toAtomic();
  const matrices = storage(instances.matrices, "mat4", 0);
  const colors = storage(instances.colors, "vec4", 0);
  const clear = Fn(() => {
    atomicStore(output.element(instanceIndex.mul(5).add(1)), uint(0));
  })().compute(draws);
  let base = 0;
  let start = 0;
  // One indirect record per geometry. All copies of an asset append into the same range.
  const passes = new Map<Member, ReturnType<typeof pass>>();
  assets.forEach((copies, layer) => {
    const count = at(copies, 0).mesh.geometry.index?.count ?? 0;
    const row = cards ? 0 : layer * 5;
    args.array.set([count, 0, start, 0, base], row);
    const first = base;
    for (const member of copies) {
      passes.set(member, pass(member, layer, row, first));
      if (!cards) base += member.capacity;
    }
    if (!cards) start += count;
  });
  function pass(member: Member, layer: number, row: number, base: number) {
    const { mesh, inputs, capacity, offset } = member;
    const first = uniform(base, "uint");
    const counter = uniform(row + 1, "uint");
    const id = uniform(layer);
    const world = uniform(new Matrix4());
    const from = uniform(0, "uint");
    const colored = uniform(0, "uint");

    // Five input bindings and three outputs fit WebGPU’s eight storage buffers per stage.
    const source = storage(args, "uint", 0).toReadOnly();
    const indices = storage(new StorageBufferAttribute(1, 1), "uint", 0).toReadOnly();
    const fades = storage(new StorageBufferAttribute(1, 1), "float", 0).toReadOnly();
    const transforms = storage(inputs.instances.matrices, "mat4", 0).toReadOnly();
    const tints = storage(inputs.instances.colors, "vec4", 0).toReadOnly();
    const node = Fn(() => {
      const k = instanceIndex;
      const n = source.element(from.add(1)).toVar();
      If(k.greaterThanEqual(n), () => void Return());
      const slot = source.element(from.add(4)).add(k).toVar();
      const index = indices.element(slot).toVar();
      const dest = atomicAdd(output.element(counter), uint(1)).add(first).toVar();
      matrices.element(dest).assign(world.mul(transforms.element(index)));
      const rgb = tints.element(index.mul(colored)).xyz;
      colors.element(dest.mul(2)).assign(vec4(rgb, fades.element(slot)));
      colors.element(dest.mul(2).add(1)).assign(vec4(id, 0, 0, 0));
    })().compute(capacity);
    let previous: InstanceSlots | null = null;
    return {
      node,

      point(camera: Camera, visible: boolean) {
        if (!visible) {
          const removed = previous !== null;
          previous = null;
          return removed;
        }

        const slots = inputs.slots(camera);
        const draw = offset();
        if (!slots || draw === null) throw new Error("Lod: grouped level has no camera draw");
        const owner = mesh.parent;
        const dynamic = owner && isLod(owner) && owner.instanceColor && isStorageInstanced(owner.instanceColor);
        if (!dynamic && previous === slots && world.value.equals(mesh.matrixWorld)) return false;
        previous = slots;
        world.value.copy(mesh.matrixWorld);
        source.value = slots.args;
        from.value = draw / 4;
        indices.value = slots.indices;
        fades.value = slots.fades;
        transforms.value = inputs.instances.matrices;
        tints.value = inputs.instances.colors;
        colored.value = Number(inputs.instances.colors !== white);
        return true;
      },
      get active() {
        return previous !== null;
      },
    };
  }
  let valid = false;
  function prepare(camera: Camera, visible: Set<Member>, nodes: Pass[]) {
    let changed = false;
    for (const [member, pass] of passes) if (pass.point(camera, visible.has(member))) changed = true;
    if (valid && !changed) return;
    valid = false;
    nodes.push(clear);
    for (const pass of passes.values()) if (pass.active) nodes.push(pass.node);
  }
  return {
    instances,
    args,
    offsets: draws === 1 ? 0 : assets.map((_, i) => i * DRAW_BYTES),
    prepare,
    submitted() {
      valid = true;
      for (const buffer of [instances.colors, instances.matrices]) if (buffer.array.length) buffer.array = new Float32Array(0);
    },
    passes,
    dispose() {
      args.dispose();
      clear.dispose();
      for (const { node } of passes.values()) node.dispose();
    },
  };
}
