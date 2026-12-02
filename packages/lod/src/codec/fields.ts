// Validated reads of a mesh file's metadata, which fail the decode (`fail`), and the encode's refusal (`refuse`).

/** Fail a decode: the file is not what `encodeMeshAsync` writes. */
export function fail(reason: string, cause?: unknown): never {
  throw new Error(`Invalid mesh file (${reason})`, { cause });
}

/** Fail an encode: the hierarchy holds what a mesh file cannot store. */
export function refuse(reason: string): never {
  throw new Error(`@drawcall/lod: cannot store ${reason}`);
}
export function record(value: unknown): Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) fail("expected object");
  return Object.fromEntries(Object.entries(value));
}
export function list(value: unknown): unknown[] {
  return Array.isArray(value) ? value : fail("expected array");
}
export function string(value: unknown): string {
  return typeof value === "string" ? value : fail("expected string");
}
export function boolean(value: unknown): boolean {
  return typeof value === "boolean" ? value : fail("expected boolean");
}
export function number(value: unknown): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fail("expected finite number");
}
export function integer(value: unknown): number {
  const result = number(value);
  return Number.isSafeInteger(result) && result >= 0 ? result : fail("expected nonnegative integer");
}
export function numbers(value: unknown, count: number): number[] {
  const values = list(value);
  if (values.length !== count) fail(`expected ${count} numbers`);
  return values.map(number);
}
/** File `index` of `files`. */
export const file = (files: readonly Uint8Array[], index: unknown): Uint8Array => files[integer(index)] ?? fail("missing file");
