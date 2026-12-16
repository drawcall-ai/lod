// The part of Khronos' validator the tests use; it ships no types.
declare module "gltf-validator" {
  export function validateBytes(data: Uint8Array): Promise<{ issues: { messages: { code: string; severity: number }[] } }>;
}
