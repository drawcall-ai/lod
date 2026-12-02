/**
 * Whether this runs in Node, as the cache plugin builds levels there. The Worker @drawcall/webgpu installs there
 * runs classic workers only: work runs in Node's worker threads or on the calling thread.
 */
export const inNode = typeof process !== "undefined" && process.versions?.node !== undefined;
