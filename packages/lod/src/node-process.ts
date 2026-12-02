/**
 * Whether this runs in Node, as the cache plugin builds levels there.
 */
export const inNode = typeof process !== "undefined" && process.versions?.node !== undefined;
