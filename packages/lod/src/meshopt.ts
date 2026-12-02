import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";
import { inNode } from "./node-process.js";

/**
 * Whether the decoder's workers were started. useWorkers starts no second set, but each call rebuilds the workers'
 * source (the whole decoder WASM as text) into a new Blob; decodes ask for the decoder often (codec/mesh.ts), so it
 * is started once.
 */
let workers = false;

/**
 * three's meshopt decoder, process-wide as three's own is, which decodes in two workers from the first use on:
 * sources' glTF buffers and mesh caches. In Node it decodes on the calling thread, as its workers would never end and
 * would keep Node running.
 */
export function meshoptDecoder(): typeof MeshoptDecoder {
  if (!workers && !inNode && MeshoptDecoder.supported && typeof Worker !== "undefined") {
    MeshoptDecoder.useWorkers(2);
    workers = true;
  }
  return MeshoptDecoder;
}
