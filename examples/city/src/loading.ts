import { resolvePublicURL } from "@drawcall/cache";
import { GLTSLoader } from "@drawcall/glts";
import * as THREE from "three/webgpu";

/**
 * The page's loading manager, which loads .glts sources with `scripts`. It serves the app's root-absolute paths, such as
 * `/fern/index.glts`, as @drawcall/cache's public file URLs, below Vite's base; the GLTS scripts' managers resolve
 * through it too. A manager of its own, not three's default: the loaders the cache plugin runs in Node load with the
 * default one, at paths without the base.
 */
export const manager = new THREE.LoadingManager();
manager.setURLModifier((url) => {
  if (!url.startsWith("/")) return url;
  const { pathname, search, hash } = new URL(url, location.origin);
  return resolvePublicURL(pathname) + search + hash;
});
export const scripts = new GLTSLoader(manager);
manager.addHandler(/\.glts$/, scripts);
import.meta.hot?.dispose(() => scripts.dispose());
