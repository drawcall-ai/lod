# @drawcall/lod

Level of detail for Three.js. Build simplified meshes, baked low-poly meshes, and impostors, then switch between them by on-screen size with smooth dithered fades. Supports individual objects and instanced scenes.

Requires Three.js `WebGPURenderer` (`three/webgpu`).

```sh
npm install @drawcall/lod three
```

Load a model into an existing Three.js scene. Each level loads when the camera needs it, finer ones as the camera approaches. A `Lod` is driven like an `InstancedMesh`: `new Lod(levels)` is one object, `new Lod(levels, count)` draws `count` copies placed with `setMatrixAt`. It draws with the first renderer that renders it:

```ts
import { CachedLodLoader, Lod } from "@drawcall/lod";

const levels = await new CachedLodLoader().loadAsync({
  url: "/models/tree.glb",
  levels: [
    { type: "simplify", ratio: 0.25, maxPixels: 400 },
    { type: "impostor", maxPixels: 120 },
    { type: "empty", maxPixels: 4 },
  ],
});
scene.add(new Lod(levels));
```

Add the [@drawcall/cache](https://github.com/drawcall-ai/cache) Vite plugin to the host. It finds every load in the app's source and builds its levels in Node, during development and `vite build`, so pages read them instead of building them. For procedural assets, pass a `.glts` URL and register a GLTSLoader on the page's loading manager. A `.glts` script can add a `Lod` to its own scene, so that every glts host, instancing it with `loadInstancesAsync`, draws its levels.

Levels can also be built in the page with `buildLevel`, for models known only at run time, and stored anywhere with `encodeLevel` and `decodeLevel`.

Choose derived levels to suit your assets. The [LOD skill](https://github.com/drawcall-ai/lod/blob/main/packages/lod/skills/lod/SKILL.md) covers asset choices, caching, lazy loading, wind, and scene integration. It also ships with the package at `skills/lod/SKILL.md`.

The [city example](https://github.com/drawcall-ai/lod/tree/main/examples/city) demonstrates a large scene with buildings, vegetation, and small props, its ground cover scattered around the camera by a compute pass of its own.
