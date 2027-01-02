---
name: lod
description: Use @drawcall/lod for cached, progressively loaded levels of detail in three.js WebGPURenderer scenes. Covers model and procedural assets, LODs inside .glts assets, mesh simplification, baked meshes, impostors, instanced copies, wind, foliage, asset preparation and capturing fully loaded frames; not WebGLRenderer or skinned animation.
---

# Level of detail with @drawcall/lod

A `CachedLodLoader` turns an asset and a list of cheaper representations into levels, and a `Lod` draws them, driven like three's `InstancedMesh`. This draws many copies of one procedural asset; `positions` holds their places and `scene` is the application's.

```ts
import { LoadingManager, Matrix4 } from "three/webgpu";
import { GLTSLoader } from "@drawcall/glts";
import { CachedLodLoader, Lod } from "@drawcall/lod";

const manager = new LoadingManager();
manager.addHandler(/\.glts$/, new GLTSLoader(manager));
const levels = await new CachedLodLoader(manager).loadAsync({
  url: "/trees/oak.glts?seed=2",
  levels: [
    { type: "impostor", layout: "hemi", maxPixels: 120 },
    { type: "empty", maxPixels: 4 },
  ],
});
const trees = new Lod(levels, positions.length);
const matrix = new Matrix4();
positions.forEach((position, i) => trees.setMatrixAt(i, matrix.makeTranslation(position)));
scene.add(trees);
```

Use one `Lod` per asset, and one per region where an asset spans a large area; Lods made from the same levels share what they loaded. A `Lod` draws with the first `WebGPURenderer` that renders it, on WebGPU only. A second renderer needs levels of its own from another `loadAsync`.

## Choose the levels

Keep the source where the viewer can see detail a cheaper level loses. **Simplify** when fewer triangles keep the silhouette and the source's materials still suit it. **Bake** when a simple mesh holds the shape and textures can carry the surface, such as buildings. Use an **impostor** when a complex silhouette matters but perspective changes within it are small, such as a tree crown. End with an **empty** level once the object can disappear.

Choose each `maxPixels` by looking at the transition in motion, at the intended density: the defaults do not measure visual error. Hold a level with `lod.forceLevel` to compare it with the source at the same pose and light, and check silhouette, gaps, shadows and colour.

Nothing draws until the coarsest level that draws something has loaded, near views included, so its size decides how soon any view appears. End the drawn levels with one sized for the few pixels a far object covers, such as a 16-pixel impostor or a baked shell with a 64² texture.

If the first derived level holds up at the closest reachable view, give it `maxPixels: Infinity`: the source is then never downloaded. An impostor cannot take it. Do the same with `{ type: "simplify", ratio: 1, maxPixels: Infinity }`, the source at full detail, when making the source takes long, such as a script painting maps: it would otherwise run on the page's main thread as the camera comes close.

For a dense crown, try a simplified tree while its branches read individually, then an impostor. For sparse blades with large gaps, a cheap mesh can beat an impostor, whose overlapping cards sample the atlas across the gaps. For dense ground cover, combine near individuals with a baked distant patch.

By default impostors intersect each other correctly, at the cost of shading every overlapping card; `depth: "card"` lets the GPU reject hidden ones early, which pays off in fields of similar plants. Lower `parallax` where motion within the silhouette is imperceptible.

## Bake onto a shell

Give a baked level a `low` shell when you can author a better one than simplification finds: a function, or an asset URL, which resolves relative to the source. For a variant of the same script, repeat the source's whole query plus your own parameter. Author both in one coordinate system, keep the shell within the source's bounds, and drop faces never seen; a shell that is open, such as cards, needs a double-sided material.

A baked level shows what the source shows from outside, glass included, so keep a building's rooms in its source. Lights in the source are not baked: give lamp-lit rooms emissive surfaces or light maps, and daylit rooms occlusion, or they show as bright as an open surface.

## Cache the levels

Add the Vite plugin of the [cache skill](https://github.com/drawcall-ai/cache/blob/main/packages/cache/skills/cache/SKILL.md), which builds every level in Node. It finds loads written as `loadAsync` on `new CachedLodLoader(...)`, or on a variable initialized with one, with a literal request. Deploy the warmed `_cache` directory with the page: a missing level fails the load.

Write asset URLs from the site root. Sources run in Node with WebGPU, the app's public files through their `loadingManager`, image decoding and workers, but without `document`; any other URL, a CDN import included, fails the build. End the workers a source starts when it is disposed, or the build does not exit. For a package imported only by a public script, version the asset URL when the package changes.

Register the source loaders on the loading manager first: a `GLTSLoader` for `.glts`, and a `GLTFLoader` with decoders for Draco or KTX2 models. For procedural geometry in an app module, pass a `source` function instead of a URL; it returns a fresh object, materials and maps at each call, since the loader disposes them.

To serve the app from a sub-path, give the managers of its loaders a URL modifier that maps URLs starting with `/` to the cache's `resolvePublicURL`, keeping their query, and leaves others as they are.

## Adjust and dispose levels

Set shadows and add effects in the loader's `onLevel`, before a level's draws build. Set colours in the source instead: what `onLevel` tints on a mesh, an impostor baked from the source does not show. Levels draw with copies of their materials, so drive later changes through TSL uniforms the copies share, and a custom material class must carry its state in `copy`.

A source material with nodes stores only with `dropNodes: true`; add the nodes back in `onLevel`.

Each mesh and material group is a draw of its own in every pass: merge the parts that switch together where submission dominates.

Dispose a `Lod` when you remove it. Levels from a `CachedLodLoader` free themselves once no Lod uses them; objects you gave a Lod are yours to dispose.

## Place and bound instances

Edit instances as on an `InstancedMesh`. For instances a compute pass writes, assign its storage attribute as `instanceMatrix`, run the pass before rendering the scene, and write a matrix of scale 0 for an instance that should not draw. The CPU cannot read such matrices, so set `boundingBox` or `clusters` yourself; picking and `getLevelAt` do not work on them.

Give a Lod that spans a large area `clusters`: ranges of instances that are culled and choose levels on their own. Without them, one near instance loads the detailed level for the whole Lod's bounds, and broad bounds can load every level. Only instances inside a cluster draw.

`cullDistance` thins instances out towards a distance instead of cutting them off. It does not change which levels load, so let the last drawn level end near `far`. Here `matrices` and `bounds` come from a compute pass.

```ts
grass.cullDistance = { camera, near: 35, far: 60 };
grass.instanceMatrix = matrices;
grass.boundingBox = bounds;
```

## Foliage and wind

Draw leaves, grass and other thin plant parts with `Foliage`, or turn a loaded model's cut-outs into it with `foliageModel`, in the source, before levels are built from it. It keeps distant leaves from thinning out and lets sunlight through them, and impostors are lit alike. Leave bark and cut-outs that are not leaves alone. Its cut-outs need a multisampled target to look smooth.

Fill a cut-out's transparent texels with the mean colour of its opaque ones, in a format that keeps colour under zero alpha, such as PNG but not lossy WebP: left dark, they darken distant leaves.

Apply one shared `Wind` to the Lods of a scene before their first render, and set `wind.time` to the elapsed seconds once per frame, before rendering. The sway is still at the source's lowest point: set `anchorY` to the ground for a plant with roots below it, and to the top for what hangs. If shadow maps refresh too rarely to follow the sway, use `animateShadows: false`.

## Build levels without the cache

For models known only at run time, such as a user's upload, build levels in the page. Baking takes GPU time a running scene notices: do it behind a loading screen, all at once so that the builds share their GPU device, or keep the results with `encodeLevel` and `decodeLevel`. A stored impostor suits GPUs with its block `format`, so files made for other machines need one of each. Here `model` is a loaded object.

```ts
import { Group } from "three/webgpu";
import { Lod, buildLevel } from "@drawcall/lod";

const [near, far] = await Promise.all([buildLevel(model, { type: "simplify", ratio: 0.3 }), buildLevel(model, { type: "impostor", resolution: 128 })]);
scene.add(new Lod([{ object: model }, { object: near, maxPixels: 400 }, { object: far }, { object: new Group(), maxPixels: 4 }]));
```

A level can also be any object of static meshes, or a `load` function with the `box` its object will fill. For detail another system draws, leave level 0 empty and ask `lod.getLevelAt(index, camera)` where to draw it.

## Give a .glts asset its own levels

A `.glts` script can add a `Lod` to its scene, so that every host draws its levels without knowing of them. Keep the detailed asset in a script of its own, and follow the [GLTS skill](https://github.com/drawcall-ai/glts/blob/main/packages/glts/skills/glts/SKILL.md) for hosts that instance it. Setting the Lod's `manager` lets a host wait for the levels its cameras need.

```ts
import { gltsLoader, loadingManager, onDispose, scene } from "@drawcall/glts";
import { CachedLodLoader, Lod } from "@drawcall/lod";

loadingManager.addHandler(/\.glts$/i, gltsLoader);
const levels = await new CachedLodLoader(loadingManager).loadAsync({
  url: "./model.glts",
  levels: [
    { type: "baked", low: "./exterior.glts", textureSize: 512, maxPixels: Infinity },
    { type: "baked", low: "./exterior.glts", textureSize: 64, maxPixels: 24 },
  ],
});
const lod = new Lod(levels);
lod.manager = loadingManager;
scene.add(lod);
onDispose(() => lod.dispose());
```

## Capture a complete frame

Levels load inside renders, as cameras come to need them, so render until the visible Lods, `lods` here, are complete. A failed load ends the wait; check for it.

```ts
do {
  renderer.render(scene, camera);
  await new Promise(requestAnimationFrame);
} while (lods.some((lod) => lod.pending));
const failed = lods.find((lod) => lod.error);
if (failed) throw failed.error;
```

## Prepare assets and measure

Ship textures sized to their on-screen use: they download and decode at full size, so variants that each carry their own 2048² maps delay close views. Prefer instance colours to separately textured variants. Filter every texture linearly; three's `DataTexture` defaults to nearest, which can fail the compilation of other levels.

Draw surfaces solid where you can, without `alphaTest`, `alphaHash`, `alphaToCoverage` or a `maskNode`: the GPU then skips shading what they hide from each other, which pays off most in dense scenes. Where the mesh itself models the outline of its leaves, clear their cut-out in `onLevel`.

Judge performance on the complete scene in motion, after its levels have loaded: hiding foliage exposes what it covers. If shadows dominate, turn off `castShadow` for the levels whose shadow is not missed.
