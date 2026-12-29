// The city showcase: a 4 × 4 km world from a seed, every kind of content on the levels
// that suit it, a scripted flight from two kilometres up to a ladybird, free flight.
// ?shot hides the overlay (scripts/tour.ts); ?seed=<n> changes the world; ?debug tints
// levels and ?quality=<q> sets Lod.quality from the start; ?terrain=0 leaves the ground
// mesh out (everything still stands where the ground would be; roads and the creek stay).
// ?ratio=<n> overrides the native device pixel ratio.
// ?timing enables GPU timings in the overlay; ?shot enables them too, for scripts/tour.ts.
// ?wind=0 builds vegetation without wind, for a static performance baseline.
// ?fir, ?tree and ?tree=back start paused on a single tree. Compare levels at a fixed pose or scrub for distance.
// ?time=<seconds> opens the tour paused at that point.
// Forests and ground cover are planted on the GPU in the tiles near the camera (world/near-tiles.ts, world/planting.ts).
// window.city exposes the tour and frame measurements to scripts/tour.ts.
import * as THREE from "three/webgpu";
import { Lod, Wind } from "@drawcall/lod";
import { Textures } from "./render/materials.ts";
import { terrain } from "./render/ground.ts";
import { Fly } from "./flight/fly.ts";
import { route } from "./flight/route.ts";
import { Tour } from "./flight/tour.ts";
import { haze } from "./render/haze.ts";
import { Pipeline } from "./render/pipeline.ts";
import { Sun } from "./render/sun/index.ts";
import { loadSky, skyDome } from "./render/sky.ts";
import { diagnostics } from "./diagnostics.ts";
import { Ui } from "./ui.ts";
import { Headset, NEAREST } from "./headset.ts";
import { Corn } from "./world/corn/index.ts";
import { groundCover } from "./world/ground-cover.ts";
import { water } from "./world/creek.ts";
import { houses } from "./world/houses.ts";
import { NearTiles } from "./world/near-tiles.ts";
import { CachedPlanLoader } from "./world/plan/loader.ts";
import { plan } from "./world/plan.ts";
import { manager, scripts } from "./loading.ts";
import { sourceBox } from "./world/bounds.ts";
import { lodOf } from "./world/scatter.ts";
import { props } from "./world/props.ts";
import { roads } from "./world/roads.ts";
import { TerrainMesh } from "./world/terrain-mesh.ts";
import { trees } from "./world/trees.ts";

/** The default seed's plan is cached: planning takes seconds. */
const loadPlan = async (seed: number) => (seed === 7 ? new CachedPlanLoader().loadAsync({ seed: 7 }) : plan(seed));

const params = new URLSearchParams(location.search);
const shot = params.has("shot");
const drawTerrain = params.get("terrain") !== "0";
Lod.debug = params.has("debug");
const quality = params.get("quality") ?? "0.4";
if (!(/^\d+(\.\d+)?$/.test(quality) && Number(quality) >= 0.01 && Number(quality) <= 100)) throw new Error(`quality must be in [0.01, 100], not ${quality}`);
Lod.quality = Number(quality);
const seed = params.get("seed") ?? "7";
if (!(/^\d+$/.test(seed) && Number(seed) < 2 ** 32)) throw new Error(`seed must be a whole number below 2^32, not ${seed}`);
if (shot) document.body.classList.add("shot");
const started = performance.now();
const loadStages: Record<string, number> = {};
const loaded = (name: string) => {
  loadStages[name] = performance.now() - started;
  performance.mark(`city:${name}`);
};

const ui = new Ui();
// Each Lod holds an item on `lodManager` while the levels its view needs arrive: `loading` tells when the first view
// is complete.
const lodManager = new THREE.LoadingManager();
let loading = false;
lodManager.onStart = () => (loading = true);
lodManager.onLoad = () => (loading = false);
manager.onProgress = (_url, loaded, total) => {
  ui.progress(`Loading scene assets (${loaded}/${total})`, (0.85 * loaded) / total);
};

const textures = new Textures(manager);
const camera = new THREE.PerspectiveCamera(50, innerWidth / innerHeight, 0.5, 60000);
const scene = new THREE.Scene();
const ratio = Number(params.get("ratio") ?? devicePixelRatio);
if (!Number.isFinite(ratio) || ratio <= 0) throw new Error("ratio must be a positive finite number");
const pipeline = await Pipeline.create(scene, camera, ratio, shot || params.has("timing"));
const headset = await Headset.find(pipeline.renderer);
loaded("renderer");
// hidden until the world is built: an empty canvas would sit over the page meanwhile
pipeline.canvas.style.visibility = "hidden";
document.body.prepend(pipeline.canvas);

// late afternoon: the sun low in the south-west, raking across the town
const [world, sky] = await Promise.all([loadPlan(Number(seed)), loadSky(manager, pipeline.renderer, 2.4)]);
loaded("plan and sky");
scene.add(skyDome(sky));
scene.environment = sky.environment;
scene.environmentRotation.y = sky.turn;
// The HDRI's sun stands 48° high; lower it to 27° for long shadows and warmer light. Its
// disc in the sky image stays where it was, out of the tour's views.
const sunward = new THREE.Vector3(sky.sun.x, 0, sky.sun.z).normalize().multiplyScalar(Math.cos(0.47)).setY(Math.sin(0.47));
const sun = new Sun(sunward);
sun.light.color.set("#ffe0bc");
sun.light.intensity = sky.irradiance * 1.15;
scene.add(...sun.objects);
scene.fogNode = haze(
  sky.horizon.clone().multiply(new THREE.Color(0.86, 0.92, 1.0)),
  1.7e-4,
  sunward,
  new THREE.Color(1, 0.86, 0.66).multiplyScalar(sky.horizon.r + sky.horizon.g + sky.horizon.b),
);

const land = world.land.colorMap();
const wind = params.get("wind") === "0" ? undefined : new Wind({ direction: [1, 0.35], speed: 0.22, animateShadows: false });
const content = Promise.all([
  houses(world),
  trees(world, pipeline.renderer, wind),
  props(world),
  Corn.build(world),
  groundCover(world, land, camera, pipeline.renderer, wind),
]);
// Let cache discovery start before constructing the ground on this thread.
await new Promise<void>((resolve) => setTimeout(resolve, 0));
const ground = drawTerrain ? new TerrainMesh(world.terrain, terrain(textures, land)) : undefined;
if (ground) {
  // Opaque foliage and buildings can occlude the ground.
  ground.renderOrder = 1;
  scene.add(ground);
}
const streets = roads(textures, world);
const creek = water(world.terrain);
scene.add(streets, creek);

const [buildings, forest, objects, corn, herbage] = await content;
const broadleaf = params.has("tree");
const tree = broadleaf || params.has("fir") ? await scripts.loadAsync(broadleaf ? "/small-tree/index.glts" : "/fir-sapling/index.glts?variant=a") : undefined;
if (tree) {
  tree.position.set(-128, world.terrain.height(-128, -30), -30);
  if (broadleaf) tree.scale.setScalar(2.7);
  forest.add(tree);
  ui.compare(lodOf(tree));
}
loaded("content");
scene.add(buildings, forest, objects, corn, herbage);
if (wind) corn.applyWind(wind);
scene.updateMatrixWorld(true);
scene.matrixWorldAutoUpdate = false;
sun.castBy(scene);
const lods: Lod[] = [];
const nearTiles: NearTiles[] = [];
scene.traverse((object) => {
  if (object instanceof NearTiles) nearTiles.push(object);
  if (!(object instanceof Lod)) return;
  lods.push(object);
  object.manager = lodManager;
  object.addEventListener("levelschange", () => {
    sun.castBy(object);
  });
});
/** The forests and ground cover; corn updates its own tiles. */
const planted = nearTiles.filter((tiles) => tiles !== corn.plants);
const kinds = [
  { name: "houses", roots: [buildings] },
  { name: "trees", roots: [forest] },
  { name: "props", roots: [objects] },
  { name: "corn blocks", roots: corn.blocks.map((block) => block.lod) },
  { name: "corn plants", roots: [...corn.plantLods, corn.hero] },
  { name: "ladybird", roots: [corn.ladybird] },
  { name: "ground cover", roots: [herbage] },
];
/** What scripts can hide, to measure what each costs: the kinds, the terrain, roads and creek. */
const parts = [...kinds, { name: "terrain", roots: ground ? [ground] : [] }, { name: "roads", roots: [streets] }, { name: "creek", roots: [creek] }];

function flight() {
  if (!tree) return route(world, corn.anchors);
  const target = sourceBox(lodOf(tree).levels).getCenter(new THREE.Vector3()).applyMatrix4(tree.matrixWorld);
  const backlit = !broadleaf || params.get("tree") === "back";
  const heading = Math.atan2(-sunward.z, -sunward.x) + (backlit ? 0 : Math.PI);
  const distances = broadleaf ? [12, 19, 48, 300] : [12, 65, 300];
  return distances.map((distance, i) => ({ name: `tree at ${distance} m`, time: i * 10, target, distance, heading, pitch: broadleaf ? 0.065 : 0.06 }));
}
const tour = new Tour(flight());
const start = params.get("time");
const time = Number(start ?? (tree ? 10 : 0));
if (!Number.isFinite(time) || time < 0 || time > tour.duration) throw new Error(`time must be in [0, ${tour.duration}]`);
const playback: { time: number; requested?: number; playing: boolean } = { time, playing: !shot && !tree && start === null };
const fly = new Fly(pipeline.canvas, camera, (at) => at.y - world.terrain.height(at.x, at.z));
ui.bind(
  {
    duration: tour.duration,
    toggle: () => {
      fly.release();
      playback.playing = !playback.playing;
      if (playback.playing && playback.time >= tour.duration) playback.requested = 0;
      return playback.playing;
    },
    seek: (t) => {
      fly.release();
      playback.playing = false;
      playback.requested = t;
    },
  },
  wind,
);

let viewportVersion = 0;
function resize(): void {
  viewportVersion++;
  pipeline.setSize(innerWidth, innerHeight);
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
}
addEventListener("resize", resize);
resize();

let focus = tour.pose(playback.time, camera);
function fitCamera(value: number): void {
  camera.near = THREE.MathUtils.clamp(value * 0.02, NEAREST, 2);
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld();
}

/** How far the nearest surface is at least: the camera's height above the ground, less 80 m for what stands on it. */
function clearance(): number {
  return camera.position.y - world.terrain.height(camera.position.x, camera.position.z) - 80;
}

/**
 * Every live frame advances and renders; a level still loading draws as a loaded coarser one, and nothing draws until
 * the coarsest has loaded.
 */
function frame(dt: number): void {
  if (wind) wind.time += dt;
  playback.time = playback.requested ?? (playback.playing ? Math.min(playback.time + dt, tour.duration) : playback.time);
  playback.requested = undefined;
  playback.playing &&= playback.time < tour.duration;
  focus = fly.touched ? fly.update(dt) : tour.pose(playback.time, camera);
  fitCamera(focus);
  headset?.follow(camera);
  sun.update(camera, focus, clearance());
  // the height Lods choose levels at: a headset's eye's, drawn into its layer, else the canvas's
  const height = pipeline.renderer.getOutputRenderTarget()?.height ?? innerHeight;
  corn.update(camera, height);
  ground?.update(camera, height);
  for (const tiles of planted) tiles.update(camera.position);
  pipeline.render();
}

fitCamera(focus);
sun.update(camera, focus, clearance());
ui.progress("Preparing the first view…", 0.85);
await textures.ready();
loaded("textures");
await pipeline.compile();
loaded("compiled");
// Show the opening view once its visible levels, shadows and planting have settled.
for (;;) {
  const version = viewportVersion;
  await pipeline.step(() => frame(0));
  await pipeline.wait();
  const failed = lods.find((lod) => lod.error !== undefined);
  if (failed) throw failed.error;
  if (version === viewportVersion && !loading && !lods.some((lod) => lod.pending) && nearTiles.every((tiles) => tiles.settled)) break;
}
const loadMs = performance.now() - started;
loaded("first frame");
ui.ready(headset && (() => headset.enter()));
pipeline.canvas.style.visibility = "visible";

let last = performance.now();
let shown = 0;
let frameMs = 16;
/** The live loop: tour or free flight, and the overlay. */
function live(): void {
  const now = performance.now();
  const dt = Math.min((now - last) / 1000, 0.1);
  frameMs += (now - last - frameMs) * 0.1;
  last = now;
  frame(dt);
  if (pipeline.timed) void pipeline.timing();
  if (now - shown < 250) return;
  shown = now;
  ui.showTime(playback.time, playback.playing);
  ui.showStats({ ms: frameMs, gpu: pipeline.gpuMs, ...pipeline.drawn });
}
pipeline.renderer.setAnimationLoop(live);
window.city = diagnostics({
  loadMs,
  loadStages,
  pipeline,
  camera,
  wind,
  tour,
  sun,
  lods,
  nearTiles,
  kinds,
  parts,
  playback,
  frame: () => frame(0),
  resume: () => pipeline.renderer.setAnimationLoop(live),
  seek: (time) => {
    fly.release();
    playback.playing = false;
    playback.requested = undefined;
    playback.time = time;
    focus = tour.pose(time, camera);
    fitCamera(focus);
  },
});
