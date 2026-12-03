import * as THREE from "three/webgpu";
import { HDRLoader } from "three/addons/loaders/HDRLoader.js";
import { cameraProjectionMatrix, equirectUV, modelViewMatrix, normalize, positionLocal, texture, vec4 } from "three/tsl";

/** The HDRI split into image-based light without its sun, and the sun as a direction and irradiance. */
interface Sky {
  /** The HDRI as shot, in half floats; only the GPU holds its texels once uploaded. */
  background: THREE.DataTexture;
  /** Prefiltered light: the sky with the sun cut out and a ground below the horizon. */
  environment: THREE.Texture;
  /** Rotation about y applied to background and environment so the sun stands at the requested azimuth. */
  turn: number;
  /** Toward the sun, after the turn. */
  sun: THREE.Vector3;
  /** The sun's irradiance (the directional light's intensity). */
  irradiance: number;
  /** Mean radiance of the sky just above the horizon (linear), the colour distant haze fades to. */
  horizon: THREE.Color;
}

/** Loads public/assets/hdri/sky.hdr (from scripts/fetch-assets.ts) through `manager` and turns it so the sun stands at `azimuth` (radians, atan2(z, x) of the direction toward it). */
export async function loadSky(manager: THREE.LoadingManager, renderer: THREE.Renderer, azimuth: number): Promise<Sky> {
  const background = await new HDRLoader(manager).setDataType(THREE.FloatType).loadAsync("/assets/hdri/sky.hdr");
  background.mapping = THREE.EquirectangularReflectionMapping;
  const { sky, direction, irradiance, horizon } = removeSun(background);
  const pmrem = new THREE.PMREMGenerator(renderer);
  const environment = pmrem.fromEquirectangular(sky).texture;
  pmrem.dispose();
  sky.dispose();
  const turn = Math.atan2(direction.z, direction.x) - azimuth;
  return { background: halfFloat(background), environment, turn, sun: direction.applyAxisAngle(new THREE.Vector3(0, 1, 0), turn), irradiance, horizon };
}

/**
 * The sky's image as a dome around the eye, for a renderer with reversed depth (see Pipeline). three's
 * `scene.background` shades every pixel before the scene draws over most of them, which on a headset costs milliseconds
 * a frame; the dome draws after everything opaque, on the far plane (depth 0), so the depth test leaves it only the
 * pixels nothing else covered.
 */
export function skyDome({ background, turn }: Sky): THREE.Mesh {
  const material = new THREE.NodeMaterial();
  material.name = "sky";
  material.side = THREE.BackSide;
  material.depthWrite = false;
  material.fog = false;
  material.colorNode = texture(background, equirectUV(normalize(positionLocal)));
  // the dome's directions turned as the dome is, wherever the eye is
  const clip = cameraProjectionMatrix.mul(vec4(modelViewMatrix.mul(vec4(positionLocal, 0)).xyz, 1));
  material.vertexNode = vec4(clip.xy, 0, clip.w);
  const dome = new THREE.Mesh(new THREE.SphereGeometry(1, 32, 16), material);
  dome.name = "sky";
  dome.rotation.y = turn;
  dome.frustumCulled = false;
  // the last opaque draw: render order sorts within a group order (see opaqueSort)
  dome.renderOrder = Infinity;
  return dome;
}

/**
 * Splits an equirectangular HDR into sky (pixels clamped to `limit`) and sun: the clamped
 * energy integrated over solid angle is the sun's irradiance, its brightest pixel the direction.
 */
function removeSun(hdr: THREE.DataTexture, limit = 20) {
  const { data, width, height } = hdr.image;
  if (!(data instanceof Float32Array)) throw new Error("expected a float HDR");
  const sky = new Float32Array(data);
  const luminance = (i: number) => 0.2126 * (sky[i] ?? 0) + 0.7152 * (sky[i + 1] ?? 0) + 0.0722 * (sky[i + 2] ?? 0);
  let irradiance = 0;
  let best = 0;
  let at = 0;
  for (let i = 0; i < width * height; i++) {
    const lum = luminance(i * 4);
    if (lum > best) {
      best = lum;
      at = i;
    }
    if (lum <= limit) continue;
    const latitude = (0.5 - (Math.floor(i / width) + 0.5) / height) * Math.PI;
    irradiance += (lum - limit) * ((2 * Math.PI) / width) * (Math.PI / height) * Math.cos(latitude);
    for (let c = 0; c < 3; c++) sky[i * 4 + c] = (sky[i * 4 + c] ?? 0) * (limit / lum);
  }
  // A "puresky" HDRI continues the sky below the horizon, which would light everything from
  // underneath. Replace that half with ground: radiance of a 20 % albedo surface under the
  // sun and the upper sky.
  const direction = equirectDirection(at % width, Math.floor(at / width), width, height);
  let skyIrradiance = 0;
  const horizon = new THREE.Color(0, 0, 0);
  let horizonRows = 0;
  for (let y = 0; y < height / 2; y++) {
    const latitude = (0.5 - (y + 0.5) / height) * Math.PI;
    const nearHorizon = latitude > 0.02 && latitude < 0.1;
    if (nearHorizon) horizonRows++;
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      skyIrradiance += luminance(i) * Math.sin(latitude) * Math.cos(latitude) * ((2 * Math.PI) / width) * (Math.PI / height);
      if (nearHorizon) horizon.add(new THREE.Color(sky[i] ?? 0, sky[i + 1] ?? 0, sky[i + 2] ?? 0));
    }
  }
  if (horizonRows === 0) throw new Error("HDRI too small to sample its horizon");
  horizon.multiplyScalar(1 / (horizonRows * width));
  const ground = (0.2 * (skyIrradiance + irradiance * Math.max(0, direction.y))) / Math.PI;
  // grassland: a muted green
  const tint = [0.85, 1.0, 0.65];
  for (let i = (width * height) / 2; i < width * height; i++) for (let c = 0; c < 3; c++) sky[i * 4 + c] = ground * (tint[c] ?? 1);
  const texture = new THREE.DataTexture(sky, width, height, THREE.RGBAFormat, THREE.FloatType);
  texture.mapping = THREE.EquirectangularReflectionMapping;
  texture.flipY = hdr.flipY;
  texture.needsUpdate = true;
  return { sky: texture, direction, irradiance, horizon };
}

/**
 * `hdr` in half floats, which every GPU filters (filtering floats is optional), its texels freed once uploaded; values
 * past 65504, the sun's core, clamp.
 */
function halfFloat(hdr: THREE.DataTexture): THREE.DataTexture {
  const { data, width, height } = hdr.image;
  if (!(data instanceof Float32Array)) throw new Error("expected a float HDR");
  hdr.image.data = Uint16Array.from(data, (value) => THREE.DataUtils.toHalfFloat(Math.min(value, 65504)));
  hdr.type = THREE.HalfFloatType;
  hdr.onUpdate = () => (hdr.image = { data: null, width, height });
  hdr.needsUpdate = true;
  return hdr;
}

/** three's equirect lookup is u = atan2(z, x) / 2π + 0.5, v = asin(y) / π + 0.5; image rows run top down. */
function equirectDirection(x: number, y: number, width: number, height: number): THREE.Vector3 {
  const azimuth = ((x + 0.5) / width - 0.5) * 2 * Math.PI;
  const latitude = (0.5 - (y + 0.5) / height) * Math.PI;
  return new THREE.Vector3(Math.cos(azimuth) * Math.cos(latitude), Math.sin(latitude), Math.sin(azimuth) * Math.cos(latitude));
}
