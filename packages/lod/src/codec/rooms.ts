import {
  Box3,
  ClampToEdgeWrapping,
  DataArrayTexture,
  DataTexture,
  HalfFloatType,
  LinearFilter,
  LinearMipmapLinearFilter,
  NoColorSpace,
  RGBAFormat,
  RGFormat,
  SRGBColorSpace,
  UnsignedByteType,
  UVMapping,
  Vector3,
  type Texture,
} from "three/webgpu";
import type { Rooms } from "../baked/interior/material.js";
import { boolean, fail, file, integer, list, number, numbers, record, refuse } from "./fields.js";

// A baked interior's rooms in a mesh file: their boxes, and their data textures exactly, as pixels and mips: bytes, or
// half floats.

/** Add the textures of `rooms` to `files`; returns the rooms' metadata. */
export function writeRooms(rooms: Rooms, files: Uint8Array[]) {
  return {
    boxes: rooms.boxes.map((box) => [...box.min.toArray(), ...box.max.toArray()]),
    span: rooms.span,
    windows: writeTexture(rooms.windows, files),
    response: writeTexture(rooms.response, files),
    glow: rooms.glow && writeTexture(rooms.glow, files),
  };
}

/** The rooms `writeRooms` wrote, as `value` describes them. */
export function readRooms(value: unknown, files: readonly Uint8Array[]): Rooms {
  const meta = record(value);
  const boxes = list(meta.boxes).map((value) => {
    const box = numbers(value, 6);
    const result = new Box3(new Vector3().fromArray(box), new Vector3().fromArray(box, 3));
    if (result.isEmpty()) fail("empty room");
    return result;
  });
  if (!boxes.length) fail("missing room boxes");
  const response = readTexture(meta.response, files, true);
  const glow = meta.glow === null ? null : readTexture(meta.glow, files, true);
  if (response.image.depth !== boxes.length * 6 || (glow && glow.image.depth !== response.image.depth)) fail("room texture layer count");
  const windows = readTexture(meta.windows, files, false);
  const span = number(meta.span);
  if (span <= 0) fail("invalid room span");
  return { boxes, span, response, glow, windows };
}

/** Add `texture`'s pixels and mips to `files`; returns its metadata. Only the settings a bake makes are accepted. */
function writeTexture(texture: Texture, files: Uint8Array[]) {
  if (!(texture instanceof DataTexture) && !(texture instanceof DataArrayTexture)) refuse("a room texture that is no data texture");
  const image: unknown = texture.image;
  const base = record(image);
  const width = integer(base.width),
    height = integer(base.height);
  const depth = texture instanceof DataArrayTexture ? integer(base.depth) : 1;
  if (
    (texture.type !== UnsignedByteType && texture.type !== HalfFloatType) ||
    (texture.type === HalfFloatType && texture.format !== RGBAFormat) ||
    (texture.format !== RGBAFormat && texture.format !== RGFormat) ||
    texture.minFilter !== LinearMipmapLinearFilter ||
    texture.magFilter !== LinearFilter ||
    texture.wrapS !== ClampToEdgeWrapping ||
    texture.wrapT !== ClampToEdgeWrapping ||
    texture.flipY ||
    texture.premultiplyAlpha ||
    texture.channel !== 0 ||
    texture.mapping !== UVMapping ||
    texture.internalFormat !== null ||
    !texture.matrixAutoUpdate ||
    texture.offset.x !== 0 ||
    texture.offset.y !== 0 ||
    texture.repeat.x !== 1 ||
    texture.repeat.y !== 1 ||
    texture.rotation !== 0 ||
    (texture.colorSpace !== SRGBColorSpace && texture.colorSpace !== NoColorSpace) ||
    (texture.type === HalfFloatType && texture.colorSpace === SRGBColorSpace)
  )
    refuse("a room texture with settings no bake makes");
  const channels = texture.format === RGFormat ? 2 : 4;
  const half = texture.type === HalfFloatType;
  const pixels = (value: unknown, width: number, height: number) => {
    if (!(value instanceof (half ? Uint16Array : Uint8Array)) || value.length !== width * height * depth * channels)
      refuse("room texture pixels that do not fill it");
    return files.push(new Uint8Array(value.buffer, value.byteOffset, value.byteLength)) - 1;
  };
  const mips = texture.mipmaps.map((value, index) => {
    const mip = record(value);
    const w = integer(mip.width),
      h = integer(mip.height);
    if (w !== Math.max(1, width >> index) || h !== Math.max(1, height >> index)) refuse("a room texture mip of the wrong size");
    return pixels(mip.data, w, h);
  });
  return {
    width,
    height,
    depth,
    channels,
    half,
    srgb: texture.colorSpace === SRGBColorSpace,
    anisotropy: texture.anisotropy,
    generateMipmaps: texture.generateMipmaps,
    unpackAlignment: texture.unpackAlignment,
    base: pixels(base.data, width, height),
    mips,
  };
}

/** The texture `writeTexture` wrote, with its metadata `value`: an array texture if `array`. */
function readTexture(value: unknown, files: readonly Uint8Array[], array: true): DataArrayTexture;
function readTexture(value: unknown, files: readonly Uint8Array[], array: false): DataTexture;
function readTexture(value: unknown, files: readonly Uint8Array[], array: boolean): DataArrayTexture | DataTexture {
  const meta = record(value);
  const width = integer(meta.width),
    height = integer(meta.height),
    depth = integer(meta.depth);
  const channels = meta.channels === 2 ? 2 : meta.channels === 4 ? 4 : fail("invalid texture channels");
  if (!array && depth !== 1) fail("2D texture with layers");
  const half = boolean(meta.half);
  if (half && boolean(meta.srgb)) fail("sRGB half-float texture");
  if (half && channels !== 4) fail("two-channel half-float texture");
  const pixels = (index: unknown, width: number, height: number) => {
    const data = file(files, index);
    if (data.byteLength !== width * height * depth * channels * (half ? 2 : 1)) fail("invalid room texture length");
    // Its own copy, which also aligns half floats: a view would keep the whole file alive with the level.
    const copy = data.slice();
    return half ? new Uint16Array(copy.buffer) : copy;
  };
  const data = pixels(meta.base, width, height);
  const texture = array ? new DataArrayTexture(data, width, height, depth) : new DataTexture(data, width, height);
  texture.format = channels === 2 ? RGFormat : RGBAFormat;
  if (half) texture.type = HalfFloatType;
  texture.colorSpace = boolean(meta.srgb) ? SRGBColorSpace : NoColorSpace;
  texture.minFilter = LinearMipmapLinearFilter;
  texture.magFilter = LinearFilter;
  texture.anisotropy = number(meta.anisotropy);
  texture.generateMipmaps = boolean(meta.generateMipmaps);
  const alignment = meta.unpackAlignment;
  if (alignment !== 1 && alignment !== 2 && alignment !== 4 && alignment !== 8) fail("invalid texture alignment");
  texture.unpackAlignment = alignment;
  texture.mipmaps = list(meta.mips).map((index, m) => {
    const [w, h] = [Math.max(1, width >> m), Math.max(1, height >> m)];
    return { data: pixels(index, w, h), width: w, height: h };
  });
  texture.needsUpdate = true;
  return texture;
}
