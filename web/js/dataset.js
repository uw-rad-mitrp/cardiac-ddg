// Reader for the shared dataset format: one JSON document whose `frames_b64`
// field holds the C-ordered uint8 frames (time, y, x), base64-encoded.

/**
 * @param {object} document parsed <name>.json
 * @returns {{meta: object, frames: Uint8Array, shape: number[]}}
 */
export function decodeDataset(document) {
  const { frames_b64: encoded, ...meta } = document;
  if (meta.dtype !== "uint8") throw new Error(`expected uint8 frames, found ${meta.dtype}`);
  const binary = atob(encoded);
  const frames = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) frames[i] = binary.charCodeAt(i);
  const expected = meta.shape.reduce((a, b) => a * b, 1);
  if (frames.length !== expected) throw new Error(`frame data has ${frames.length} bytes, expected ${expected}`);
  return { meta, frames, shape: meta.shape };
}
