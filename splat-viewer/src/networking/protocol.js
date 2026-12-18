// Decoder for the binary Gaussian update messages. The format is documented in
// src/splatdash/stream.py (the Python encoder); keep the two in sync.

export const FIELDS = [
  ["position", 3],
  ["scale", 3],
  ["rotation", 4], // quaternion x, y, z, w
  ["opacity", 1], // 0..1
  ["color", 3], // RGB 0..1
];

const MAGIC = 0x31555347; // "GSU1" read as a little-endian u32
const RESET = 1;
const INDEXED = 2;
const HEADER_BYTES = 24;

export function decodeUpdate(buffer) {
  const view = new DataView(buffer);
  if (buffer.byteLength < HEADER_BYTES || view.getUint32(0, true) !== MAGIC) {
    throw new Error("Not a Gaussian update message");
  }
  const frame = view.getUint32(4, true);
  const flags = view.getUint32(8, true);
  const mask = view.getUint32(12, true);
  const count = view.getUint32(16, true);
  const start = view.getUint32(20, true);

  let offset = HEADER_BYTES;
  let indices = null;
  if (flags & INDEXED) {
    indices = new Uint32Array(buffer, offset, count);
    offset += 4 * count;
  }

  const fields = {};
  FIELDS.forEach(([name, dims], bit) => {
    if (mask & (1 << bit)) {
      fields[name] = new Float32Array(buffer, offset, count * dims);
      offset += 4 * count * dims;
    }
  });

  if (offset !== buffer.byteLength) {
    throw new Error(`Message is ${buffer.byteLength} bytes, header describes ${offset}`);
  }

  return { frame, reset: Boolean(flags & RESET), count, start, indices, fields };
}
