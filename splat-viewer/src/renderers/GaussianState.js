import { FIELDS } from "../networking/protocol.js";

// Defaults for a new Gaussian when a message leaves a field out.
const DEFAULTS = {
  position: [0, 0, 0],
  scale: [0.01, 0.01, 0.01],
  rotation: [0, 0, 0, 1],
  opacity: [1],
  color: [1, 1, 1],
};

/**
 * CPU copy of every Gaussian, one Float32Array per field. Messages may update only some
 * fields, but Spark's setSplat needs all of them, so we keep the current values here.
 */
export class GaussianState {
  constructor(capacity = 1024) {
    this.count = 0;
    this.capacity = 0;
    this.arrays = {};
    this.reserve(capacity);
  }

  reserve(capacity) {
    if (capacity <= this.capacity) return;
    const next = Math.max(capacity, this.capacity * 2);
    for (const [name, dims] of FIELDS) {
      const array = new Float32Array(next * dims);
      if (this.arrays[name]) array.set(this.arrays[name]);
      this.arrays[name] = array;
    }
    this.capacity = next;
  }

  /**
   * Apply a decoded update. Returns the indices whose values changed (as a dense range
   * `{ from, to }` and/or an index list) so the renderer only re-packs those.
   */
  apply(update) {
    if (update.reset) this.count = 0;

    const { count, start, indices, fields } = update;
    const indexOf = indices ? (row) => indices[row] : (row) => start + row;

    let maxIndex = -1;
    for (let row = 0; row < count; row++) maxIndex = Math.max(maxIndex, indexOf(row));

    // New Gaussians: fill with defaults. Slots skipped over by the message stay invisible.
    const oldCount = this.count;
    if (maxIndex >= oldCount) {
      this.reserve(maxIndex + 1);
      for (let i = oldCount; i <= maxIndex; i++) {
        for (const [name, dims] of FIELDS) {
          this.arrays[name].set(DEFAULTS[name], i * dims);
        }
        this.arrays.opacity[i] = 0;
      }
      if (!fields.opacity) {
        for (let row = 0; row < count; row++) {
          const i = indexOf(row);
          if (i >= oldCount) this.arrays.opacity[i] = 1;
        }
      }
      this.count = maxIndex + 1;
    }

    for (const [name, dims] of FIELDS) {
      const values = fields[name];
      if (!values) continue;
      const target = this.arrays[name];
      if (!indices) {
        target.set(values, start * dims);
        continue;
      }
      for (let row = 0; row < count; row++) {
        const base = indices[row] * dims;
        for (let d = 0; d < dims; d++) target[base + d] = values[row * dims + d];
      }
    }

    return {
      added: { from: oldCount, to: this.count },
      indices,
      range: indices ? null : { from: start, to: start + count },
    };
  }

  /** Robust centre and radius of the positions (ignores the outer 2% per axis). */
  bounds() {
    if (this.count === 0) return null;
    const step = Math.max(1, Math.floor(this.count / 20000));
    const axes = [[], [], []];
    for (let i = 0; i < this.count; i += step) {
      if (this.arrays.opacity[i] <= 0) continue;
      for (let a = 0; a < 3; a++) axes[a].push(this.arrays.position[i * 3 + a]);
    }
    if (axes[0].length === 0) return null;
    const lo = [];
    const hi = [];
    for (const values of axes) {
      values.sort((x, y) => x - y);
      lo.push(values[Math.floor(0.02 * (values.length - 1))]);
      hi.push(values[Math.ceil(0.98 * (values.length - 1))]);
    }
    const center = lo.map((v, a) => (v + hi[a]) / 2);
    const radius = Math.hypot(...hi.map((v, a) => v - lo[a])) / 2;
    return { center, radius: Math.max(radius, 1e-3) };
  }
}
