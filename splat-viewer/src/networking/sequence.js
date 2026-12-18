// Recorded 4D sequences (.gsq): a list of Gaussian update messages, one per frame.
// Written by `uv run splatdash pack` (src/splatdash/sequence.py); keep the two in sync.
//
//   magic "GSQ1", u32 fps, u32 message count, then per message: u32 byte length + one protocol.js message

import { decodeUpdate } from "./protocol.js";

const MAGIC = 0x31515347; // "GSQ1" read as a little-endian u32

export function parseSequence(buffer) {
  const view = new DataView(buffer);
  if (buffer.byteLength < 12 || view.getUint32(0, true) !== MAGIC) {
    throw new Error("Not a .gsq sequence");
  }
  const fps = view.getUint32(4, true);
  const count = view.getUint32(8, true);
  const updates = [];
  let offset = 12;
  for (let i = 0; i < count; i++) {
    const length = view.getUint32(offset, true);
    // slice: decodeUpdate builds typed arrays that need 4-byte aligned offsets
    updates.push(decodeUpdate(buffer.slice(offset + 4, offset + 4 + length)));
    offset += 4 + length;
  }
  if (offset !== buffer.byteLength) {
    throw new Error(`Sequence is ${buffer.byteLength} bytes, messages end at ${offset}`);
  }
  return { fps, updates };
}

/**
 * Plays a parsed sequence into a renderer with `applyUpdate(update, options)`.
 * Messages after the first are deltas, so seeking backwards replays from the start.
 */
export class SequencePlayer {
  constructor(renderer, { fps, updates }, onFrame) {
    this.renderer = renderer;
    this.updates = updates;
    this.fps = fps || 15;
    this.onFrame = onFrame;
    this.index = -1;
    this.playing = false;
    this.loop = true;
    this.elapsed = 0;
  }

  get length() {
    return this.updates.length;
  }

  get frame() {
    return this.index >= 0 ? this.updates[this.index].frame : null;
  }

  seek(target) {
    target = Math.max(0, Math.min(this.length - 1, target));
    if (target < this.index) this.index = -1;
    while (this.index < target) {
      this.index++;
      this.renderer.applyUpdate(this.updates[this.index], { fitCamera: this.index === 0 && !this.fitted });
      this.fitted = true;
    }
    this.onFrame?.(this.index);
  }

  /** Advance by wall-clock time; call once per animation frame. */
  tick(dtSeconds) {
    if (!this.playing) return;
    this.elapsed += dtSeconds;
    const step = 1 / this.fps;
    if (this.elapsed < step) return;
    const frames = Math.floor(this.elapsed / step);
    this.elapsed -= frames * step;
    let next = this.index + frames;
    if (next >= this.length) {
      if (!this.loop) {
        this.playing = false;
        next = this.length - 1;
      } else {
        next %= this.length;
      }
    }
    this.seek(next);
  }
}
