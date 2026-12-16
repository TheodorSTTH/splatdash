import { test } from "node:test";
import assert from "node:assert/strict";

import { parseSequence, SequencePlayer } from "./sequence.js";

// One GSU1 message: `count` Gaussians, positions only, dense from `start`.
function message(frame, positions, { start = 0, reset = false } = {}) {
  const count = positions.length / 3;
  const buffer = new ArrayBuffer(24 + 4 * positions.length);
  const view = new DataView(buffer);
  view.setUint32(0, 0x31555347, true);
  view.setUint32(4, frame, true);
  view.setUint32(8, reset ? 1 : 0, true);
  view.setUint32(12, 1, true); // position
  view.setUint32(16, count, true);
  view.setUint32(20, start, true);
  new Float32Array(buffer, 24).set(positions);
  return new Uint8Array(buffer);
}

function sequence(fps, messages) {
  const total = 12 + messages.reduce((n, m) => n + 4 + m.byteLength, 0);
  const bytes = new Uint8Array(total);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, 0x31515347, true);
  view.setUint32(4, fps, true);
  view.setUint32(8, messages.length, true);
  let offset = 12;
  for (const m of messages) {
    view.setUint32(offset, m.byteLength, true);
    bytes.set(m, offset + 4);
    offset += 4 + m.byteLength;
  }
  return bytes.buffer;
}

const seq = () =>
  parseSequence(
    sequence(10, [
      message(5, [0, 0, 0, 1, 1, 1], { reset: true }),
      message(7, [2, 2, 2], { start: 1 }),
      message(9, [3, 3, 3], { start: 1 }),
    ])
  );

test("parses fps, frames and messages", () => {
  const { fps, updates } = seq();
  assert.equal(fps, 10);
  assert.deepEqual(updates.map((u) => u.frame), [5, 7, 9]);
  assert.equal(updates[0].reset, true);
  assert.deepEqual([...updates[2].fields.position], [3, 3, 3]);
});

test("rejects other files", () => {
  assert.throws(() => parseSequence(new ArrayBuffer(16)));
});

test("seeking back replays from the first frame", () => {
  const applied = [];
  const renderer = { applyUpdate: (u) => applied.push(u.frame) };
  const player = new SequencePlayer(renderer, seq());
  player.seek(2);
  assert.deepEqual(applied, [5, 7, 9]);
  player.seek(1);
  assert.deepEqual(applied, [5, 7, 9, 5, 7]);
  assert.equal(player.frame, 7);
});

test("playback advances with time and loops", () => {
  const applied = [];
  const player = new SequencePlayer({ applyUpdate: (u) => applied.push(u.frame) }, seq());
  player.seek(0);
  player.playing = true;
  player.tick(0.05); // half a frame at 10 fps
  assert.equal(player.index, 0);
  player.tick(0.06);
  assert.equal(player.index, 1);
  player.tick(0.2); // two more frames: wraps to 0
  assert.equal(player.index, 0);
});
