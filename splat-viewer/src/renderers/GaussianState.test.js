// Run with `npm test` (node --test). Builds messages by hand in the format of protocol.js.
import assert from "node:assert/strict";
import test from "node:test";

import { decodeUpdate } from "../networking/protocol.js";
import { GaussianState } from "./GaussianState.js";

const BITS = { position: 1, scale: 2, rotation: 4, opacity: 8, color: 16 };

function encode({ frame = 0, reset = false, start = 0, indices = null, fields }) {
  const names = Object.keys(BITS).filter((name) => fields[name]);
  const values = names.map((name) => fields[name].flat());
  const count = indices?.length ?? fields[names[0]].length;
  const words = 6 + (indices?.length ?? 0) + values.reduce((n, v) => n + v.length, 0);
  const buffer = new ArrayBuffer(4 * words);
  const view = new DataView(buffer);
  [0x31555347, frame, (reset ? 1 : 0) | (indices ? 2 : 0),
    names.reduce((m, name) => m | BITS[name], 0), count, start]
    .forEach((v, i) => view.setUint32(4 * i, v, true));
  let offset = 24;
  for (const i of indices ?? []) { view.setUint32(offset, i, true); offset += 4; }
  for (const v of values.flat()) { view.setFloat32(offset, v, true); offset += 4; }
  return decodeUpdate(buffer);
}

test("dense update fills Gaussians and defaults missing fields", () => {
  const s = new GaussianState(2);
  s.apply(encode({ fields: { position: [[1, 2, 3], [4, 5, 6], [7, 8, 9]] } }));
  assert.equal(s.count, 3);
  assert.ok(s.capacity >= 3);
  assert.deepEqual([...s.arrays.position.subarray(6, 9)], [7, 8, 9]);
  assert.deepEqual([...s.arrays.rotation.subarray(0, 4)], [0, 0, 0, 1]);
  assert.equal(s.arrays.opacity[2], 1);
});

test("indexed update changes only the given fields of the given Gaussians", () => {
  const s = new GaussianState();
  s.apply(encode({ fields: { position: [[0, 0, 0], [1, 1, 1]], color: [[1, 0, 0], [0, 1, 0]] } }));
  const changed = s.apply(encode({ indices: [1], fields: { color: [[0, 0, 1]] } }));
  assert.deepEqual([...changed.indices], [1]);
  assert.deepEqual([...s.arrays.color.subarray(3, 6)], [0, 0, 1]);
  assert.deepEqual([...s.arrays.color.subarray(0, 3)], [1, 0, 0]);
  assert.deepEqual([...s.arrays.position.subarray(3, 6)], [1, 1, 1]);
});

test("new Gaussians past a gap: skipped slots stay invisible", () => {
  const s = new GaussianState();
  s.apply(encode({ fields: { position: [[0, 0, 0]] } }));
  const changed = s.apply(encode({ indices: [3], fields: { position: [[3, 3, 3]] } }));
  assert.equal(s.count, 4);
  assert.deepEqual(changed.added, { from: 1, to: 4 });
  assert.deepEqual([...s.arrays.opacity.subarray(0, 4)], [1, 0, 0, 1]);
});

test("reset drops existing Gaussians", () => {
  const s = new GaussianState();
  s.apply(encode({ fields: { opacity: [[0.5], [0.5], [0.5]] } }));
  s.apply(encode({ reset: true, fields: { opacity: [[0.25]] } }));
  assert.equal(s.count, 1);
  assert.equal(s.arrays.opacity[0], 0.25);
});

test("bounds ignore invisible Gaussians", () => {
  const s = new GaussianState();
  s.apply(encode({
    fields: { position: [[0, 0, 0], [2, 0, 0], [100, 100, 100]], opacity: [[1], [1], [0]] },
  }));
  const { center, radius } = s.bounds();
  assert.deepEqual(center, [1, 0, 0]);
  assert.equal(radius, 1);
});
