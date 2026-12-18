// Checks the live splat stream with the viewer's own decoding code (src/networking/LiveSplatStream.js), without a
// browser: every frame's buffer is compared with the server's crc32. Needs Node >= 22 (WebSocket).
//   npm run check-stream [-- ws://localhost:8765/ws [seconds]]
import { LiveSplatStream } from "../src/networking/LiveSplatStream.js";

const url = process.argv[2] ?? "ws://localhost:8765/ws";
const seconds = Number(process.argv[3] ?? 15);
let hello = null;
const frames = [];
const s = new LiveSplatStream(url, {
  onHello: (h) => (hello = h),
  onFrame: (h) => frames.push({ ...h, at: performance.now() }),
  onStatus: (t) => console.log(t),
}, { verify: true });
s.connect();
const t0 = performance.now();
const timer = setInterval(() => s.tick(performance.now()), 16);
setTimeout(() => {
  clearInterval(timer);
  s.disconnect();
  if (frames.length < 2) {
    console.log("fewer than 2 frames received");
    process.exit(1);
  }
  const span = (frames.at(-1).at - frames[0].at) / 1000;
  const gaps = frames.slice(1).map((f, i) => f.at - frames[i].at).sort((a, b) => a - b);
  console.log(`${hello?.cameras.length} rig cameras; ${s.stats.frames} frames (${s.stats.fulls} full), ` +
    `crc errors ${s.stats.crcErrors}; ${(s.rows / 1000).toFixed(0)}k splats; ` +
    `${((8 * s.bytes) / 1e6 / ((performance.now() - t0) / 1000)).toFixed(1)} Mbit/s; ` +
    `${(frames.length / span).toFixed(1)} frames/s (gaps: median ${gaps[gaps.length >> 1].toFixed(0)} ms, ` +
    `max ${gaps.at(-1).toFixed(0)} ms); clips ${frames[0].clip}..${frames.at(-1).clip}`);
  process.exit(s.stats.crcErrors ? 1 : 0);
}, seconds * 1000);
