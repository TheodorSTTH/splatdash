// Client of ClipGStream's splat stream (ClipGStream/live/splat_server.py; format in its docstring).
//
// The server sends one text message ({type: "hello", ...}: rig cameras, viewing frame) and then binary frames:
//   40-byte header: magic "CGSP", u16 version, u16 flags (1 FULL, 2 first frame of a clip), u32 clip,
//   u16 frame, u16 frames per clip, u32 shared rows, u32 own rows, f64 media time (s), u32 body length,
//   u32 crc32 of the resulting buffer
//   body: zlib (deflate) of a row mask (1 bit per row, row r = bit r % 8 of byte r / 8) and then 16 byte planes
//   over the masked rows (plane b = byte b of each). FULL: the masked rows' bytes, all other rows zero;
//   otherwise each masked row's change, byte by byte, mod 256. One row is one spark packed splat (16 bytes).
//
// Frames are inflated as they arrive and applied to the buffer at their media time plus a small playout
// delay, so playback is even although the server releases them one clip (about 1 s) at a time.

const HEADER_SIZE = 40;
const FLAG_FULL = 1;

let CRC_TABLE = null;
function crc32(bytes) {
  if (!CRC_TABLE) {
    CRC_TABLE = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
      let c = n;
      for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
      CRC_TABLE[n] = c >>> 0;
    }
  }
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

export function parseHeader(data) {
  const v = new DataView(data);
  const magic = String.fromCharCode(v.getUint8(0), v.getUint8(1), v.getUint8(2), v.getUint8(3));
  if (magic !== "CGSP") throw new Error(`bad magic ${magic}`);
  const h = {
    version: v.getUint16(4, true),
    flags: v.getUint16(6, true),
    clip: v.getUint32(8, true),
    frame: v.getUint16(12, true),
    framesPerClip: v.getUint16(14, true),
    sharedRows: v.getUint32(16, true),
    ownRows: v.getUint32(20, true),
    time: v.getFloat64(24, true),
    bodyLength: v.getUint32(32, true),
    crc: v.getUint32(36, true),
  };
  if (h.version !== 1) throw new Error(`unsupported version ${h.version}`);
  if (data.byteLength !== HEADER_SIZE + h.bodyLength) throw new Error("truncated message");
  h.rows = h.sharedRows + h.ownRows;
  return h;
}

export async function inflate(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

// Row indices of the set bits of the mask (the first ceil(rows / 8) bytes of the body).
export function maskRows(body, rows) {
  let n = 0;
  const nm = (rows + 7) >> 3;
  for (let i = 0; i < nm; i++) {
    let b = body[i];
    while (b) {
      n++;
      b &= b - 1;
    }
  }
  const idx = new Uint32Array(n);
  let k = 0;
  for (let i = 0; i < nm; i++) {
    const b = body[i];
    if (!b) continue;
    for (let j = 0; j < 8; j++) if (b & (1 << j)) idx[k++] = (i << 3) + j;
  }
  return idx;
}

// buf: Uint8Array of at least rows * 16 bytes; body: the inflated message body. FULL: rows not in the mask
// are zeroed.
export function applyBody(buf, body, rows, full) {
  const nm = (rows + 7) >> 3;
  const idx = maskRows(body, rows);
  const n = idx.length;
  if (body.length !== nm + 16 * n) throw new Error(`body has ${body.length} bytes for ${n} of ${rows} rows`);
  if (full) buf.fill(0, 0, rows * 16);
  for (let b = 0; b < 16; b++) {
    const base = nm + b * n;
    if (full) {
      for (let i = 0; i < n; i++) buf[idx[i] * 16 + b] = body[base + i];
    } else {
      for (let i = 0; i < n; i++) {
        const o = idx[i] * 16 + b;
        buf[o] = (buf[o] + body[base + i]) & 255;
      }
    }
  }
}

export class LiveSplatStream {
  // callbacks: onHello(hello), onFrame(info) after the buffer changed, onResize(rows) when the buffer must grow
  // (the receiver re-reads stream.buffer), onStatus(text)
  constructor(url, callbacks, { delayMs = 250, verify = false } = {}) {
    this.url = url;
    this.cb = callbacks;
    this.delayMs = delayMs;
    this.verify = verify;
    this.socket = null;
    this.buffer = new Uint8Array(0); // rows * 16 bytes in use; capacity rounded to 2048 rows (spark's texture)
    this.rows = 0;
    this.synced = false;
    this.queue = []; // inflated frames waiting for their time: {h, planes}
    this.chain = Promise.resolve(); // inflate in arrival order
    this.offset = null; // performance.now() - media time (ms) for playback
    this.bytes = 0;
    this.stats = { frames: 0, fulls: 0, crcErrors: 0, behind: 0 };
    this.closed = false;
  }

  connect() {
    this.closed = false;
    this.cb.onStatus?.("Connecting to the splat stream...");
    const socket = new WebSocket(this.url);
    socket.binaryType = "arraybuffer";
    this.socket = socket;
    socket.onopen = () => this.cb.onStatus?.("Connected; waiting for the first frame...");
    socket.onmessage = (ev) => {
      if (typeof ev.data === "string") {
        const msg = JSON.parse(ev.data);
        if (msg.type === "hello") this.cb.onHello?.(msg);
        return;
      }
      this.bytes += ev.data.byteLength;
      const data = ev.data;
      this.chain = this.chain.then(async () => {
        if (this.closed) return;
        const h = parseHeader(data);
        const planes = await inflate(new Uint8Array(data, HEADER_SIZE));
        if (this.closed) return;
        if (h.flags & FLAG_FULL) {
          this.queue = []; // a FULL replaces everything queued before it
          this.offset = null;
        }
        this.queue.push({ h, planes });
      }).catch((err) => {
        if (this.closed) return;
        this.disconnect();
        this.cb.onClose?.();
        this.cb.onStatus?.(`Stream error: ${err.message}`);
      });
    };
    socket.onerror = () => this.cb.onStatus?.("WebSocket error");
    socket.onclose = () => {
      if (this.socket !== socket || this.closed) return;
      this.cb.onStatus?.("ClipGStream disconnected");
      this.synced = false;
      this.queue = [];
      this.cb.onClose?.();
    };
  }

  // Apply every queued frame whose time has come. Call once per animation frame. -> true if the buffer changed.
  tick(now = performance.now()) {
    let changed = false;
    while (this.queue.length) {
      const { h, planes } = this.queue[0];
      const full = (h.flags & FLAG_FULL) !== 0;
      if (!full && !this.synced) {
        this.queue.shift();
        continue;
      }
      if (this.offset === null) this.offset = now - h.time * 1000 + this.delayMs;
      const due = h.time * 1000 + this.offset;
      const lastTime = this.queue[this.queue.length - 1].h.time;
      if (due > now && lastTime - h.time < 2.0) break; // not yet (unless more than 2 s are queued: catch up)
      this.queue.shift();
      this.apply(h, planes, full);
      changed = true;
      this.stats.behind = Math.max(0, now - due);
      if (now - due > 1000) this.offset = now - h.time * 1000; // fell behind (tab hidden, slow link): re-anchor
    }
    return changed;
  }

  apply(h, planes, full) {
    const needBytes = h.rows * 16;
    if (needBytes > this.buffer.length) {
      const capRows = Math.ceil((h.rows * 1.1) / 2048) * 2048;
      const nb = new Uint8Array(capRows * 16);
      if (!full) nb.set(this.buffer.subarray(0, this.rows * 16));
      this.buffer = nb;
      this.cb.onResize?.(capRows);
    }
    if (full) this.buffer.fill(0, needBytes);
    applyBody(this.buffer, planes, h.rows, full);
    this.rows = h.rows;
    this.synced = true;
    this.stats.frames++;
    if (full) this.stats.fulls++;
    if (this.verify && crc32(this.buffer.subarray(0, needBytes)) !== h.crc) {
      this.stats.crcErrors++;
      console.warn(`crc mismatch at clip ${h.clip} frame ${h.frame}`);
    }
    this.cb.onFrame?.(h);
  }

  disconnect() {
    this.closed = true;
    if (this.socket) {
      const s = this.socket;
      this.socket = null;
      s.onopen = s.onmessage = s.onerror = s.onclose = null;
      s.close();
    }
    this.queue = [];
  }
}
