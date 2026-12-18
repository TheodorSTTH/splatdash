# Capture client → live server protocol, version 1

This describes how the capture PC sends camera frames to the GPU server (`live/server.py`). The reference
implementation of the wire format is [`protocol.py`](protocol.py): standard library only, so the client can import
it or copy it. [`fake_client.py`](fake_client.py) is a working client that replays recorded frames.

## Transport

The GPU server is reachable only through SSH. The client opens one SSH connection with a local port forward, and
everything goes through it:

```bash
ssh -N -L 5000:127.0.0.1:5000 \
    -o ServerAliveInterval=5 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes -o Compression=no \
    <gpu-session-host>
```

- `<gpu-session-host>` is the same SSH host entry VS Code's Remote-SSH uses for the GPU session (portal jump
  included).
- The client then connects to `127.0.0.1:5000` on the capture PC. The server listens on `127.0.0.1:5000` inside the GPU
  session, so no port other than SSH is open.
- TCP only: SSH does not forward UDP.
- `Compression=no`: JPEG does not compress further, and compressing would only cost CPU.
- Keep the tunnel up with a systemd service or `autossh`. If it drops, every camera connection drops with it, and
  the clients reconnect once it is back.

## Connections

- One TCP connection per camera. A camera that stalls or reconnects then never holds up the others.
- All integers are little-endian.

### 1. Hello (client → server)

A `u32` byte length, then that many bytes of UTF-8 JSON:

| Field | Type | Required | Meaning |
|---|---|---|---|
| `proto` | int | yes | `1` |
| `cam_id` | int | yes | `0 .. N-1`. Fixed per physical camera: the client maps the USB path to `cam_id` from a config file. The order must match the cameras in the calibration (`sparse/0`), so don't change it after calibrating |
| `fmt` | string | yes | `"MJPG"`, the only payload format in version 1 |
| `width`, `height` | int | yes | Frame size, the same for every camera, e.g. 640 × 480 |
| `fps` | number | yes | The rate the camera is set to; must equal the server's `--fps` (default 25) |
| `clock` | string | yes | `"CLOCK_MONOTONIC"`, the clock of `t_capture_ns` |
| `boot_id` | string | yes | Contents of `/proc/sys/kernel/random/boot_id`. `CLOCK_MONOTONIC` restarts at reboot, so the server refuses a client whose boot_id differs from the run's |
| `usb_path` | string | recommended | e.g. `"1-2.3"`. Recorded; the server refuses a `cam_id` whose `usb_path` changes within a run |
| `ts_source` | string | optional | `"SOE"` (start of exposure) or `"EOF"` (end of frame), from the V4L2 buffer flags |
| anything else | | optional | e.g. `serial`, `exposure_time_absolute`, `client` version. Recorded in the run's `run.json` |

### 2. Reply (server → client)

A `u32` length followed by JSON.
- Accepted: `{"ok": true, "proto": 1, "run": "<name>"}`.
- Refused: `{"ok": false, "error": "<why>"}`, and the server closes the connection.

Refusals are configuration errors, such as the wrong `fps`, an unknown `cam_id` or a changed `usb_path`. Log them and
retry slowly (every 10 s or so), not in a tight loop.

If the same `cam_id` connects again while its old connection is still open (the client restarted), the new
connection replaces the old one.

### 3. Frames (client → server), until the connection closes

Each frame is a 32-byte header followed by `payload_len` bytes:

| Offset | Type | Field | |
|---|---|---|---|
| 0 | 4 bytes | magic | `b"CGSF"` |
| 4 | u16 | `cam_id` | the same as in the hello |
| 6 | u16 | `flags` | `0` (reserved) |
| 8 | u64 | `seq` | the camera's frame counter: the V4L2 buffer `sequence`. A gap means the client or driver lost frames |
| 16 | u64 | `t_capture_ns` | capture time in ns on `CLOCK_MONOTONIC`: see below |
| 24 | u32 | `payload_len` | at most 16 MiB |
| 28 | u32 | reserved | `0` |

- The payload is one complete MJPEG frame exactly as the camera delivered it: the dequeued buffer's `bytesused`
  bytes.
- Do not decode or re-encode it. The server inserts the standard Huffman tables if they are missing (as UVC MJPEG
  frames usually are) and drops frames that are truncated or have no end-of-image marker.
- A header the server cannot parse (wrong magic, wrong `cam_id`, payload too large) makes it close the connection.

## Timestamps

These matter most, because the cameras have no hardware sync. The server lines the cameras up by these timestamps
alone.

- `t_capture_ns` is the **kernel's V4L2 buffer timestamp** (`struct v4l2_buffer.timestamp`, converted to ns). It is
  not the time the client's Python code dequeued the frame. That time includes scheduling delay and USB burst
  timing, which differ from camera to camera.
- All cameras sit on the same PC, so their timestamps are on one clock and can be compared directly. The server never
  compares them with its own clock, so no clock synchronisation between the PCs is needed.
- Timestamps must increase per camera. A frame that is not newer than the camera's previous one is dropped.
- Only if the buffer timestamp is not available: use `time.monotonic_ns()` taken right after the dequeue, and say so
  with `ts_source: "dequeue"` in the hello.

## Client behaviour

- **One capture thread per camera.** Each reads from V4L2 and puts `(seq, t_capture_ns, bytes)` into a bounded queue
  of about 5 frames. A sender thread per camera sends from the queue (`socket.sendmsg([header, payload])` avoids a
  copy).
- **When the queue is full, drop the oldest frame.** If the network is slow, frames are lost instead of delay
  building up. The server sees the gap in `seq` and the timestamps, and repeats that camera's previous image.
- **Reconnect** with a short back-off (about 1 s) when the connection drops. Send a fresh hello each time; `seq` may
  carry on or restart.
- Capture with the same `width`, `height` and `fps` on every camera. The planned setting is 640 × 480 MJPEG at
  25 fps: 25 frames are then exactly 1 s, one training clip.

## Bandwidth

- Data rate: about 30–60 KB per 640 × 480 MJPEG frame × 25 fps × 12 cameras, so roughly 10–20 MB/s or
  80–160 Mbit/s, plus a few percent of SSH and TCP overhead.
- The server measured about 80 µs of CPU per frame, about 3 % of one core at 12 cameras.

## What the server does with the frames

For reference only; the client does not depend on this. Server details are in [README.md](README.md).
- The server keeps a 25 Hz timeline on the client's clock and, for each tick, takes each camera's next frame (or its
  nearest one).
- It writes the images as clips of 25 frames, plus a manifest of every camera's time offset and repeated images.
