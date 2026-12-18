"""Wire protocol between the capture client and live/server.py (version 1). Standard library only, so the client
can import or copy this file as it is. The full description, for whoever writes a client, is live/PROTOCOL.md.

One TCP connection per camera, through an SSH tunnel to 127.0.0.1:<port> on the server. Integers are little-endian.

  client -> server   hello:  u32 length, then that many bytes of UTF-8 JSON (HELLO_FIELDS)
  server -> client   reply:  u32 length, then JSON {"ok": true, ...} or {"ok": false, "error": "..."} (then it closes)
  client -> server   frames: FRAME_HEADER (32 bytes), then payload_len bytes of payload (one complete JPEG)
"""
import json
import struct

PROTO_VERSION = 1
DEFAULT_PORT = 5000
MAX_HELLO_BYTES = 64 * 1024
MAX_FRAME_BYTES = 16 * 1024 * 1024

# magic b'CGSF' | cam_id u16 | flags u16 | seq u64 | t_capture_ns u64 | payload_len u32 | reserved u32 (0)
FRAME_HEADER = struct.Struct('<4sHHQQII')
FRAME_MAGIC = b'CGSF'
assert FRAME_HEADER.size == 32

# hello: required fields and their types; optional fields are listed in PROTOCOL.md
HELLO_FIELDS = {
    'proto': int,       # PROTO_VERSION
    'cam_id': int,      # 0 .. cams-1, fixed per physical camera (the client maps USB path -> cam_id)
    'fmt': str,         # 'MJPG' (the only payload format of version 1)
    'width': int,
    'height': int,
    'fps': (int, float),  # the rate the camera was configured for
    'clock': str,       # 'CLOCK_MONOTONIC': clock of t_capture_ns, shared by all cameras of the client
    'boot_id': str,     # /proc/sys/kernel/random/boot_id of the client: CLOCK_MONOTONIC restarts with a reboot
}


def pack_msg(obj) -> bytes:
    """A length-prefixed JSON message (hello or reply)."""
    b = json.dumps(obj, separators=(',', ':')).encode()
    return struct.pack('<I', len(b)) + b


def pack_frame(cam_id: int, seq: int, t_capture_ns: int, payload: bytes, flags: int = 0) -> bytes:
    """Header + payload of one frame. Clients that care about copies can send FRAME_HEADER.pack(...) and the payload
    separately (socket.sendmsg([header, payload]))."""
    return FRAME_HEADER.pack(FRAME_MAGIC, cam_id, flags, seq, t_capture_ns, len(payload), 0) + payload


def check_hello(h) -> str | None:
    """None if the hello is well formed, else the reason it is not."""
    if not isinstance(h, dict):
        return 'hello is not a JSON object'
    for k, t in HELLO_FIELDS.items():
        if k not in h:
            return f'hello lacks {k!r}'
        if not isinstance(h[k], t) or isinstance(h[k], bool):
            return f'hello field {k!r} has the wrong type'
    if h['proto'] != PROTO_VERSION:
        return f'protocol version {h["proto"]} not supported (server speaks {PROTO_VERSION})'
    if h['fmt'] != 'MJPG':
        return f'format {h["fmt"]!r} not supported (only MJPG)'
    if h['clock'] != 'CLOCK_MONOTONIC':
        return f'clock {h["clock"]!r} not supported (only CLOCK_MONOTONIC)'
    return None
