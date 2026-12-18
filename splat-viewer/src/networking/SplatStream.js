import { decodeUpdate } from "./protocol.js";

/** WebSocket client that receives binary Gaussian updates (see protocol.js). */
export class SplatStream {
  constructor(url, onUpdate, onStatus, onClose) {
    this.url = url;
    this.onUpdate = onUpdate;
    this.onStatus = onStatus;
    this.onClose = onClose;
    this.socket = null;
    this.messages = 0;
    this.bytes = 0;
  }

  connect() {
    this.disconnect();

    this.onStatus?.(`Connecting to ${this.url}...`);

    const socket = new WebSocket(this.url);
    socket.binaryType = "arraybuffer";
    this.socket = socket;

    socket.onopen = () => {
      this.onStatus?.("Live stream connected");
    };

    socket.onmessage = (event) => {
      if (!(event.data instanceof ArrayBuffer)) {
        this.disconnect();
        this.onClose?.();
        this.onStatus?.("For ClipGStream select Live 4DGS and click Connect ClipGStream.");
        return;
      }
      try {
        const update = decodeUpdate(event.data);
        this.messages++;
        this.bytes += event.data.byteLength;
        this.onUpdate?.(update);
      } catch (error) {
        console.error("Invalid update message:", error);
      }
    };

    socket.onerror = () => {
      this.onStatus?.(`WebSocket error (is the server running on ${this.url}?)`);
    };

    socket.onclose = () => {
      if (this.socket === socket) {
        this.onStatus?.("Live stream disconnected");
        this.onClose?.();
      }
    };
  }

  /** Returns and resets the counters, for a per-second readout. */
  takeStats() {
    const stats = { messages: this.messages, bytes: this.bytes };
    this.messages = 0;
    this.bytes = 0;
    return stats;
  }

  disconnect() {
    if (this.socket) {
      const socket = this.socket;
      this.socket = null;

      socket.onopen = null;
      socket.onmessage = null;
      socket.onerror = null;
      socket.onclose = null;
      socket.close();
    }
  }
}
