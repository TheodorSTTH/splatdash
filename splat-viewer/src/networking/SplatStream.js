export class SplatStream {
  constructor(url, onFrame, onStatus) {
    this.url = url;
    this.onFrame = onFrame;
    this.onStatus = onStatus;
    this.socket = null;
    this.frameCount = 0;
    this.lastFrameTime = 0;
  }

  connect() {
    this.disconnect();

    this.onStatus?.("Connecting to Python backend...");

    const socket = new WebSocket(this.url);
    this.socket = socket;

    socket.onopen = () => {
      this.onStatus?.("Live stream connected");
    };

    socket.onmessage = (event) => {
      try {
        const message = JSON.parse(event.data);

        if (message.type === "splats") {
          this.frameCount++;
          this.lastFrameTime = performance.now();

          this.onFrame?.(message.splats, message);
        }
      } catch (error) {
        console.error("Invalid splat frame:", error);
      }
    };

    socket.onerror = () => {
      this.onStatus?.("WebSocket error");
    };

    socket.onclose = () => {
      if (this.socket === socket) {
        this.onStatus?.("Live stream disconnected");
      }
    };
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