import "./style.css";

import { Splat3DRenderer } from "./renderers/Splat3DRenderer.js";
import { Splat2DRenderer } from "./renderers/Splat2DRenderer.js";
import { SplatStream } from "./networking/SplatStream.js";

const viewport = document.getElementById("viewport");
const modeSelect = document.getElementById("mode");
const sceneInput = document.getElementById("scene-url");
const loadButton = document.getElementById("load-scene");
const resetButton = document.getElementById("reset-camera");
const statusElement = document.getElementById("status");
const statsElement = document.getElementById("stats");

// URL options: ?ws=ws://host:port  &up=y (default z, like our captured scenes)
const params = new URLSearchParams(location.search);
const wsUrl = params.get("ws") ?? `ws://${location.hostname || "localhost"}:8765`;
const upAxis = params.get("up") === "y" ? "y" : "z";

let activeRenderer = null;
let stream = null;
let currentMode = null;
let generation = 0;

let frames = 0;
let lastStatsTime = performance.now();
let renderFPS = 0;
let lastLiveFrame = null;
let liveStats = "";

function setStatus(message) {
  statusElement.textContent = message;
}

function cleanup() {
  stream?.disconnect();
  stream = null;

  activeRenderer?.dispose();
  activeRenderer = null;

  viewport.replaceChildren();
}

async function switchMode(mode) {
  const token = ++generation;

  cleanup();
  currentMode = mode;

  if (mode === "2d") {
    activeRenderer = new Splat2DRenderer(viewport);
    activeRenderer.loadDemo();

    sceneInput.disabled = true;
    loadButton.disabled = true;
    resetButton.disabled = true;

    setStatus("Static 2DGS demo loaded");
    return;
  }

  sceneInput.disabled = mode !== "3d";
  loadButton.disabled = mode !== "3d";
  resetButton.disabled = false;

  activeRenderer = new Splat3DRenderer(viewport, { up: upAxis });

  if (mode === "3d") {
    setStatus("Loading 3D Gaussian scene...");

    try {
      await activeRenderer.loadScene(sceneInput.value);

      if (token === generation) {
        setStatus("3DGS scene loaded");
      }
    } catch (error) {
      if (token === generation) {
        console.error(error);
        setStatus(`Failed to load scene: ${error.message}`);
      }
    }
  }

  if (mode === "live") {
    setStatus("Connecting to live reconstruction...");

    lastLiveFrame = null;
    stream = new SplatStream(
      wsUrl,
      (update) => {
        activeRenderer?.applyUpdate(update);
        lastLiveFrame = update.frame;
      },
      setStatus
    );

    stream.connect();
  }
}

loadButton.addEventListener("click", async () => {
  if (currentMode !== "3d") return;
  await switchMode("3d");
});

resetButton.addEventListener("click", () => {
  activeRenderer?.resetCamera?.();
});

modeSelect.addEventListener("change", () => {
  switchMode(modeSelect.value);
});

window.addEventListener("resize", () => {
  activeRenderer?.resize();
});

function animate(now) {
  requestAnimationFrame(animate);

  activeRenderer?.render();

  frames++;

  if (now - lastStatsTime >= 1000) {
    renderFPS = Math.round(
      (frames * 1000) / (now - lastStatsTime)
    );

    frames = 0;
    lastStatsTime = now;

    if (stream) {
      const { messages, bytes } = stream.takeStats();
      liveStats = ` | ${messages} msg/s, ${(bytes / 1e6).toFixed(2)} MB/s`;
    }

    const liveInfo = currentMode === "live"
      ? ` | Frame: ${lastLiveFrame ?? "--"}${liveStats}`
      : "";
    const count = activeRenderer?.splatCount;
    const countInfo = count ? ` | Gaussians: ${count.toLocaleString()}` : "";

    statsElement.textContent =
      `FPS: ${renderFPS}${countInfo}${liveInfo}`;
  }
}

requestAnimationFrame(animate);
switchMode(modeSelect.value);