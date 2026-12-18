import "./style.css";

import { Splat3DRenderer } from "./renderers/Splat3DRenderer.js";
import { Splat2DRenderer } from "./renderers/Splat2DRenderer.js";
import { LiveSplatRenderer } from "./renderers/LiveSplatRenderer.js";
import { LiveSplatStream } from "./networking/LiveSplatStream.js";

const viewport = document.getElementById("viewport");
const modeSelect = document.getElementById("mode");
const sceneInput = document.getElementById("scene-url");
const loadButton = document.getElementById("load-scene");
const resetButton = document.getElementById("reset-camera");
const statusElement = document.getElementById("status");
const statsElement = document.getElementById("stats");
const liveCameraSelect = document.getElementById("live-camera");
const params = new URLSearchParams(location.search);

// The splat stream (ClipGStream/live/splat_server.py) is at /ws of the page's own server: the splat server
// serves the built viewer itself, and `npm run dev` proxies /ws to it (vite.config.js). ?ws=<url> overrides.
const LIVE_WS_URL = params.get("ws") ??
  `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`;

let activeRenderer = null;
let stream = null;
let currentMode = null;
let generation = 0;

let frames = 0;
let lastStatsTime = performance.now();
let renderFPS = 0;
let lastLiveFrame = null;
let liveBytesAt = { t: performance.now(), bytes: 0, mbps: 0 };

function setStatus(message) {
  statusElement.textContent = message;
}

function cleanup() {
  stream?.disconnect();
  stream = null;

  activeRenderer?.dispose();
  activeRenderer = null;

  viewport.replaceChildren();
  liveCameraSelect.hidden = true;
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

  if (mode === "live") {
    startLive();
    return;
  }

  activeRenderer = new Splat3DRenderer(viewport);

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
}

function startLive() {
  const renderer = new LiveSplatRenderer(viewport);
  activeRenderer = renderer;
  lastLiveFrame = null;
  stream = new LiveSplatStream(
    LIVE_WS_URL,
    {
      onHello(hello) {
        renderer.setHello(hello);
        liveCameraSelect.replaceChildren(
          new Option("Start view (R)", "start"),
          ...hello.cameras.map((c, i) => new Option(`${c.name}${i < 10 ? ` (${(i + 1) % 10})` : ""}`, String(i)))
        );
        liveCameraSelect.hidden = false;
        setStatus(`Connected: ${hello.cameras.length} rig cameras, ${hello.frames_per_clip} frames per second. ` +
          "Drag to look, WASD to move, Q/E down/up, Shift faster, wheel: speed, 1-9/0: rig cameras");
      },
      onResize(capacityRows) {
        renderer.setBuffer(stream.buffer, capacityRows);
      },
      onFrame(h) {
        lastLiveFrame = h;
      },
      onStatus: setStatus,
    },
    { verify: params.has("verify") }
  );
  stream.connect();
}

liveCameraSelect.addEventListener("change", () => {
  const v = liveCameraSelect.value;
  if (!(activeRenderer instanceof LiveSplatRenderer)) return;
  if (v === "start") activeRenderer.resetCamera();
  else activeRenderer.goToCamera(Number(v));
  activeRenderer.renderer.domElement.focus();
});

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

  if (stream instanceof LiveSplatStream && stream.tick(now)) {
    activeRenderer?.updateSplats?.(stream.rows);
  }
  activeRenderer?.render();

  frames++;

  if (now - lastStatsTime >= 1000) {
    renderFPS = Math.round(
      (frames * 1000) / (now - lastStatsTime)
    );

    frames = 0;
    lastStatsTime = now;

    let liveInfo = "";
    if (currentMode === "live" && stream) {
      const t = performance.now();
      liveBytesAt.mbps = (8 * (stream.bytes - liveBytesAt.bytes)) / ((t - liveBytesAt.t) * 1000);
      liveBytesAt = { t, bytes: stream.bytes, mbps: liveBytesAt.mbps };
      const h = lastLiveFrame;
      liveInfo = h
        ? ` | clip ${h.clip} frame ${h.frame} | ${(stream.rows / 1000).toFixed(0)}k splats` +
          ` | ${liveBytesAt.mbps.toFixed(1)} Mbit/s | ${stream.stats.fulls} full` +
          (stream.verify ? ` | crc errors ${stream.stats.crcErrors}` : "")
        : " | waiting for frames";
    }

    statsElement.textContent =
      `FPS: ${renderFPS}${liveInfo}`;
  }
}

requestAnimationFrame(animate);
if (params.get("mode")) modeSelect.value = params.get("mode");
switchMode(modeSelect.value);