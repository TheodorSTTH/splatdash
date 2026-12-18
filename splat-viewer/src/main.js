import "./style.css";

import { Splat3DRenderer } from "./renderers/Splat3DRenderer.js";
import { Splat2DRenderer } from "./renderers/Splat2DRenderer.js";
import { LiveSplatRenderer } from "./renderers/LiveSplatRenderer.js";
import { LiveSplatStream } from "./networking/LiveSplatStream.js";
import { SplatStream } from "./networking/SplatStream.js";
import { parseSequence, SequencePlayer } from "./networking/sequence.js";

const viewport = document.getElementById("viewport");
const modeSelect = document.getElementById("mode");
const sourceButton = document.getElementById("source");
const retryButton = document.getElementById("retry");
const sceneInput = document.getElementById("scene-url");
const loadButton = document.getElementById("load-scene");
const resetButton = document.getElementById("reset-camera");
const statusElement = document.getElementById("status");
const statsElement = document.getElementById("stats");
const liveCameraSelect = document.getElementById("live-camera");

const playbackBar = document.getElementById("playback");
const playButton = document.getElementById("play-pause");
const frameSlider = document.getElementById("frame-slider");
const frameLabel = document.getElementById("frame-label");
const fpsInput = document.getElementById("fps");
const loopInput = document.getElementById("loop");

// URL options: ?ws3d=ws://host:port (Live 3DGS)
//              ?wscgs=ws://host:port/ws (ClipGStream)
//              ?ws=<url> (shared WebSocket override)
//              &up=y (default z, like our captured scenes)
//              ?mode=playback&seq=/sequence.gsq
//              ?mode=cgs (open ClipGStream directly)
const params = new URLSearchParams(location.search);

const defaultUrls = {
  "3d": sceneInput.value,
  playback: params.get("seq") ?? "/sequence.gsq",
};

const wsProtocol =
  location.protocol === "https:" ? "wss" : "ws";

// Live 3DGS reconstruction stream, on port 8765 by default.
const LIVE_3D_WS_URL =
  params.get("ws3d") ??
  params.get("ws") ??
  `${wsProtocol}://${location.hostname || "localhost"}:8765`;

// The splat stream (ClipGStream/live/splat_server.py) is at /ws
// of the page's own server: the splat server serves the built
// viewer itself, and `npm run dev` proxies /ws to it
// (vite.config.js). ?wscgs=<url> or ?ws=<url> overrides.
const CGS_WS_URL =
  params.get("wscgs") ??
  params.get("ws") ??
  `${wsProtocol}://${location.host}/ws`;

const upAxis = params.get("up") === "y" ? "y" : "z";

let activeRenderer = null;
let stream = null;
let player = null;
let currentMode = null;
let currentModeUrl = "3d";
let generation = 0;

let frames = 0;
let lastStatsTime = performance.now();
let renderFPS = 0;
let lastLiveFrame = null;
let liveBytesAt = { t: performance.now(), bytes: 0, mbps: 0 };
let liveStats = "";

function setStatus(message) {
  statusElement.textContent = message;
}

function cleanup() {
  const previousStream = stream;
  stream = null;

  previousStream?.disconnect();

  player = null;
  playbackBar.hidden = true;

  // Reset live streaming statistics.
  lastLiveFrame = null;
  liveBytesAt = { t: performance.now(), bytes: 0, mbps: 0 };
  liveStats = "";

  activeRenderer?.dispose();
  activeRenderer = null;

  viewport.replaceChildren();
  liveCameraSelect.hidden = true;
}

async function switchMode(mode) {
  const token = ++generation;

  cleanup();
  currentMode = mode;
  const fourD = mode === "playback" || mode === "cgs";
  modeSelect.value = fourD ? "4d" : mode;
  sourceButton.hidden = !fourD;
  sourceButton.textContent = mode === "cgs" ? "Play recording" : "Connect ClipGStream";
  retryButton.hidden = true;
  sceneInput.hidden = loadButton.hidden = mode !== "3d" && mode !== "playback";
  statsElement.textContent = "";

  // Static 2DGS demo.
  if (mode === "2d") {
    activeRenderer = new Splat2DRenderer(viewport);
    activeRenderer.loadDemo();

    sceneInput.disabled = true;
    loadButton.disabled = true;
    resetButton.disabled = true;

    setStatus("Static 2DGS demo loaded");
    return;
  }

  // Static 3DGS and recorded playback require a scene URL.
  const usesUrl = mode === "3d" || mode === "playback";

  if (usesUrl && mode !== currentModeUrl) {
    sceneInput.value = defaultUrls[mode];
    currentModeUrl = mode;
  }

  sceneInput.disabled = !usesUrl;
  loadButton.disabled = !usesUrl;
  resetButton.disabled = false;

  // ClipGStream uses its own dedicated renderer.
  if (mode === "cgs") {
    startClipGStream();
    return;
  }

  // The remaining modes use the standard 3DGS renderer.
  activeRenderer = new Splat3DRenderer(viewport, { up: upAxis });

  // Static 3DGS.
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

    return;
  }

  // Recorded 4D sequence playback.
  if (mode === "playback") {
    setStatus(`Loading ${sceneInput.value}...`);

    try {
      const response = await fetch(sceneInput.value);

      if (!response.ok) {
        throw new Error(`${response.status} ${response.statusText}`);
      }

      const sequence = parseSequence(await response.arrayBuffer());

      if (token !== generation) return;

      player = new SequencePlayer(activeRenderer, sequence, showFrame);
      player.loop = loopInput.checked;
      fpsInput.value = player.fps;
      frameSlider.max = String(player.length - 1);

      playbackBar.hidden = false;
      activeRenderer.resize();

      player.seek(0);
      setPlaying(true);

      setStatus(`Recorded 4D sequence: ${player.length} frames at ${player.fps} fps`);
    } catch (error) {
      if (token === generation) {
        console.error(error);
        setStatus(`Failed to load sequence: ${error.message}`);
      }
    }

    return;
  }

  // Live 3DGS reconstruction.
  if (mode === "live") {
    startLive3D();
  }
}

// Live 3DGS streaming from main.
function startLive3D() {
  setStatus("Connecting to live reconstruction...");

  lastLiveFrame = null;
  liveStats = "";

  const renderer = activeRenderer;
  const token = generation;

  stream = new SplatStream(
    LIVE_3D_WS_URL,
    (update) => {
      if (token !== generation || activeRenderer !== renderer) return;

      renderer.applyUpdate(update);
      lastLiveFrame = update.frame;
    },
    setStatus,
    () => {
      if (token !== generation) return;
      retryButton.hidden = false;
      setStatus("Live 3DGS offline. Run npm run live3d in splat-viewer, then reconnect.");
    }
  );

  stream.connect();
}

// Live 4DGS streaming from cgs-live (ClipGStream).
function startClipGStream() {
  const renderer = new LiveSplatRenderer(viewport);
  activeRenderer = renderer;

  const token = generation;

  lastLiveFrame = null;
  liveBytesAt = { t: performance.now(), bytes: 0, mbps: 0 };

  setStatus("Connecting to ClipGStream...");

  stream = new LiveSplatStream(
    CGS_WS_URL,
    {
      onClose() {
        if (token !== generation) return;
        retryButton.hidden = false;
        setStatus("ClipGStream offline. Check the GPU server and SSH tunnel, or play the recording.");
      },
      onHello(hello) {
        if (token !== generation || activeRenderer !== renderer) return;

        renderer.setHello(hello);

        liveCameraSelect.replaceChildren(
          new Option("Start view (R)", "start"),
          ...hello.cameras.map(
            (c, i) =>
              new Option(
                `${c.name}${i < 10 ? ` (${(i + 1) % 10})` : ""}`,
                String(i)
              )
          )
        );

        liveCameraSelect.hidden = false;

        setStatus(
          `Connected: ${hello.cameras.length} rig cameras, ` +
          `${hello.frames_per_clip} frames per clip. ` +
          "Drag to look, WASD to move, Q/E down/up, " +
          "Shift faster, wheel: speed, 1-9/0: rig cameras"
        );
      },

      onResize(capacityRows) {
        if (token !== generation || activeRenderer !== renderer) return;

        renderer.setBuffer(stream.buffer, capacityRows);
      },

      onFrame(h) {
        if (token !== generation || activeRenderer !== renderer) return;

        lastLiveFrame = h;
      },

      onStatus(message) {
        if (token !== generation || activeRenderer !== renderer) return;

        setStatus(message);
      },
    },
    { verify: params.has("verify") }
  );

  stream.connect();
}

// ClipGStream rig camera selection.
liveCameraSelect.addEventListener("change", () => {
  const v = liveCameraSelect.value;

  if (!(activeRenderer instanceof LiveSplatRenderer)) return;

  if (v === "start") activeRenderer.resetCamera();
  else activeRenderer.goToCamera(Number(v));

  activeRenderer.renderer.domElement.focus();
});

loadButton.addEventListener("click", async () => {
  if (currentMode !== "3d" && currentMode !== "playback") return;

  defaultUrls[currentMode] = sceneInput.value;
  await switchMode(currentMode);
});

// Recorded 4D playback controls.
function showFrame(index) {
  if (!player) return;

  frameSlider.value = String(index);
  frameLabel.textContent = `${index + 1}/${player.length} (tick ${player.frame})`;
}

function setPlaying(playing) {
  if (!player) return;

  player.playing = playing;
  playButton.textContent = playing ? "Pause" : "Play";
}

playButton.addEventListener("click", () => setPlaying(!player?.playing));

frameSlider.addEventListener("input", () => {
  setPlaying(false);
  player?.seek(Number(frameSlider.value));
});

fpsInput.addEventListener("change", () => {
  if (player) player.fps = Math.max(1, Number(fpsInput.value) || 15);
});

loopInput.addEventListener("change", () => {
  if (player) player.loop = loopInput.checked;
});

window.addEventListener("keydown", (event) => {
  if (!player || event.target instanceof HTMLInputElement) return;

  if (event.code === "Space") {
    event.preventDefault();
    setPlaying(!player.playing);
  } else if (event.code === "ArrowRight" || event.code === "ArrowLeft") {
    setPlaying(false);
    player.seek(player.index + (event.code === "ArrowRight" ? 1 : -1));
  }
});

resetButton.addEventListener("click", () => {
  activeRenderer?.resetCamera?.();
});

modeSelect.addEventListener("change", () => {
  switchMode(modeSelect.value === "4d" ? "playback" : modeSelect.value);
});

sourceButton.addEventListener("click", () => {
  switchMode(currentMode === "cgs" ? "playback" : "cgs");
});

retryButton.addEventListener("click", () => {
  switchMode(currentMode);
});

window.addEventListener("resize", () => {
  activeRenderer?.resize();
});

let lastAnimate = performance.now();

function animate(now) {
  requestAnimationFrame(animate);

  // Live 4DGS (ClipGStream): advance the live stream.
  if (stream instanceof LiveSplatStream && stream.tick(now)) {
    activeRenderer?.updateSplats?.(stream.rows);
  }

  // Recorded 4D playback: advance the sequence.
  player?.tick((now - lastAnimate) / 1000);

  if (player && !player.playing) setPlaying(false); // reached the end without loop

  lastAnimate = now;

  // Render whichever mode is currently active.
  activeRenderer?.render();

  frames++;

  if (now - lastStatsTime >= 1000) {
    renderFPS = Math.round(
      (frames * 1000) / (now - lastStatsTime)
    );

    frames = 0;
    lastStatsTime = now;

    let liveInfo = "";

    // ClipGStream streaming statistics.
    if (stream instanceof LiveSplatStream) {
      const t = performance.now();

      liveBytesAt.mbps =
        (8 * (stream.bytes - liveBytesAt.bytes)) /
        ((t - liveBytesAt.t) * 1000);

      liveBytesAt = {
        t,
        bytes: stream.bytes,
        mbps: liveBytesAt.mbps,
      };

      const h = lastLiveFrame;

      liveInfo = h
        ? ` | clip ${h.clip} frame ${h.frame}` +
          ` | ${(stream.rows / 1000).toFixed(0)}k splats` +
          ` | ${liveBytesAt.mbps.toFixed(1)} Mbit/s` +
          ` | ${stream.stats.fulls} full` +
          (stream.verify
            ? ` | crc errors ${stream.stats.crcErrors}`
            : "")
        : " | waiting for frames";
    }

    // Live 3DGS reconstruction statistics.
    else if (stream instanceof SplatStream) {
      const { messages, bytes } = stream.takeStats();

      liveStats =
        ` | ${messages} msg/s, ${(bytes / 1e6).toFixed(2)} MB/s`;

      liveInfo = ` | Frame: ${lastLiveFrame ?? "--"}${liveStats}`;
    }

    // Gaussian count for the active renderer.
    const count = activeRenderer?.splatCount;
    const countInfo = count
      ? ` | Gaussians: ${count.toLocaleString()}`
      : "";

    statsElement.textContent =
      `FPS: ${renderFPS}${countInfo}${liveInfo}`;
  }
}

requestAnimationFrame(animate);

// Older ClipGStream servers redirect to ?mode=live on their HTTP port.
const requested = params.get("mode");
const legacyGPU = requested === "live" && location.port === "8765" && !params.has("ws3d");
if (legacyGPU || requested === "cgs") switchMode("cgs");
else if (requested === "4d" || requested === "playback") switchMode("playback");
else switchMode(["2d", "live"].includes(requested) ? requested : "3d");
