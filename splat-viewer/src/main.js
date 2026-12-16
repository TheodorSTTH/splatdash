import "./style.css";

import { Splat3DRenderer } from "./renderers/Splat3DRenderer.js";
import { Splat2DRenderer } from "./renderers/Splat2DRenderer.js";
import { SplatStream } from "./networking/SplatStream.js";
import { parseSequence, SequencePlayer } from "./networking/sequence.js";

const viewport = document.getElementById("viewport");
const modeSelect = document.getElementById("mode");
const sceneInput = document.getElementById("scene-url");
const loadButton = document.getElementById("load-scene");
const resetButton = document.getElementById("reset-camera");
const statusElement = document.getElementById("status");
const statsElement = document.getElementById("stats");
const playbackBar = document.getElementById("playback");
const playButton = document.getElementById("play-pause");
const frameSlider = document.getElementById("frame-slider");
const frameLabel = document.getElementById("frame-label");
const fpsInput = document.getElementById("fps");
const loopInput = document.getElementById("loop");

// URL options: ?ws=ws://host:port  &up=y (default z, like our captured scenes)
//              ?mode=playback&seq=/sequence.gsq  (open a recorded 4D sequence directly)
const params = new URLSearchParams(location.search);
const defaultUrls = { "3d": sceneInput.value, playback: params.get("seq") ?? "/sequence.gsq" };
if (params.get("mode")) modeSelect.value = params.get("mode");
const wsUrl = params.get("ws") ?? `ws://${location.hostname || "localhost"}:8765`;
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
let liveStats = "";

function setStatus(message) {
  statusElement.textContent = message;
}

function cleanup() {
  stream?.disconnect();
  stream = null;
  player = null;
  playbackBar.hidden = true;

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

  const usesUrl = mode === "3d" || mode === "playback";
  if (usesUrl && mode !== currentModeUrl) {
    sceneInput.value = defaultUrls[mode];
    currentModeUrl = mode;
  }
  sceneInput.disabled = !usesUrl;
  loadButton.disabled = !usesUrl;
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

  if (mode === "playback") {
    setStatus(`Loading ${sceneInput.value}...`);
    try {
      const response = await fetch(sceneInput.value);
      if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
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
      setStatus(`4D sequence: ${player.length} frames at ${player.fps} fps`);
    } catch (error) {
      if (token === generation) {
        console.error(error);
        setStatus(`Failed to load sequence: ${error.message}`);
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
  if (currentMode !== "3d" && currentMode !== "playback") return;
  defaultUrls[currentMode] = sceneInput.value;
  await switchMode(currentMode);
});

function showFrame(index) {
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
  switchMode(modeSelect.value);
});

window.addEventListener("resize", () => {
  activeRenderer?.resize();
});

let lastAnimate = performance.now();

function animate(now) {
  requestAnimationFrame(animate);

  player?.tick((now - lastAnimate) / 1000);
  if (player && !player.playing) setPlaying(false); // reached the end without loop
  lastAnimate = now;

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