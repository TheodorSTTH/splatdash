# SplatDash web viewer

Explore the Vizlab scene, replay a bottle roll or watch a changing scene from a virtual camera.

## Run

With Node.js 22.12+ and npm installed, run these commands from `splat-viewer/`.

```sh
npm ci
npm run dev
```

Open http://localhost:5173/ and select a mode.

- **Static 3DGS** displays the room. To load your own model, put a `.ply` or `.spz` file in
  `public/`, enter its path (for example `/model.ply`) and click **Load scene**.
- **4D playback** plays the bottle recording. Press Space to pause or resume and use
  the arrow keys to step through frames.
- **[Live 3DGS](#live-3dgs)** receives simulated or recorded updates from a local Python server.
- **[Live 4DGS (ClipGStream)](#live-4dgs-clipgstream)** receives scenes reconstructed on a GPU.

## Live 3DGS

With Vite running, open another terminal in `splat-viewer/`. Run one command at a time.

```sh
# Animated stick figure
uv run python backend/stream_server.py

# Mock animation applied to the static room
uv run python backend/stream_server.py --ply public/scene.ply

# Recorded bottle roll
uv run python backend/stream_server.py --sequence public/sequence.gsq
```

Select **Live 3DGS** at http://localhost:5173/. The server controls playback over
`ws://localhost:8765`. For local pausing and seeking, use **4D playback** instead.
Stop the server with Ctrl+C before opening a ClipGStream tunnel on port 8765.

## Live 4DGS (ClipGStream)

Start the [GPU pipeline](../ClipGStream/live/README.md#run-it) with a capture client
or recorded input. Build the viewer on the GPU host using `npm ci` and `npm run build`
inside `splat-viewer/`. For a remote host, run the following on the viewing computer,
replacing `GPU_HOST` with your SSH host name.

```sh
ssh -N -L 8765:127.0.0.1:8765 GPU_HOST
```

Keep the tunnel open. Go to http://localhost:8765/ for the built viewer.
If you already have Vite running at http://localhost:5173/, choose **Live 4DGS
(ClipGStream)** there. Vite forwards `/ws` to the GPU server. The first scene can
take several seconds to appear while the reference clip trains.

| Action | Control |
| --- | --- |
| Look around | Drag |
| Move horizontally | W, A, S, D |
| Move down or up | Q or E |
| Change movement speed | Mouse wheel |
| Jump to a capture viewpoint | Camera menu or keys 1 through 9 and 0 |
| Return to the initial view | R |

## Stream checks

- **Live 3DGS** — With the bottle replay running, check that the bottle moves and
  returns to its starting pose after 71 frames. The table should stay fixed.
- **ClipGStream** — Run `npm run check-stream` from `splat-viewer/` with the GPU
  stream active. The checker samples 15 seconds and reports frame rate, bandwidth,
  gaps and checksum errors. Expect at least two frames and zero CRC errors.
  This checks the decoded data. Inspect the browser separately for visual quality.

If the checker receives no frames, confirm that the GPU server has finished its
first clip and that port 8765 reaches ClipGStream. The local Python demo uses
a different message format on the same default port.

## Tests

Run `npm test` from this directory. Four tests cover sequence parsing and playback.
Five cover Gaussian updates, resets and bounds.

| Test name | Result | Duration (ms) |
| --- | --- | ---: |
| parses fps, frames and messages | Passed | 2.5242 |
| rejects other files | Passed | 0.3764 |
| seeking back replays from the first frame | Passed | 0.4865 |
| playback advances with time and loops | Passed | 0.5072 |
| dense update fills Gaussians and defaults missing fields | Passed | 3.1388 |
| indexed update changes only the given fields of the given Gaussians | Passed | 0.7501 |
| new Gaussians past a gap: skipped slots stay invisible | Passed | 0.5472 |
| reset drops existing Gaussians | Passed | 0.4151 |
| bounds ignore invisible Gaussians | Passed | 0.7439 |

**Full run:** 9 passed, 0 failed, 0 cancelled, 0 skipped, 0 todo.
The total duration of 194.339 ms includes test runner overhead.

Run `npm run build` to create a production build in `dist/`.
