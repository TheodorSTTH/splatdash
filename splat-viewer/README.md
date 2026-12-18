# SplatDash web viewer

Explore the Vizlab scene, replay a bottle roll or watch a changing scene from a virtual camera.

## Run

With Node.js 22.12+ and npm installed, run these commands from `splat-viewer/`.

```sh
npm ci
npm run dev
```

Open http://localhost:5173/ and select a mode.

- **Static 2DGS** displays the built-in 2D example.
- **Static 3DGS** displays the room. To load your own model, put a `.ply` or `.spz` file in
  `public/`, enter its path (for example `/model.ply`) and click **Load scene**.
- **[Live 3DGS](#live-3dgs)** receives simulated or recorded updates from a local Python server.
- **[Live 4DGS](#live-4dgs-clipgstream)** starts with the bottle recording. Press Space to pause
  and the arrow keys to step. Select **Connect ClipGStream** for the GPU stream.
  **Play recording** returns to the file without a server.

## Live 3DGS

With Vite running and uv installed, open another terminal at the repository
root or in `splat-viewer/`. Run one command at a time. The default
[`stick_figure()`](backend/stream_server.py) generates a test model to exercise
WebSocket updates without cameras or a GPU.

```sh
# Animated stick figure
npm run live3d

# Mock animation applied to the static room
npm run live3d -- --ply public/scene.ply

# Recorded bottle roll
npm run live3d -- --sequence public/sequence.gsq
```

Select **Live 3DGS** at http://localhost:5173/. The server controls playback over
`ws://localhost:8765`. If you started the server after selecting the mode, click **Reconnect**.
Stop the server with Ctrl+C before opening a ClipGStream tunnel on port 8765.

## Live 4DGS (ClipGStream)

The [person shown in the report](../report/README.md#facial-streaming-demonstration)
was reconstructed on ReLU's GPU server. Viewing that scene requires server access and an active stream or checkpoint replay. **Connect ClipGStream** displays whatever scene
the GPU server is sending. Reproducing the facial demo requires the original
session or a replay of its saved model checkpoints. The bundled `sequence.gsq`
contains the bottle roll.

Start the [GPU pipeline](../ClipGStream/live/README.md#run-it) with a capture client
or recorded input. Build the viewer on the GPU host using `npm ci` and `npm run build`
inside `splat-viewer/`. For a remote host, run the following on the viewing computer,
replacing `GPU_HOST` with your SSH host name.

```sh
ssh -N -L 8765:127.0.0.1:8765 GPU_HOST
```

Keep the tunnel open. Go to http://localhost:8765/ for the built viewer.
If you already have Vite running at http://localhost:5173/, choose **Live 4DGS**
and click **Connect ClipGStream**. Vite forwards `/ws` to the GPU server. The first scene can
take several seconds to appear while the reference clip trains. If the connection
is refused, check the SSH tunnel and server, then click **Reconnect**.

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
