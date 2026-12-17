# SplatDash web viewer

Explore the Vizlab scene and play back the recorded bottle roll.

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
- **Live 3DGS** is a work in progress. Instructions will follow once it is ready.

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
