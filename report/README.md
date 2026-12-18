# SplatDash report

The [report source](report.typ) uses the [NTNU Typst template](template.typ)
and [APA bibliography](refs.bib). From the repository root, run
`typst compile report/report.typ report/report.pdf` to rebuild the [PDF](report.pdf).

## Facial streaming demonstration

ClipGStream reconstructed the participant on ReLU's GPU server. The local
browser received Gaussian updates and rendered the scene. The bundled
recording contains the bottle roll. Viewing the participant interactively
requires access to the stream or a replay of the saved checkpoints.

The [01:23 still](report_picture/live-83.jpg) and [01:59 still](report_picture/live-119.jpg)
from `live3d.mov` show the participant and the browser view together. Compare
the head orientation across frames. The timestamps identify examples of motion
and cannot establish the delay between capture and display.

The viewer uses [Live 4DGS (ClipGStream)](../splat-viewer/README.md#live-4dgs-clipgstream)
for this demonstration. The separate Live 3DGS development server can replay
the bottle sequence without a GPU.

The PDF embeds the JPEGs in `report_picture/` and can be built without the movie.
The performance measurements come from the [N3DV replay](../ClipGStream/live/README.md).

## Rolling bottle visualisations

[The animation](report_picture/take02.gif) shows the bottle rolling across the Vizlab table
in `take_02`. It covers 71 frames from tick 85 to tick 225 in steps of two,
played at approximately 15 frames per second. [The still image](report_picture/tick155.png)
is frame 36, the midpoint of the animation.

Both images are side projections of the fitted 3D model. Each turquoise dot
marks the centre of one foreground Gaussian. The projection omits the room,
Gaussian sizes, opacity and original colours. The browser renderer uses
those properties to produce a fuller view of the scene.

## How the figures use the existing project

The only data file read to draw the GIF and PNG was
[`splat-viewer/public/sequence.gsq`](../splat-viewer/public/sequence.gsq).
This is the same recording that the browser opens in **4D playback**.
The [project README](../README.md#4d-our-own-takes) identifies it as the
Vizlab bottle take and explains why the distributed recording stops at
tick 225. The original camera footage and training checkpoints are unnecessary
for plotting the saved positions.

### From camera frames to the recording

| Stage | Project files | Contribution to the figures |
| --- | --- | --- |
| Capture and preparation | [Capture guide](../capture/README.md), [make_scene.py](../capture/make_scene.py) | Calibration establishes a table coordinate system in metres with Z pointing up. Comparing each camera frame with an empty-table view produces the foreground masks. |
| Static reconstruction | [train.py](../src/splatdash/train.py) | Fits the stationary scene. This supplies the background that the projection leaves out. |
| Bottle tracking | [dynamic.py](../src/splatdash/dynamic.py) | Uses the masks to initialise the bottle, then fits its rigid motion against the frozen background. It writes `background.ply` and one `frames/frame_<tick>.ply` per tick, preserving the order of the bottle's Gaussians. |
| Packing | [cli.py](../src/splatdash/cli.py), [sequence.py](../src/splatdash/sequence.py) | The `train4d` and `pack` commands call `sequence_messages()` and `write_sequence()` to combine the PLY files into a single GSQ recording. |
| Playback | [sequence.js](../splat-viewer/src/networking/sequence.js), [protocol.js](../splat-viewer/src/networking/protocol.js) | The browser parses the same frames and applies their updates. The report script decoded the positions independently in Python. |

### How the script identified the bottle

The Python script used the file layouts documented in
[sequence.py](../src/splatdash/sequence.py) and [stream.py](../src/splatdash/stream.py).
The outer `GSQ1` header gives the playback rate and message count. Each
length-prefixed `GSU1` message starts with a 24-byte header describing the
tick, update flags, fields, Gaussian count and starting index.

In this recording, the first message places the background before the
bottle. The next 70 messages all update positions and rotations starting
at index 49,972. That boundary identifies the foreground without having
to guess which points belong to the bottle from their colour or location.

| Zero-based indices | Count | Use in the projection |
| --- | ---: | --- |
| 0 to 49,971 | 49,972 | Omit the stationary background. |
| 49,972 to 55,692 | 5,721 | Draw one dot per Gaussian using its XYZ position. |

These ranges apply to this recording only. Other GSQ files can update
individual indices or reset the entire scene. The report projection uses
only positions because each frame already contains the transformed centres.
The rotation field describes the orientation of each Gaussian's shape.

## Drawing the figures

[render.py](figure_renderer/render.py) reproduces the original NumPy and
Pillow script. From the repository root, run the following command to
regenerate `report/report_picture/take02.gif` and `report/report_picture/tick155.png`.

```sh
uv run python report/figure_renderer/render.py
```

Append `--output-dir report/preview` to keep the current figures unchanged.
The script checks the frame headers against the bundled Vizlab take.
Using NumPy 2.5.4 and Pillow 13.0.0 reproduced both original files byte for byte.

1. Calculate the mean foreground position in the first and last frames.
   Subtract the first mean from the last in the horizontal XY plane and
   normalise the result to obtain the direction of travel.
2. Project each point onto that direction for its horizontal coordinate.
   Use its world Z coordinate for height. Keep the same axes for every frame.
3. Draw the points on an 800 by 340 pixel canvas at 11 pixels per centimetre.
   Place the initial foreground centre at the 8 cm mark and draw grid lines
   every 10 cm. Encode the frames as a looping GIF and save tick 155 as a PNG.

The horizontal scale has a local origin. To estimate travel, compare the
centre positions across frames. The fitted centre moves about 47 cm
horizontally. This estimate comes from the reconstruction and has no
independent physical measurement for comparison.

## Video (presentation)
coming soon