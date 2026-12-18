#import "template.typ": project

#show: project.with(
  title: "SplatDash: Towards Real-Time 3D Gaussian Splatting for Facial and Dynamic Scene Streaming",
  department: "Department of Computer Science",
  course: "IDATT2505 Extended Reality (XR)",
  authors: ("Thelma Duong", "Oscar Kehinde Asplin Martins", "Theodor Strøm-Thrane",),
  date: datetime(year: 2026, month: 12, day: 17),
)

#show raw: set text(size: 8pt)

= Introduction

In a conventional video, pausing a rolling bottle also fixes the viewer's
position. In SplatDash, the viewer can pause the roll and move around the
table. This raises a practical question for extended reality. How well can
we reconstruct a moving object when all four cameras observe it from one
side?

We explored this question by recording a bottle rolling across a table in
NTNU's Vizlab. We represented the room and bottle as collections of coloured,
partially transparent 3D Gaussians. By separating the bottle from the room,
we could reconstruct the background once, estimate the bottle's motion and
replay the result from different viewpoints in a browser.

= Project description

== Background and objectives

We divided the project into three tasks so that we could evaluate each part
of the system separately.

+ *Reconstruct a static scene.* We used the Nerfstudio `poster` dataset to
  compare rendered views with photographs withheld from training @datasets.
+ *Recover motion.* We used the Vizlab recording to test how long the
  tracker could follow the bottle while preserving its shape.
+ *Deliver the scene to a browser.* We measured how much data we could
  save by sending only the changes between frames.

The proof of concept supports static reconstruction and interactive playback
of recorded motion. We fit the Vizlab sequence offline before opening it in
the browser.

To explore the cost of
fitting motion closer to capture time, we also evaluated an existing GPU
pipeline, ClipGStream, on a separate cooking sequence @clipgstream @benchmark.

== Constraints

Four views leave parts of the bottle poorly observed. Errors in camera
calibration or foreground masks can shift the estimated object boundary.
A laptop CPU also limits image resolution and the number of Gaussians that
can be optimised. We therefore provide a small CPU configuration
and a CUDA path for larger runs. The Vizlab demonstration assumes a fixed
background and one rigid object. These assumptions exclude deformation
and independent motion of several objects within the same foreground model.


= Theory and design choices

== Camera geometry

A camera's intrinsic parameters describe how points project onto its image.
Its pose places it relative to the scene. Structure from motion uses features
matched across photographs to estimate camera geometry and sparse 3D points
@colmap. In Vizlab, a ChArUco calibration board provides a metric reference.
COLMAP combines phone photographs with frames from the fixed cameras while
keeping the calibrated Blackfly intrinsics fixed @capture. Aligning the result
to the table makes a displacement in metres meaningful.

== Gaussian splatting

Each Gaussian has a centre, scale along three axes, orientation, opacity
and colour parameters @gaussian-splatting. Projecting it into the camera produces an
elliptical footprint. The renderer combines overlapping footprints in
depth order, allowing partially transparent regions to contribute to the
same pixel. A differentiable renderer lets training use image errors to
adjust the 3D parameters.

Spherical harmonics allow colour to vary with viewing direction. Degree
zero gives each Gaussian a constant colour, reducing the parameter count
for the CPU background run at the expense of view-dependent highlights.
The renderer interface supports gsplat CUDA kernels and a PyTorch CPU
implementation @gsplat @torch-gsplat. Sharing the interface keeps the camera model, loss
function and export code consistent across devices.

== Choosing a motion model

With cameras on one side of the table, several arrangements of Gaussians
can produce similar images. When we allowed each Gaussian to move
independently, the bottle lost its shape within about ten frames @splatdash.
We therefore treated it as a rigid body.

A rigid transform
gives every foreground Gaussian the same rotation and translation, preserving
distances within the object. This makes the bottle easier to track and
keeps its Gaussian indices stable for playback. A bending object would
require a more flexible model.


= System implementation

== Capture and preparation

The capture scripts apply common settings to four Blackfly S cameras,
record software-triggered Bayer frames and convert them to colour images.
Calibration and scene preparation produce camera poses, images and a
sparse point cloud. The static scene combines phone photographs with
empty-table views. Foreground masks identify the bottle in the moving
sequence @capture.

As @rig shows, all four cameras faced the same side of the table. The
different angles gave us overlapping views of the tabletop, but the side
of the bottle facing the cardboard backdrop remained difficult to observe.

#figure(
  grid(
    columns: (1fr, 1fr),
    gutter: 5pt,
    image("report_picture/footage_picture/20261217_143234.jpg", width: 100%),
    image("report_picture/footage_picture/20261217_143257.jpg", width: 100%),
    image("report_picture/footage_picture/20261217_143225.jpg", width: 100%),
    image("report_picture/footage_picture/20261217_143342.jpg", width: 100%),
  ),
  kind: image,
  caption: [Vizlab camera rig. The front views show the four tripods and
    cabling. The side views show the distance between the cameras and the backdrop.],
) <rig>

The printed patterns on the table provided reference points for calibration.
@tabletop shows the setup with two table tennis paddles. The motion
experiment described in this report used a rolling bottle.

#figure(
  image("report_picture/footage_picture/IMG_4727.JPG", width: 66%),
  caption: [Tabletop detail showing the ChArUco board on the left and
    a second set of markers near the far edge.],
) <tabletop>

== Static reconstruction

The data loader converts OpenGL camera poses into OpenCV world-to-camera
transforms and reserves every eighth photograph for evaluation. The sparse
points initialise the Gaussian centres. At each training step the renderer
predicts an image and Adam updates the model using the loss

$ L = 0.8 times "MAE" + 0.2 times (1 - "SSIM") $

Mean absolute pixel error (MAE) measures differences in pixel values. Structural similarity
(SSIM) also accounts for local contrast and structure. During training,
cloning and splitting add detail while pruning removes unnecessary
Gaussians. A limit on the population bounds memory use. When space is
scarce, the trainer prioritises Gaussians with large gradients @splatdash.

== Motion and delivery

The dynamic trainer freezes the background. It projects candidate 3D
locations into the camera masks and retains their common volume, called
the visual hull. This gives an initial approximation of the bottle.
After fitting the first frame, the trainer estimates a rigid pose for
each following frame.

The sequence packer writes a GSQ file. The first message sets the entire
scene. Subsequent messages identify which parameters to replace. The
browser applies these updates during playback and renders the scene with
Three.js and Spark @splatdash @sequence.

= Product demonstration

// When the walkthrough is ready, set this to the examiner-accessible video URL.
#let walkthrough = ""
#if walkthrough != "" [
  #link(walkthrough)[*Watch the SplatDash walkthrough*] --
  The video shows the static scene and interactive playback of the recorded roll.
]

== Comparing a rendered view with a photograph

The two images in @poster show the same viewpoint in the `poster` scene.
The reconstruction captures the angle of the folding chair and the position
of the shelves. The floorboards and objects on the shelves appear blurred.
This comparison illustrates which details survive when training at low
resolution.

#figure(
  image("report_picture/poster-comparison.png", width: 52%),
  caption: [CPU reconstruction (left) and held-out photograph (right) for frame 00001 of the poster scene.],
) <poster>

== Following the bottle

In the browser, open *Static 3DGS* and load `/scene.ply` to inspect the
empty table. Switch to *4D playback* to see the bottle roll across it.
Press Space to pause, change the viewpoint and use the arrow keys to step
through the recording. The table should stay in place as the bottle moves.
Setup instructions appear in @setup.

The recording uses every second capture tick from 85 through 225. The
companion animation (`report_picture/take02.gif`) isolates the motion by showing only the
centres of the bottle's Gaussians. Each dot is projected onto a vertical
plane along the direction of travel. The horizontal scale has a local origin.

#figure(
  image("report_picture/tick155.png", width: 90%),
  caption: [Side projection of the bottle at tick 155, halfway through the recorded roll.],
) <bottle>

At the midpoint (@bottle), the neck points up and to the left. Comparing
this frame with the animation makes it easier to see how the bottle rotates
as it travels.

= Evaluation and conclusion <evaluation>

== Static reconstruction

After 1,000 CPU training steps at one-eighth resolution, the `poster`
model contained 29,905 Gaussians. Across 13 held-out views, the mean peak
signal-to-noise ratio (PSNR) was 24.71 dB and the mean structural similarity
(SSIM) was 0.867 @poster-results. Higher PSNR indicates lower squared pixel error for
a fixed intensity range. The blurred floorboards in @poster illustrate why
we also inspect individual views. An average over an image can conceal the
loss of detail in a small region.

== Tracking the Vizlab bottle

In the Vizlab run, the bottle travelled approximately 45 cm. Per-camera
PSNR ranged from 19 to 25 dB at one-eighth resolution @splatdash. The room
occupies most of each image, so these scores alone cannot establish how
accurately the tracker followed the bottle.

The saved sequence contains 71 frames at 15 frames per second. The mean
foreground position changes by about 47 cm horizontally between the first
and last frames. This is a measurement of the fitted model. Independent
physical measurements would be needed to establish tracking accuracy.
Tracking was lost near the backdrop after tick 225, so the distributed
sequence ends there.

== Data required for playback

The first message contains 55,693 Gaussians. Each of the 70 following
messages updates position and rotation for 5,721 foreground Gaussians.
The file occupies 14.33 MB. Sending a full 3,118,832-byte snapshot
for each of the 71 frames would require about 221.4 MB. Reusing the background
and unchanged fields therefore reduces the payload by about 94% for this
take, before transport overhead @sequence.

== Training time

The Vizlab CPU run took roughly 40 seconds per fitted frame @splatdash. Smooth playback
is possible because fitting happens beforehand. In a separate experiment
on the N3DV sear_steak scene, the ClipGStream benchmark reports that
training a 25-frame source clip on an RTX PRO 4500 fell from 2.69 to
0.97 seconds. Test-camera PSNR fell from 28.2 to 27.8 dB @benchmark. The faster
configuration uses 110 iterations and starts at lower resolution. These
timings exclude initial reference training and do not measure end-to-end
camera-to-browser latency. The scenes and hardware differ, so these figures
cannot establish a speedup over the Vizlab trainer.

== Live 3DGS

\[insert info about live3d here\]

== Conclusion

SplatDash demonstrates static reconstruction, rigid motion tracking and
interactive playback of a captured event. The most useful design decision
was to separate the stationary room from the bottle. It reduced both the
number of unknowns during tracking and the amount of data sent per frame.
The remaining weakness is tracking where the bottle approaches the
backdrop. A useful follow-up would repeat the take with a camera on the
opposite side and compare foreground-only errors and the last successfully
tracked tick under the same training budget.


= Installation and testing <setup>

== Browser demonstration

Use a recent Node.js installation with npm. From the repository root run

```powershell
cd splat-viewer
npm ci
npm run dev
```

Open http://localhost:5173/ and select *4D playback*.
Verify that pausing
stops the bottle, stepping changes its pose and seeking back restores
the earlier frame. The background should remain fixed at a fixed viewpoint.

== Python setup and static training

Install uv and use Python 3.13 as pinned by the project. From the root run

```powershell
uv sync
uv run splatdash train --device cpu --scene poster
```

The first run needs network access for dependencies and the Nerfstudio
poster dataset @datasets. The default CPU run uses 1,000 steps. For an NVIDIA
system with a compatible CUDA environment, use --device cuda. Inspect the
new `runs/poster-<timestamp>/` directory. Check config.json for the settings
and metrics.json for PSNR and SSIM. In renders/ compare the prediction on
the left with the held-out photo on the right. The exported point_cloud.ply
can be copied into splat-viewer/public/ and loaded as /point_cloud.ply.

== Automated tests

From the repository root run

```powershell
uv run pytest
npm --prefix splat-viewer test
```

The Python suite covers data loading, rendering, training, motion, file
handling and stream messages. On the test machine, 49 Python tests passed
and the CUDA test was skipped because no compatible GPU was available.

All nine viewer tests passed (@viewer-tests). The full run took 194.339 ms,
including test runner overhead. The individual timings measure test execution,
not browser rendering speed.

#figure(
  {
    set text(size: 9pt)
    table(
      columns: (1fr, auto, auto),
      align: (left, center, right),
      table.header([*Test name*], [*Result*], [*Duration (ms)*]),
      [parses fps, frames and messages], [Passed], [2.5242],
      [rejects other files], [Passed], [0.3764],
      [seeking back replays from the first frame], [Passed], [0.4865],
      [playback advances with time and loops], [Passed], [0.5072],
      [dense update fills Gaussians and defaults missing fields], [Passed], [3.1388],
      [indexed update changes only the given fields of the given Gaussians], [Passed], [0.7501],
      [new Gaussians past a gap: skipped slots stay invisible], [Passed], [0.5472],
      [reset drops existing Gaussians], [Passed], [0.4151],
      [bounds ignore invisible Gaussians], [Passed], [0.7439],
    )
  },
  kind: table,
  caption: [Viewer tests for sequence playback and Gaussian state updates.],
) <viewer-tests>

== Reproducing the Vizlab fit

This optional step requires the prepared Vizlab session. The public viewer
files alone cannot reproduce training. For a new capture, follow the capture guide @capture in
a separate Python environment compatible with the camera SDK and PySpin.
With the original session available, use the following PowerShell commands.

```powershell
uv run splatdash train --scene-dir data/20261213/scenes/static `
  --downscale 8 --steps 2000 --sh-degree 0 --max-gaussians 50000 `
  --output-dir runs/20261213_static_d8
uv run splatdash train4d --take-dir data/20261213/scenes/take_02 `
  --background runs/20261213_static_d8/point_cloud.ply --ticks `
  85:236:2 --output-dir runs/take_02_4d_d8
```

Inspect the frames after tick 225 for tracking loss. The command includes
these later frames for evaluation. The bundled demonstration ends earlier.


#pagebreak(weak: true)
#bibliography("refs.bib", title: "References", style: "apa")

#pagebreak()
#set heading(numbering: "A")
#counter(heading).update(0)
= Weekly work record

The team recorded 67 hours across weeks 46 to 51. Week 50 accounted for
29 hours, the largest share of the total.

#figure(
  table(
    columns: (auto, 1fr, 1fr),
    table.header([*ISO week*], [*Dates in 2026*], [*Team hours*]),
    [46], [09 Nov - 15 Nov], [12],
    [47], [16 Nov - 22 Nov], [6],
    [48], [23 Nov - 29 Nov], [8],
    [49], [30 Nov - 06 Dec], [5],
    [50], [07 Dec - 13 Dec], [29],
    [51], [14 Dec - 17 Dec], [7],
    table.cell(colspan: 2)[*Final sum*], [67],
  ),
  caption: [Weekly project hours.],
)

= Repository, access and source code

- *GitHub project* — https://github.com/TheodorSTTH/splatdash
// Add the NTNU GitLab URL and verify examiner access before submission.

== Source code guide

- `capture/` — Camera control, calibration and scene preparation
- `src/splatdash/` — Training, rendering, export and stream encoding
- `torch-gsplat/` — PyTorch renderer
- `splat-viewer/src/` — Browser interface, rendering and message decoding
- `splat-viewer/backend/` — Python WebSocket demonstration server
- `tests/` — Python regression and integration tests
- `ClipGStream/` — Separate GPU experiments based on ClipGStream @clipgstream

The Python modules `stream.py` and `sequence.py` document the binary
message and recording formats. The viewer decodes these messages in
`splat-viewer/src/networking/protocol.js`.
