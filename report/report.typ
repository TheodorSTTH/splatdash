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

A person in a video call can turn their head, but the viewer cannot
move around them to see another angle. For extended reality, we wanted
to give the viewer control of the viewpoint while the person moves.
How much motion and facial detail can a browser show when the scene
is reconstructed from several cameras?

We first studied a simpler case in NTNU's Vizlab. Four cameras recorded a
bottle rolling across a table. We fitted the motion offline so that a viewer
could pause the roll and move around the reconstruction. We then explored
a harder problem with a seated participant. Here the scene changes as the
cameras send images, and the viewer receives updates while training continues.

= Project description

== Background and objectives

We evaluated three parts of SplatDash separately.

+ *Reconstruct a static scene.* We compared rendered views of the Nerfstudio
  `poster` scene with photographs withheld from training @datasets.
+ *Recover rigid motion.* We measured how far the tracker followed the bottle
  and how much data the viewer saved by reusing the stationary room.
+ *Stream a changing scene.* We extended ClipGStream @clipgstream to process
  incoming camera images and send reconstructed Gaussians to the browser.
  We examined head motion and facial detail in a recorded demonstration.
  A separate replay of the N3DV cooking scene provided repeatable measurements
  of training time, delay and network traffic @live-pipeline.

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

A single rotation and translation preserve the distances between points
on the bottle. This assumption breaks down for a face. When a person
speaks, the lips move relative to the cheeks even if the head stays still.

For the participant demonstration we used ClipGStream's time-dependent
scene model @clipgstream. It groups Gaussians around reference points
called anchors. The trainer reuses the reference scene and adds anchors
to represent changes in later clips. This lets different parts of the
scene move independently. The model treats the face as part of the scene
and does not explicitly track landmarks or classify expressions.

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

== Recorded bottle playback

The dynamic trainer freezes the background. It projects candidate 3D
locations into the camera masks and retains their common volume, called
the visual hull. This gives an initial approximation of the bottle.
After fitting the first frame, the trainer estimates a rigid pose for
each following frame.

The sequence packer writes a GSQ file. The first message sets the entire
scene. Subsequent messages identify which parameters to replace. The
browser applies these updates during playback and renders the scene with
Three.js and Spark @splatdash @sequence.

== From camera frames to the browser

The capture computer sends timestamped JPEG frames over one TCP connection
per camera through an SSH tunnel. The receiver aligns frames by timestamp
and groups them into 25-frame clips. At 25 frames per second, each clip
covers one second. If a camera misses a frame, the receiver can repeat its
last image. This keeps the other cameras moving forward, although a repeated
image can place a moving face at different poses in different views @live-pipeline.

The GPU server uses the first clip to estimate camera poses and lens
distortion with COLMAP, build a dense point cloud and train a reference
model. A fixed rig can reuse an earlier calibration. As new clips arrive,
the trainer updates the model and saves a checkpoint for each clip.

The server decodes the trained model into Gaussians and packs each into
16 bytes for Spark. A browser joining the stream receives a full scene.
Subsequent WebSocket messages carry compressed changes relative to the
state held by that browser. If a client falls behind, the server skips
intermediate frames and sends the latest changes. This limits network
queuing, although it cannot remove the delay introduced by training
@live-pipeline.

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

== Facial streaming in the browser

For the facial demonstration, ClipGStream ran on ReLU's GPU server.
The server reconstructed the participant and streamed Gaussian updates
to the laptop, where the browser rendered the selected viewpoint. Viewing
this scene interactively requires access to the server and either an active
capture or a replay of the saved checkpoints. The local viewer includes
the bottle recording only.

The demonstration recording shows a seated participant behind the
laptop displaying the reconstruction. Compare the participant's head
with the head on the screen in @face-demo. At 01:23 the participant is
leaning to one side while the rendered head is closer to upright. At
01:59 a pronounced tilt is visible on the screen.

#figure(
  grid(columns: (1fr, 1fr), gutter: 8pt,
    image("report_picture/live-83.jpg", width: 100%),
    image("report_picture/live-119.jpg", width: 100%),
  ),
  kind: image,
  caption: [Participant and browser view at 01:23 (left) and 01:59 (right)
    in the team's recording. These samples show different poses. The interval
    between them is not a latency measurement.],
) <face-demo>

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

== Live 3DGS and facial streaming

The participant's head outline, upper body and changes in orientation
are visible in @face-demo. The eye and mouth regions appear blurred and
fragmented. Filming a display also loses detail, so we cannot attribute
all of the blur to the reconstruction. The recording demonstrates head
motion but leaves the accuracy of small expressions and lip movements
unverified.

To measure processing speed under repeatable conditions, the project team
replayed the N3DV cooking sequence as 12 camera streams at 640 by 480 pixels
and 25 frames per second on an RTX PRO 4500 @live-pipeline. The timings in
@live-delay describe that replay. We did not measure the participant's
camera-to-display delay.

#figure(
  table(
    columns: (1fr, auto, auto),
    table.header([*Processing stage*], [*New calibration*], [*Reused calibration*]),
    [First source clip trained], [27 s], [13.4 s],
    [Approximate backlog during training], [25 s], [12.4 s],
  ),
  caption: [Training delay in the N3DV replay. The first row starts when
    the server receives the complete reference clip.],
) <live-delay>

Later clips took about 0.98 seconds to train per second of input. This
explains why the system could keep pace while remaining many seconds
behind the cameras. Each new clip recovered only about 0.02 seconds of
the initial backlog. At the default viewer rate of 10 frames per second,
the replay used about 45 Mbit/s. Increasing the rate to 25 frames per
second raised traffic to about 120 Mbit/s @live-pipeline.

== Conclusion

The bottle experiment showed the value of separating rigid motion from
the stationary room. Reusing the background reduced the playback payload
by about 94%, although tracking failed near the backdrop. The participant
demonstration extended the browser to a changing scene and made head
motion visible from a virtual viewpoint.

For a conversation, the main challenge is how soon a viewer sees a
response. Reusing calibration roughly halved the training delay in the
replay, yet the remaining delay would still disrupt a conversation.
A follow-up experiment should record a common time reference at capture
and display, then compare the eyes and mouth against a camera withheld
from training during a sequence of blinks and spoken phrases.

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

== Running the live pipeline

The viewer offers two streaming modes. *Live 3DGS* uses the separate
development server in `splat-viewer/backend/`. For the participant
demonstration use *Live 4DGS (ClipGStream)*. The following example
reproduces the pipeline with recorded camera input. It requires a Linux
GPU session with the ClipGStream CUDA environment, a prepared N3DV
dataset and a fresh run directory @live-pipeline.

From the repository root on the GPU host, build the viewer and start
the pipeline. The server hosts the built viewer on port 8765.

```bash
npm --prefix splat-viewer ci
npm --prefix splat-viewer run build
cd ClipGStream
.venv/bin/python -m live.pipeline --cams 12 \
  --run /dev/shm/clipgs_live/demo
```

In a second terminal on the GPU host, start the replay from the repository root.

```bash
cd ClipGStream
.venv/bin/python -m live.fake_client --src data/n3dv_sear_steak \
  --cams 12 --frames 300 --seconds 60
```

Forward port 8765 to the viewing computer with
`ssh -N -L 8765:127.0.0.1:8765 <gpu-host>` and open http://localhost:8765/.
After training starts, select a rig camera and check that the scene
updates as you move the virtual viewpoint. For physical capture, replace
the replay client with a sender following `ClipGStream/live/PROTOCOL.md`,
forward port 5000 and set `--cams` to the actual camera count.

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

All nine viewer tests passed again. The original run in @viewer-tests took 194.339 ms,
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

== Live stream checks

From `ClipGStream/`, run `python -m live.test_live` in the configured
environment. All eight receiver tests passed locally. They cover JPEG
handling, time alignment, dropped frames, disconnections, pauses, cleanup
and invalid inputs. The GPU codec tests run separately with
`python -m live.test_splats`.

With an active stream, run `npm run check-stream` from `splat-viewer/`.
The checker compares the decoded scene buffer against the server's
checksum. The project log reports matching checksums for clips 0 through
58 @live-pipeline. This checks data delivery. Assessing facial detail
requires comparing rendered images with camera views.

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

#figure(
  table(
    columns: (auto, 1fr, 1fr, 1fr, 1fr),
    align: (left, right, right, right, right),
    table.header([*Week*], [*Oscar*], [*Thelma*], [*Theodor*], [*Total*]),
    [46], [4], [4], [4], [12],
    [47], [0], [6], [0], [6],
    [48], [1], [7], [0], [8],
    [49], [4], [1], [2], [7],
    [50], [23], [0], [6], [29],
    [51], [7], [7], [22], [36],
    [*Sum*], [*39*], [*25*], [*34*], [*98*],
  ),
  caption: [Weekly project hours per member.],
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
- `ClipGStream/` — GPU training based on ClipGStream @clipgstream
- `ClipGStream/live/` handles camera input, calibration and browser streaming.

The Python modules `stream.py` and `sequence.py` document the binary
message and recording formats. The viewer decodes these messages in
`splat-viewer/src/networking/protocol.js`.
