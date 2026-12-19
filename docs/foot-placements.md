# Final settled foot placements

This feature is in PixelCue `0.12.0.dev0`; it is not a published stable release.
It adds sequential locomotion analysis to PixelCue. Its
result is a list of placements, with one event for each subject/foot stance.
It supports human bipeds, quadrupeds and custom foot layouts through an explicit
observations adapter.

## What the selected frame means

The primary frame is the **first frame of the final confirmed settled position**
in a stance. A foot can touch the ground, roll forward, slide, then stop; the
returned mask belongs to that final position. Confirmation uses consecutive
frames, and selection waits until the stance ends or the analysed clip ends.
This is an offline analysis and does not claim zero-latency live detection.

If the video or requested interval ends before the next swing, the event still
contains the last confirmed settled position but has `stance_complete=false`
and `truncated=true`. Only an observed lift-off completes a stance. This makes
the useful result available without claiming to know whether the foot moves
again after the clip ends. Tracking loss and discontinuities also leave an
incomplete stance. Check these event fields independently of the overall status:
`completed` means the requested interval was processed, not that every stance
ended within it.

`min_contact_frames` controls how many consecutive frames confirm a stable
plateau. The engine keeps the beginning of the last stable plateau before the
next swing; it does not move the result to the last frame of an otherwise
unchanged standing foot. Movement and pose confidence thresholds remain
configurable because perspective, source frame rate and foot size affect them.
An already planted foot at the start is marked as an initial contact; its actual
landing was not observed.

The motion threshold compares landmark displacements with subject height.
Adjacent-frame comparisons use decoded timestamp differences normalized to a
30 fps reference, while total drift from a plateau anchor stays bounded by the
same spatial threshold. This keeps small repeated shifts from becoming an
unlimited slow slide. It is not a physical metres-per-second measurement.

The existing diverse-frame video sampler remains suitable for tagging but
cannot establish the precise frame of a step. This feature decodes frames in
order without temporal subsampling. It reuses PixelCue's local model directory,
HTTP service locking, temporary-storage safety and video dependencies.
ThumbMoves previews, captioning, face identity, RasterMoves generation and
PrismMoves prose do not provide this event detector and are not invoked here.

## Use from Python

Install the optional inference dependencies in the existing Python 3.13 source
environment with `uv sync --extra footprints`. This installs ONNX Runtime and
the existing headless OpenCV dependency; it does not download pose-model weights. For an
observation-only replay, PixelCue's `sequence` extra is sufficient.

```python
from pixelcue.footprints import analyse_foot_placements

result = analyse_foot_placements(
    "walk.mp4",
    pose_backend="human",
    models_dir="models",
    model_paths={
        "detector": "models/footprints/detector.onnx",
        "human_pose": "models/footprints/human-pose.onnx",
    },
)

for placement in result["placements"]:
    print(placement["track_id"], placement["foot_id"],
          placement["frame_index"], placement["timestamp_seconds"])
```

Use `pose_backend="animal"` with `animal_pose` for quadrupeds, or `"auto"` to
load both selected pose pipelines. A human-only model does not become an animal
pose model by renaming its outputs. The observations adapter accepts additional
species and named feet when a caller already has appropriate tracked keypoints.

All model paths refer to the machine running PixelCue. Model weights stay in the
owning project's ignored `models/`; `PIXELCUE_MODELS_DIR` or `models_dir` can
choose that project's root. No request downloads a missing model. A missing
dependency or weight is explicit in the result and must not be interpreted as
evidence that the scene contains no feet. See the model adapter receipt for the
actual loaded files and runtime.

### Compatible local model files

The backend runs local YOLOX and RTMPose exports directly through ONNX Runtime.
Keep the export type, keypoint layout and input dimensions together:

| Local default beneath `models/footprints/` | Expected export | Default input size, width × height |
| --- | --- | --- |
| `detector.onnx` | YOLOX raw 80-class COCO detector, before integrated NMS | 640 × 640 |
| `human_pose.onnx` | RTMPose SimCC, Halpe26 keypoint layout | 192 × 256 |
| `animal_pose.onnx` | RTMPose SimCC, AP10K 17-keypoint layout | 256 × 256 |

The detector must include the relevant animal classes; a person-only detector
cannot support the animal route. Human feet remain eligible when at least two
of the three toe/heel landmarks are visible; the missing landmark is omitted
without discarding the other two. Landmark names remain attached across frames,
so a clipped heel or toe does not shift the identity of the remaining points.
A human foot with fewer than two visible landmarks is not inferred. Quadruped
AP-10K paws use their single visible paw point. Set `model_paths.human_layout` to
`"coco_wholebody133"` for a matching whole-body export. Input dimensions can be
supplied as strings in `detector_input_size`, `human_input_size` and
`animal_input_size`, such as `"256x256"`. Layout and tensor dimensions are
validated; files with the wrong export contract fail explicitly.

The upstream [RTMLib model catalogue](https://github.com/Tau-J/rtmlib#onnx-models)
links compatible YOLOX, Halpe26 and AP10K ONNX exports. PixelCue uses the model
formats without depending on that runtime package, whose dependency metadata
installs competing OpenCV distributions. Download selected weights yourself after checking their model/dataset
terms, extract the relevant ONNX file and place it at the corresponding path;
PixelCue does not do this implicitly. Source-code licensing and pretrained
weight/dataset licensing are separate; in particular check the
[AP-10K dataset terms](https://github.com/AlexTheBad/AP-10K) for the animal model.
CUDA execution requires a compatible ONNX Runtime CUDA provider; requesting
`device="cuda"` fails explicitly if that provider is unavailable.

## Command line and PNG masks

From a source checkout, run the entry point through the configured Python 3.13
environment:

```sh
uv run pixelcue-footprints walk.mp4 --pose-backend human --model-path detector=models/footprints/detector.onnx --model-path human_pose=models/footprints/human-pose.onnx --output placements.json --masks-dir footprint-masks
```

`python -m pixelcue.footprint_cli` provides the same command. Without `--output`,
the JSON receipt goes to standard output. `--masks-dir` must be new or empty;
each placement gets a filled binary PNG and a one-pixel outline PNG at the
source frame's full width and height. White is foreground and black is
background. Filenames use a safe list ordinal, so several feet on one frame get
different files. The JSON `exports` list maps each PNG pair to its placement.

```text
footprint-masks/
  placement-000000-mask.png
  placement-000000-outline.png
  placement-000001-mask.png
  placement-000001-outline.png
```

The CLI writes JSON atomically and prevents the output path from overwriting
the source video, observation sidecar or explicit model file. Exit status is
`0` for completed analysis, `2` for a retained partial/unavailable result, and
`1` for an input, dependency or export error. Argument parsing errors also use
the conventional status `2`.

## Local HTTP API

Start `pixelcue-server` and send a request to its loopback service:

```json
{
  "path": "C:\\Media\\walk.mp4",
  "pose_backend": "auto",
  "models_dir": "Z:\\PixelCue\\models",
  "model_paths": {
    "detector": "Z:\\PixelCue\\models\\footprints\\detector.onnx",
    "human_pose": "Z:\\PixelCue\\models\\footprints\\human-pose.onnx",
    "animal_pose": "Z:\\PixelCue\\models\\footprints\\animal-pose.onnx"
  },
  "min_contact_frames": 3,
  "camera_motion": true
}
```

The route is `POST /v1/foot-placements`. `/health.foot_placements` advertises
the schema, backends and frame bases. It performs the same operation as the
Python API under the existing visual-analysis lock, keeping the event loop
responsive while video analysis runs. The result contains inline RLE masks;
the HTTP route does not write PNG files. Existing keyword and media-analysis
contracts remain unchanged.

### Analysis options

| Option | Default | Meaning |
| --- | --- | --- |
| `pose_backend` | `auto` | `human`, `animal`, both (`auto`), or `observations` |
| `device` | `cpu` | `cpu` or `cuda`, with the appropriate installed inference runtime |
| `start_frame` | `0` | Inclusive source decoded-frame index |
| `end_frame` | unset | Exclusive source decoded-frame index |
| `max_frames` | `18000` | Maximum frames analysed, not a subsampling stride |
| `max_events` | `10000` | Bounded number of returned placements |
| `min_contact_frames` | `3` | Frames needed to confirm a stable plateau |
| `min_swing_frames` | `2` | Confirmation required to end/re-arm a stance |
| `max_gap_frames` | `2` | Bounded missing-observation tolerance |
| `confidence_threshold` | `0.35` | Minimum usable pose confidence |
| `contact_speed_threshold` | `0.025` | Stable-motion threshold relative to subject scale |
| `release_speed_threshold` | `0.06` | Vertical rise from the settled foot anchor, as a fraction of subject height, used to infer lift-off |
| `camera_motion` | `true` | Estimate background motion before comparing foot positions |
| `ground_roi` | unset | Optional polygon `[[x,y], ...]` defining ground in source pixels |
| `observations_path` | unset | Hash-bound observations for the `observations` backend |

Inputs are bounded to 2 GiB per video, 16 million source pixels, 180,000 analysed
frames, 64 subjects per frame and 16 feet per subject. Observation JSON is
bounded to 128 MiB. Default analysis bounds are lower where shown above; reaching
a frame/event budget is reported rather than silently treating it as complete.

The HTTP schema rejects invalid frame bounds, booleans/fractional frame indices,
unknown options and automatic-download flags. The engine validates cross-field
relationships and source dimensions. The result's coverage and diagnostics
identify frame/event limits, missing observations and uncertain timing.

Despite its retained option name, `release_speed_threshold` is a vertical
displacement threshold, not a general speed threshold. It must exceed
`contact_speed_threshold`; horizontal sliding is handled by stable-plateau
replacement and does not itself end a ground-contact stance.

## Frame and mask contract

The outer schema is `pixelcue.foot-placements/1`. `placements` is always a list,
including a genuinely empty successful analysis. Status and coverage must be
checked before interpreting an empty list. Multiple feet may have the same
frame index; they are separate events, never overwritten by a frame-keyed map.

| Placement field | Meaning |
| --- | --- |
| `frame_index` | Zero-based decoded source-frame index of the final settled position |
| `frame_number` | The same source frame numbered from one |
| `timestamp_seconds` | Decoded presentation timestamp, not `frame_index / nominal_fps` |
| `track_id` | Subject track identifier within this analysis |
| `subject_type` | Human, quadruped or caller-supplied tracked subject type |
| `foot_id` | Named foot within that subject |
| `landmark_visibility` | `full` or `partial`, based on visible versus expected pose landmarks |
| `visible_point_count`, `expected_point_count` | Number of usable landmarks and the model/observation layout total |
| `confidence` | Analysis confidence, not a calibrated accuracy probability |
| `stance_complete` | Whether lift-off was observed after this settled stance |
| `truncated` | Whether the stance ended at an observation/analysis boundary instead of observed lift-off |
| `end_reason` | Why the stance was finalised, such as `lift_off` or `end_of_video` |
| `footprint` | Filled mask, outline, bounds, method, confidence and caveats; `null` if extraction failed |

A mask-extraction failure retains the placement timing and identifiers, sets its
`footprint` to `null`, supplies a warning and marks the overall result `partial`.
The CLI records that export as unavailable and continues exporting successful
masks. An unavailable backend instead returns `status="unavailable"`; neither
case is equivalent to a successful video with no placements.

Coordinates refer to the **raw decoded source raster**, with origin at the top
left, x increasing right and y increasing down. Video display-rotation metadata
does not rotate these masks. Apply the same display transform to both source
frame and mask in a viewer. Stream PTS/time-base information preserves the source
clock; variable-frame-rate sources must not be reconstructed with nominal FPS.

Each `footprint` has `encoding="rle"`, `order="C"`, `size=[height,width]` and
integer `counts`. The run lengths alternate background then foreground in
row-major order; the first background run may be zero. This is an explicitly
row-major uncompressed encoding, not COCO's column-major compressed RLE.
`bbox_xyxy` has exclusive maximum coordinates, and `area_pixels` counts filled
pixels. `outline` is the largest outer contour in source pixel coordinates;
the RLE remains the authoritative full shape, including any separate components.

```python
from PIL import Image
from pixelcue.footprint_masks import decode_mask

event = result["placements"][0]
mask = decode_mask(event["footprint"])  # boolean [height, width]
Image.fromarray(mask.astype("uint8") * 255).save("footprint.png")
```

### What the footprint represents

| `footprint.kind` | Evidence |
| --- | --- |
| `visible_foot` | Image-derived local foot silhouette at the selected frame |
| `estimated_contact` | Geometric estimate when a reliable local silhouette is unavailable |
| `provided_outline` | Explicit outline supplied with the hash-bound observation for that frame |

Out-of-frame landmarks are excluded from stability comparisons and mask seeds,
but visible landmarks retain their anatomical names. Custom observation sidecars
should provide `point_names` when the visible subset can change between frames;
without names, original point-array indices are used.

The automatic extractor uses a small local image region around foot landmarks
for segmentation and falls back explicitly to geometry if the image does not
separate the foot. A visible shoe, paw or hoof silhouette can include sidewalls
or fur and is not a measured pressure/contact patch. A true hidden sole shape,
ground-plane homography, physical dimensions and pressure require additional
calibration or sensing. The output keeps this distinction machine-readable.

## Replay or provide custom multi-foot observations

Use `pose_backend="observations"` and a JSON sidecar with schema
`pixelcue.foot-observations/1`. The sidecar binds to the exact source video's
SHA-256 and decoded width/height. This provides deterministic replay and lets a
specialist pose pipeline supply up to 16 stable foot IDs per subject without replacing
PixelCue's event detection and mask export.

```json
{
  "schema": "pixelcue.foot-observations/1",
  "source": {"sha256": "<SHA-256 of this video>", "width": 640, "height": 360},
  "frames": [
    {
      "frame_index": 12,
      "subjects": [
        {
          "track_id": "animal-1",
          "subject_type": "quadruped",
          "bbox": [100, 60, 420, 330],
          "feet": [
            {
              "foot_id": "front_left",
              "points": [[220, 300]],
              "confidence": 0.98,
              "polygon": [[210, 295], [228, 294], [232, 304], [211, 305]]
            }
          ]
        }
      ]
    }
  ]
}
```

Provide observations at consecutive frames for event timing. `points` contains
the foot's source-pixel landmarks; `polygon`, when known, supplies its visible
outline at that same frame. Optional `grounded` is an explicit contact signal
from a trusted annotation or sensor, useful for synthetic fixtures and specialist
pipelines. Ordinary pose estimates must not invent this signal. Missing frames
and low-confidence feet remain gaps, not new landings. A changed video, mismatched
dimensions or invalid sidecar is rejected.

## Reproducible example and validation scope

```sh
uv run python examples/foot_placements_demo.py --out runs/foot-placements-demo
```

Choose a fresh output directory. The example produces an original lossless
synthetic video with one biped and one quadruped, exact per-frame observations,
the actual analysis JSON, mask/outline PNG pairs and a contact sheet of selected
events. It deliberately includes landing followed by sliding, repeated steps,
multiple subjects and staggered feet. It tests final-position timing, frame
identity and mask delivery without downloading a model or using private media.

Model-free regression tests cover the event state machine, source/sidecar
validation, mask encoding and extraction, route validation and PNG/JSON exports.
The synthetic example and mocked model adapters do not establish pretrained
accuracy on real walking footage. Real-world quality depends on visible feet,
appropriate pose weights, source resolution, motion blur and camera viewpoint.

## Practical limitations

- A foot held still in the air can resemble a planted foot in ordinary 2D pose
  data. Motion, ground-region and temporal cues reduce that ambiguity but cannot
  prove physical contact in every scene.
- Inferred grounding uses each foot's recent lower envelope together with a
  broad subject-level height sanity check. A supplied ground polygon replaces
  that shared horizontal-band check, allowing feet at different image heights
  on a perspective ground plane. These remain 2D visual cues rather than force
  measurements.
- Occlusions, feet crossing, rapid camera changes and crowded subjects can break
  tracks. Uncertain or missing intervals must not be read as exact new steps.
- Background compensation is an estimate; cuts, parallax and poor background
  texture can make it unreliable. Check diagnostics or disable it for a known
  fixed camera. A source-pixel ground polygon is appropriate only while that
  region still describes the ground.
- Final settled positions need a sufficiently visible stable interval. Very
  brief running contacts, hopping and continuously sliding feet may have no
  confirmed settled event at the configured thresholds.
- The returned frame is a reproducible inference from sampled camera frames,
  not a sub-frame measurement. A clip ending during a stance or at a configured
  limit provides less evidence about what happens afterwards.
