# 0.12.0.dev0 - development

- Add sequential foot-placement analysis for human bipeds, quadrupeds and custom
  tracked multi-foot observations. Select the beginning of the final stable
  position in each stance, after landing, rolling or sliding has finished.
- Return independent events with source frame indices, decoded PTS timestamps,
  subject/foot tracking, source-sized footprint RLE, contours and explicit mask
  evidence labels. Re-decode the selected original frame for its outline.
- Add local YOLOX/RTMPose ONNX adapters, bounded source-bound observation replay,
  camera compensation, per-foot stability, CLI mask export and the discoverable
  `/v1/foot-placements` HTTP endpoint. Models never download implicitly.
- Include synthetic biped/quadruped demonstrations and regression coverage for
  settled timing, masks, source clocks, occlusion and API compatibility. Physical
  load and hidden sole contact are not measured; real model accuracy remains to
  be qualified on representative footage.
- Retain partially visible human feet at image boundaries when at least two
  toe/heel landmarks remain. Match landmarks by anatomical name across frames,
  report visible/expected coverage and avoid dropping a whole foot because one
  toe or heel is clipped.

# 0.11.0 - 2026-12-15

- Pin the published VibeFlow 0.3.0 release; preserve per-producer named Socket.IO transport, face embeddings and bounded local previews.
- Port the Potbot/RasterMoves Git checkout, scratch storage, pytest and CI hygiene contracts, including archive extraction and installer preflight.
- Constrain macOS desktop media wheels to the previously qualified PyAV 19.0.2 / OpenCV 4.14.0.94 pair after the PyAV 19.1.0 HarfBuzz loader failure. Preserve installed-app qualification and unconstrained Windows/Linux desktop resolution.

- Report local CUE discoveries to VibeFlow, including scan metadata, tags, face detections and changing similarity clusters, colour and visual measurements, model outputs and OCR summaries. Face CUEs retain the model-specific embedding and a cropped face preview; cluster events retain the centroid and representative face.

# 0.10.0 - 2026-12-11

- Add a local image eyedropper with exact decoded source pixels, keyboard and
  coordinate selection, copy buttons, explicit alpha and shared EXIF/ICC handling.
- Add strict RGB/RGBA and shorthand/full HEX conversion through Python, JSON CLI
  commands, the desktop window and two discoverable local HTTP routes.
- Reuse the bounded decoder while preserving existing palette-analysis output.
  Include synthetic edge-case, GUI interaction, service and packaging checks,
  a real interface screenshot and a reproducible model-free demonstration.

# 0.9.5 - 2026-12-10

- Add native Windows x64 installer, Linux x64 AppImage and macOS Apple Silicon DMG
  builds to PR validation and the existing tagged GitHub/PyPI release pipeline.
- Gate publication on installed Qt/media/CPU-runtime/worker checks, exact source
  identity and a complete checksum-verified three-platform asset set.
- Give installed desktop apps writable model/cache storage and a small CPU-capable
  default model; retain native launch receipts, GUI screenshots and dependency notices.
- Omit the JoyCaption quantization dependency on macOS. No model weights,
  private media or signing credentials are included in the desktop distributions.

# 0.9.4 - 2026-11-25

- Add persistent local live-frame sessions, latest-frame queues, bounded MJPEG
  pipe and recorded-video harnesses with explicit ingestion/media clocks.
- Add screen OCR scale/contrast diversity and shared adjacent-word regions after
  real chroot canvas and native-app benchmarks exposed missed control labels.
- Retain a real app-stream demonstration; document model/session ownership and
  separate perception from input authority.

# 0.9.3 - 2026-11-25

- Add specialised RT-DETR object detection, MobileNetV2 categorisation and
  Docling Heron document layout profiles alongside the existing OCR adapter.
- Add bounded image/video analysis with decoded frame timestamps, source hashes,
  model-major adapter reuse, independent failure receipts and a local HTTP route.
- Document the optional Potbot typed tool integration and include an original
  synthetic OCR/video demonstration. Models remain local and downloads opt-in.

# 0.9.2

Independent confidence-checked local optical flow, longer-baseline slow-motion
measurements, hash-bound contact sheets/original keyframes, retained PCM RMS
metadata and a guarded abstract-appearance vocabulary. No pretrained weights are
required by the tests or included in distributions.

# 0.9.1 - 2026-10-18

Temporal-first preset evidence, bounded representative-frame interpretation,
shared model-major adapters and readable per-preset descriptions.

# Changelog

## 0.9.0 - 2026-10-16

- Add reusable bounded visual statistics, optional explicit CLIP/DINOv2/BLIP/OCR adapters and per-model provenance/failure receipts.
- Add the local `/v1/analysis` service and capability discovery; compose existing PixelCue VLM taggers without copying them.
- Add axis-specific profile comparisons and exact duplicate/analysis-raster evidence. Preserve unknowns and model interpretation limits.
- Preserve `/v1/keywords`, GUI, media, scan/cache and ThumbMoves contracts; add model-free synthetic regression coverage.
- Store new neural and VLM downloads under the owning project's ignored models/ folder; add an explicit pinned-checkpoint installer with hash manifests, preserving legacy paths until deliberate migration.

## 0.8.8 - 2026-10-08

- Add explicit agent capability, improvement, validation and upstream PR guidance to the README and contributor instructions.

## 0.8.6 - 2026-10-08

- Add an original tool-specific vector logo and PNG companion in the shared DanceFlow visual style.
- Clarify package descriptions from reviewed documentation and KeywordMoves literal-source evidence, without claims of measured search demand.
- Link package descriptions and READMEs to Kieran Simkinâ€™s website and retain branding files in installable packages.


## 0.8.5 - 2026-10-08

- Publish the reviewed local visual-keyword service with HTTP and request-scoped Socket.IO progress.
- Add persistent analysis reuse, worker diagnostics, model selection and media queue reliability improvements.
- Use the independently released ThumbMoves thumbnail-cache library.
- Keep model downloads opt-in at use time; no media or model checkpoints are included in release packages.
- Add model-free CI, tag/version and package-content validation, and a GitHub release workflow with checksums.
- Retire stale nested source and generated metadata; make thumbnail integration tests target ThumbMoves and read UTF-8 consistently.
