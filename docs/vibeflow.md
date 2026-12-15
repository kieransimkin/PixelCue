# VibeFlow integration

Install the exact published VibeFlow 0.3.0 release before updating PixelCue's uv lock (`uv lock`, then `uv sync --locked`). The native frozen application includes the same released module and handles the supervisor's `--vibeflow` child launch; the tray still uses its shared account-wide registry and archive. A separately installed newer VibeFlow tray can receive older RasterMoves bitmap producers.

| Kind | Evidence | Source |
| --- | --- | --- |
| `file.discovered` | metadata | New scan record, MIME and size; no EXIF, owner or contents |
| `tags.discovered` | interpretation or cached | Successful tagging and restored tags |
| `face.detected` | interpretation or cached | Detector-confirmed or restored result, full model-specific embedding and cropped face preview when available |
| `face.cluster` | interpretation | New/changed multi-member similarity cluster, representative face preview and centroid (not verified identity) |
| `visual.measurement`, `colour.sample`, `sequence.measurement` | measurement | Palette, sampling coordinates, dimensions and bounded analysis counts |
| `caption.discovered`, `objects.discovered`, `categories.discovered`, `visual.interpretation`, `ocr.discovered` | interpretation | Completed model receipts, bounded labels/scores, caption or OCR count |

Cache restoration is labeled as such, not claimed as new inference. Unavailable models emit no discovery. CUEs are not instructions or permission to act. Output paths and raw OCR text are opt-in via `PIXELCUE_CUE_PATHS=1` and `PIXELCUE_CUE_TEXT=1`. Visual captions and tags may contain sensitive descriptions; disable the integration with `PIXELCUE_CUES=0` when analyzing private media. Face CUEs send the existing largest detector-confirmed face per source image, not every face in a group photograph. A JPEG crop (up to 192×192 pixels and 12 KiB) and the full finite embedding (up to 4096 dimensions, lossless little-endian binary64 in base64) are stored in the account-local archive. Similarity clusters include their representative crop and centroid. Missing files, invalid bounds or unavailable vectors omit only the unavailable field. No demographic attributes, identity labels, full source images or full analysis receipts are sent. Set `PIXELCUE_CUE_FACES=0` to keep face/cluster events but omit previews and vectors. These are sensitive biometric data; keep the monitor archive private. Labels and lists remain bounded.

CUE delivery is best effort: a local bounded background queue, authenticated subscription to the PixelCue producer's Socket.IO service (Windows named pipe or Unix domain socket), automatic tray startup, no TCP listener, no replay, no dependency on tray availability for analysis. During bursts the tray combines popups but preserves every received history row.

For a model-free test, start VibeFlow, then run `python examples/vibeflow_cue_demo.py`.
