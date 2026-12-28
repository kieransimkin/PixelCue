"""Find final settled foot placements and export source-frame footprint masks."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stdout
import json
import os
from pathlib import Path
import re
import sys
import threading
import time

import numpy as np
from PIL import Image

from .footprint_masks import decode_mask
from .footprints import analyse_foot_placements
from .temporary import TemporaryDirectory, allocate_file


def _atomic_json(path: Path, value: dict) -> None:
    path = path.expanduser().absolute()
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix="footprints-check-"):
        pass
    descriptor, staging = allocate_file(path.parent, suffix=".json")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def _outline(mask: np.ndarray) -> np.ndarray:
    """A one-pixel inner outline, including borders and holes, without OpenCV."""
    filled = np.asarray(mask, dtype=bool)
    padded = np.pad(filled, 1, mode="constant", constant_values=False)
    interior = (
        padded[1:-1, 1:-1]
        & padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    return (filled & ~interior).astype(np.uint8) * 255


def export_masks(result: dict, directory: Path) -> list[dict]:
    """Write a full-size filled mask and outline for every placement.

    A fresh or empty destination is required. Filenames use ordinals rather
    than untrusted track or foot identifiers. The JSON receipt retains them.
    """
    directory = directory.expanduser().absolute()
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError("--masks-dir must be new or empty to avoid mixing analysis runs")
    with TemporaryDirectory(dir=directory, prefix="footprints-check-"):
        pass
    exports = []
    for index, placement in enumerate(result["placements"]):
        footprint = placement.get("footprint")
        if footprint is None:
            exports.append({"placement_index": index, "status": "unavailable"})
            continue
        filled = (np.asarray(decode_mask(footprint), dtype=bool).astype(np.uint8) * 255)
        mask_path = directory / f"placement-{index:06d}-mask.png"
        outline_path = directory / f"placement-{index:06d}-outline.png"
        for path, pixels in ((mask_path, filled), (outline_path, _outline(filled))):
            # Exclusive file handles prevent a concurrent run overwriting data.
            with path.open("xb") as stream:
                with Image.fromarray(pixels) as image:
                    image.save(stream, format="PNG")
        exports.append({
            "placement_index": index,
            "frame_index": placement["frame_index"],
            "frame_number": placement["frame_number"],
            "mask_path": str(mask_path),
            "outline_path": str(outline_path),
            "status": "completed",
        })
    return exports


def _model_path(value: str) -> tuple[str, str]:
    name, separator, path = value.partition("=")
    if not separator or not name or not path:
        raise argparse.ArgumentTypeError("Use --model-path NAME=LOCAL_PATH")
    return name, path


def _polygon(value: str) -> list:
    try:
        polygon = json.loads(value)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError("Ground ROI must be a JSON polygon: [[x,y], ...]") from error
    if not isinstance(polygon, list):
        raise argparse.ArgumentTypeError("Ground ROI must be a JSON polygon: [[x,y], ...]")
    return polygon


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="One local video; decoded frame indices are zero-based")
    parser.add_argument("--pose-backend", choices=("auto", "human", "animal", "observations"), default="auto")
    parser.add_argument("--models-dir", type=Path)
    parser.add_argument("--model-path", action="append", type=_model_path, default=[], metavar="NAME=PATH")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--observations-path", type=Path, help="Hash-bound foot observations for replay or custom species")
    parser.add_argument("--start-frame", type=int, default=0, help="Inclusive zero-based source frame")
    parser.add_argument("--end-frame", type=int, help="Exclusive zero-based source frame")
    parser.add_argument("--max-frames", type=int, default=18000)
    parser.add_argument("--max-events", type=int, default=10000)
    parser.add_argument("--min-contact-frames", type=int, default=3, help="Consecutive frames needed to confirm a settled plateau")
    parser.add_argument("--min-swing-frames", type=int, default=2)
    parser.add_argument("--max-gap-frames", type=int, default=2)
    parser.add_argument("--confidence-threshold", type=float, default=0.35)
    parser.add_argument("--contact-speed-threshold", type=float, default=0.025,
                        help="Stable landmark displacement relative to subject height")
    parser.add_argument("--release-speed-threshold", type=float, default=0.06,
                        help="Vertical rise from a settled anchor / subject height to infer lift-off")
    parser.add_argument("--camera-motion", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ground-roi", type=_polygon, help="Ground region in source pixels as JSON [[x,y], ...]")
    parser.add_argument("--output", type=Path, help="Write the JSON receipt atomically instead of to stdout")
    parser.add_argument("--masks-dir", type=Path, help="New or empty directory for full-resolution mask/outline PNGs")
    return parser


@contextmanager
def _progress_reporter(interval=10):
    """Report the current phase while a decoder, model or disk operation blocks."""
    started = time.monotonic()
    stopped = threading.Event()
    lock = threading.Lock()
    phase = "Preparing footprint analysis"

    def emit(message=None):
        nonlocal phase
        with lock:
            if message is not None:
                phase = message
            print(f"PixelCue: {phase} ({time.monotonic()-started:.1f}s elapsed)",
                  file=sys.stderr, flush=True)

    def heartbeat():
        while not stopped.wait(interval):
            emit()

    emit()
    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        yield emit
    finally:
        stopped.set()
        thread.join()


def main(argv=None) -> int:
    parser = build_parser()
    options = vars(parser.parse_args(argv))
    output = options.pop("output")
    masks_dir = options.pop("masks_dir")
    model_paths = options.pop("model_path")
    if len({name for name, _ in model_paths}) != len(model_paths):
        parser.error("Each --model-path name must appear once")
    options["model_paths"] = dict(model_paths)
    try:
        if output is not None:
            destination = output.expanduser().resolve()
            inputs = [options["path"], options["observations_path"], *options["model_paths"].values()]
            if any(value is not None and Path(value).expanduser().resolve() == destination for value in inputs):
                raise ValueError("--output must not overwrite the video, observations or model files")
            if (masks_dir is not None
                    and destination.parent == masks_dir.expanduser().resolve()
                    and re.fullmatch(r"placement-\d{6}-(mask|outline)\.png", destination.name)):
                raise ValueError("--output must not overwrite a generated mask or outline PNG")
        if masks_dir is not None and masks_dir.exists() and any(masks_dir.iterdir()):
            raise ValueError("--masks-dir must be new or empty to avoid mixing analysis runs")
        # Third-party ONNX adapters may log model setup to stdout. Preserve a
        # machine-readable JSON stream when this command is used in a pipeline.
        with _progress_reporter() as progress:
            with redirect_stdout(sys.stderr):
                result = analyse_foot_placements(**options, progress=progress)
            if masks_dir is not None:
                progress(f"Exporting {len(result['placements'])} placement masks")
                result["exports"] = export_masks(result, masks_dir)
            if output is not None:
                progress("Writing JSON receipt")
                _atomic_json(output, result)
            else:
                print(json.dumps(result, ensure_ascii=False, allow_nan=False))
            progress(f"Analysis returned: {result['status']}")
        return 0 if result["status"] == "completed" else 2
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        print(f"PixelCue foot placements: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
