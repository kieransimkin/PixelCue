"""Offline pose adapters for PixelCue's foot-placement analysis.

ONNX Runtime is imported only when a configured backend is created. Verified
local files are passed to PixelCue's small model-format adapters, avoiding
vision-framework dependency conflicts. No model is downloaded here.

The adapter returns untracked subjects in original-frame pixel coordinates.
Human feet have ordered big-toe, small-toe and heel points, so downstream motion
checks can detect rotation even when a foot's centroid does not move. AP-10K
provides one point per paw; it cannot resolve paw/hoof rotation or sole shape.
"""

from __future__ import annotations

import hashlib
from importlib.metadata import PackageNotFoundError, version
import re
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .model_paths import project_models_dir


HUMAN_LAYOUTS = {
    "halpe26": {
        "count": 26,
        "feet": (("left", (20, 22, 24), 15), ("right", (21, 23, 25), 16)),
    },
    "coco_wholebody133": {
        "count": 133,
        "feet": (("left", (17, 18, 19), 15), ("right", (20, 21, 22), 16)),
    },
}
ANIMAL_FEET = (
    ("front_left", (7,), 6),
    ("front_right", (10,), 9),
    ("hind_left", (13,), 12),
    ("hind_right", (16,), 15),
)
QUADRUPED_CLASSES = {
    15: "cat", 16: "dog", 17: "horse", 18: "sheep", 19: "cow",
    20: "elephant", 21: "bear", 22: "zebra", 23: "giraffe",
}
_PATH_KEYS = {"detector", "human_pose", "animal_pose"}
_OPTION_KEYS = {
    "human_layout", "detector_input_size", "human_input_size", "animal_input_size",
}
MAX_POSE_SUBJECTS = 64


def _runtime_version(name, module):
    declared = getattr(module, "__version__", None)
    if isinstance(declared, str):
        return declared
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _input_size(value: str, name: str) -> tuple[int, int]:
    """Parse an explicit WIDTHxHEIGHT string, matching the ONNX model export."""
    if not isinstance(value, str) or not re.fullmatch(r"[1-9]\d{0,3}x[1-9]\d{0,3}", value):
        raise ValueError(f"{name} must be a WIDTHxHEIGHT string such as '192x256'")
    size = tuple(int(part) for part in value.split("x"))
    if any(dimension < 32 or dimension > 4096 for dimension in size):
        raise ValueError(f"{name} dimensions must be between 32 and 4096")
    return size


def _model_file(value: str | Path, name: str) -> Path:
    if not isinstance(value, (str, Path)) or "://" in str(value):
        raise ValueError(f"{name} must be a local .onnx file, not a URL")
    path = Path(value).expanduser().resolve()
    if path.suffix.lower() != ".onnx":
        raise ValueError(f"{name} must be an unpacked local .onnx file: {path}")
    return path


def _validate_runtime_model(model, name, input_size, *, keypoints=None, device="cpu"):
    """Catch wrong export sizes and silent CUDA-to-CPU fallback before decoding."""
    session = model.session
    inputs = session.get_inputs()
    if not inputs:
        raise RuntimeError(f"{name} ONNX model has no inputs")
    shape = inputs[0].shape
    expected = (input_size[1], input_size[0])
    if len(shape) != 4 or (isinstance(shape[1], int) and shape[1] != 3):
        raise ValueError(f"{name} must accept NCHW colour images; found {shape}")
    for actual, wanted in zip(shape[2:], expected):
        if isinstance(actual, int) and actual != wanted:
            raise ValueError(
                f"{name} ONNX input shape {shape} does not match configured "
                f"{input_size[0]}x{input_size[1]}"
            )
    outputs = session.get_outputs()
    if keypoints is not None:
        if len(outputs) != 2:
            raise ValueError(f"{name} must be an RTMPose SimCC export with two outputs")
        for output in outputs:
            if len(output.shape) != 3 or (
                isinstance(output.shape[1], int) and output.shape[1] != keypoints
            ):
                raise ValueError(f"{name} must output {keypoints} keypoints; found {output.shape}")
    else:
        if not outputs or len(outputs[0].shape) != 3:
            raise ValueError("detector must be a raw COCO YOLOX ONNX export")
        last = outputs[0].shape[-1]
        if isinstance(last, int) and last != 85:
            raise ValueError(
                "detector must be a raw 80-class COCO YOLOX export (85 output "
                "values), not a person-only or post-NMS export"
            )
    if device.startswith("cuda") and "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError(f"{name} did not activate CUDAExecutionProvider; no CPU fallback was accepted")


class LocalPoseBackend:
    """Shared YOLOX detector plus selected RTMPose human/animal models.

    ``model_paths`` maps names to local ONNX paths. Its optional layout and size
    values are strings, making the same configuration usable from the REST API.
    Explicit relative paths resolve against the working directory. Omitted paths
    resolve beneath ``project_models_dir(models_dir) / 'footprints'``.
    """

    def __init__(self, pose_backend="auto", *, models_dir=None, model_paths=None, device="cpu"):
        backend = "animal" if pose_backend == "quadruped" else pose_backend
        if backend not in {"auto", "human", "animal"}:
            raise ValueError("pose_backend must be auto, human or animal")
        if not isinstance(device, str) or not re.fullmatch(r"cpu|cuda(?::\d+)?", device):
            raise ValueError("pose device must be cpu, cuda or cuda:<device number>")
        if model_paths is None:
            model_paths = {}
        if not isinstance(model_paths, Mapping):
            raise ValueError("model_paths must be a mapping of model names to local paths")
        unknown = set(model_paths) - _PATH_KEYS - _OPTION_KEYS
        if unknown:
            raise ValueError(f"Unknown footprint pose configuration: {', '.join(sorted(map(str, unknown)))}")
        self.backend = backend
        self.layout = model_paths.get("human_layout", "halpe26")
        if not isinstance(self.layout, str) or self.layout not in HUMAN_LAYOUTS:
            raise ValueError("human_layout must be halpe26 or coco_wholebody133")
        self.sizes = {
            "detector": _input_size(model_paths.get("detector_input_size", "640x640"), "detector_input_size"),
            "human_pose": _input_size(model_paths.get("human_input_size", "192x256"), "human_input_size"),
            "animal_pose": _input_size(model_paths.get("animal_input_size", "256x256"), "animal_input_size"),
        }
        needed = ["detector"]
        if backend in {"auto", "human"}:
            needed.append("human_pose")
        if backend in {"auto", "animal"}:
            needed.append("animal_pose")
        root = project_models_dir(models_dir) / "footprints"
        self.paths = {
            name: _model_file(model_paths.get(name, root / f"{name}.onnx"), name)
            for name in needed
        }
        missing = [f"{name}: {path}" for name, path in self.paths.items()
                   if not path.is_file() or path.stat().st_size == 0]
        if missing:
            raise FileNotFoundError(
                "Foot-placement pose models are missing or empty; configure local ONNX "
                "files in model_paths or models/footprints. No models were downloaded. "
                + "; ".join(missing)
            )
        hashes = {}
        for name, path in self.paths.items():
            with path.open("rb") as stream:
                hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()

        try:
            import onnxruntime
            import cv2
            from .footprint_onnx import RTMPoseSession, YoloXSession
        except ImportError as error:
            raise RuntimeError(
                "Foot-placement pose inference needs ONNX Runtime and OpenCV; "
                "install pixelcue[footprints] and configure local ONNX models"
            ) from error
        if device.startswith("cuda") and "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
            raise RuntimeError(
                "CUDA was requested but ONNX Runtime has no CUDAExecutionProvider; "
                "install a compatible onnxruntime-gpu or select device='cpu'"
            )
        # Both local wrappers use (width, height).
        detector_size = self.sizes["detector"]
        self.detector = YoloXSession(
            str(self.paths["detector"]), model_input_size=detector_size, device=device,
        )
        self.models = {}
        try:
            _validate_runtime_model(self.detector, "detector", detector_size, device=device)
            for name in needed[1:]:
                model = RTMPoseSession(
                    str(self.paths[name]), model_input_size=self.sizes[name],
                    device=device,
                )
                self.models[name] = model
                count = HUMAN_LAYOUTS[self.layout]["count"] if name == "human_pose" else 17
                _validate_runtime_model(model, name, self.sizes[name], keypoints=count, device=device)
        except Exception:
            self.close()
            raise
        self.metadata = {
            "backend": "onnxruntime", "selection": backend, "device": device,
            "human_layout": self.layout, "animal_layout": "ap10k17",
            "models": {name: str(path) for name, path in self.paths.items()},
            "model_sha256": hashes,
            "runtime_versions": {
                "onnxruntime": _runtime_version("onnxruntime", onnxruntime),
                "opencv": _runtime_version("opencv-python-headless", cv2),
            },
            "detector_score_threshold": 0.3, "detector_nms_threshold": 0.45,
            "pose_score_method": "minimum_of_simcc_axis_maxima",
            "input_sizes_wh": {name: list(self.sizes[name]) for name in needed},
            "coordinate_space": "source_frame_pixels",
            "animal_limitation": "AP-10K supplies one point per paw; paw rotation and sole boundaries are not observed.",
        }

    def infer(self, bgr_frame) -> list[dict[str, Any]]:
        image = np.asarray(bgr_frame)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("Pose input must be an HxWx3 uint8 BGR frame")
        height, width = image.shape[:2]
        if not height or not width:
            raise ValueError("Pose input must have nonzero dimensions")
        if self.detector is None:
            raise RuntimeError("Foot-placement pose backend is closed")
        boxes, classes = self.detector(image)
        boxes, classes = np.asarray(boxes, dtype=float), np.asarray(classes)
        if boxes.size == 0 and classes.size == 0:
            return []
        if boxes.ndim != 2 or boxes.shape[1] != 4 or classes.shape != (len(boxes),):
            raise ValueError("YOLOX must return matching Nx4 boxes and N class IDs")
        if not np.isfinite(boxes).all():
            raise ValueError("YOLOX returned non-finite boxes")
        selected = {"human_pose": [], "animal_pose": []}
        for box, class_id in zip(boxes, classes, strict=True):
            try:
                category = int(class_id)
                valid_category = bool(np.isfinite(class_id)) and category == class_id
            except (TypeError, ValueError, OverflowError):
                valid_category = False
            if not valid_category:
                raise ValueError("YOLOX returned an invalid class ID")
            name = "human_pose" if category == 0 else "animal_pose" if category in QUADRUPED_CLASSES else None
            if name not in self.models:
                continue
            clipped = np.clip(box, [0, 0, 0, 0], [width, height, width, height])
            if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
                continue
            selected[name].append((clipped.tolist(), category))
        if sum(map(len, selected.values())) > MAX_POSE_SUBJECTS:
            raise ValueError(
                f"Foot-placement pose inference supports at most {MAX_POSE_SUBJECTS} "
                "subjects per frame; crop the scene or analyse a smaller group"
            )
        subjects = []
        for name, rows in selected.items():
            if not rows:
                # No model invocation for a frame with no relevant subjects.
                continue
            keypoints, scores = self.models[name](image, bboxes=[row[0] for row in rows])
            keypoints, scores = np.asarray(keypoints, dtype=float), np.asarray(scores, dtype=float)
            human = name == "human_pose"
            count = HUMAN_LAYOUTS[self.layout]["count"] if human else 17
            if keypoints.shape != (len(rows), count, 2) or scores.shape != (len(rows), count):
                raise ValueError(f"{name} returned incompatible shapes {keypoints.shape}, {scores.shape}; expected {count} keypoints per subject")
            definitions = HUMAN_LAYOUTS[self.layout]["feet"] if human else ANIMAL_FEET
            for (box, category), points, confidence in zip(rows, keypoints, scores, strict=True):
                feet = []
                for foot_id, indices, parent in definitions:
                    foot_points = points[list(indices)]
                    foot_scores = confidence[list(indices)]
                    valid = (
                        np.isfinite(foot_points).all(axis=1)
                        & np.isfinite(foot_scores)
                        & (foot_scores > 0)
                        & (foot_points >= [0, 0]).all(axis=1)
                        & (foot_points < [width, height]).all(axis=1)
                    )
                    minimum_visible = 2 if human else 1
                    if int(valid.sum()) < minimum_visible:
                        continue
                    visible_indices = np.flatnonzero(valid)
                    visible_points = foot_points[valid]
                    visible_scores = foot_scores[valid]
                    all_point_names = (
                        ["big_toe", "small_toe", "heel"] if human else ["paw"]
                    )
                    parent_valid = (
                        np.isfinite(points[parent]).all() and np.isfinite(confidence[parent])
                        and confidence[parent] > 0 and (points[parent] >= [0, 0]).all()
                        and (points[parent] < [width, height]).all()
                    )
                    feet.append({
                        "foot_id": foot_id,
                        "points": visible_points.tolist(),
                        "point_names": [all_point_names[index] for index in visible_indices],
                        "_expected_point_count": len(indices),
                        "confidence": float(np.clip(visible_scores.min(), 0, 1)),
                        "parent_joint": points[parent].tolist() if parent_valid else None,
                        "parent_confidence": float(np.clip(confidence[parent], 0, 1)) if parent_valid else 0.0,
                    })
                subjects.append({
                    "subject_type": "human" if human else "quadruped",
                    "label": "person" if human else QUADRUPED_CLASSES[category],
                    "class_id": category, "bbox": box, "feet": feet,
                })
        return subjects

    def close(self):
        """Release ONNX sessions; no global runtime or cache settings are changed."""
        self.detector = None
        self.models.clear()


def make_pose_backend(pose_backend="auto", *, models_dir=None, model_paths=None, device="cpu"):
    """Create an offline human, animal or mixed pose session.

    ``auto`` requires both pose models; it never silently degrades to human-only.
    Observation-sidecar mode is handled by the caller and does not create a model.
    """
    return LocalPoseBackend(
        pose_backend, models_dir=models_dir, model_paths=model_paths, device=device,
    )
