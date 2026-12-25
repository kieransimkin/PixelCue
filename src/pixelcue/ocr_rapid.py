"""Explicit offline CPU neural OCR profile. Model files are installed separately."""

from __future__ import annotations

import hashlib
import importlib.metadata
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

MODELS = (
    "PP-OCRv6_det_small.onnx",
    "ch_ppocr_mobile_v2.0_cls_mobile.onnx",
    "PP-OCRv6_rec_small.onnx",
)
PINS = {
    "PP-OCRv6_det_small.onnx": "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f",
    "ch_ppocr_mobile_v2.0_cls_mobile.onnx": "e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c",
    "PP-OCRv6_rec_small.onnx": "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884",
}


def model_revision(root: Path) -> str:
    h = hashlib.sha256()
    for name in MODELS:
        p = root / name
        if not p.is_file() or p.is_symlink():
            raise ValueError("Explicit offline RapidOCR weights missing: " + name)
        with p.open("rb") as f:
            weight_hash = hashlib.file_digest(f, "sha256").digest()
        if weight_hash.hex() != PINS[name]:
            raise ValueError("Unapproved RapidOCR weight identity: " + name)
        h.update(weight_hash)
    return "rapidocr-" + importlib.metadata.version("rapidocr") + "-" + h.hexdigest()


@lru_cache(maxsize=1)
def engine(root: Path, revision: str) -> Any:
    import onnxruntime
    import rapidocr

    if "CPUExecutionProvider" not in onnxruntime.get_available_providers():
        raise RuntimeError("CPU ONNX Runtime unavailable")
    if model_revision(root) != revision:
        raise RuntimeError("Neural OCR weights changed")
    return rapidocr.RapidOCR(
        params={
            "Global.model_root_dir": str(root),
            "Global.log_level": "error",
            "Det.model_path": str(root / MODELS[0]),
            "Cls.model_path": str(root / MODELS[1]),
            "Rec.model_path": str(root / MODELS[2]),
            "EngineConfig.onnxruntime.use_cuda": False,
            "EngineConfig.onnxruntime.use_dml": False,
            "EngineConfig.onnxruntime.intra_op_num_threads": 1,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        }
    )


def read_neural_words(image, root: Path, *, refine=False):
    import numpy as np

    revision = model_revision(root)
    rgb = np.asarray(image.convert("RGB"))
    result = engine(root, revision)(rgb[:, :, ::-1].copy())
    words = []
    if result.boxes is None:
        return words, revision
    if (
        result.txts is None
        or result.scores is None
        or not (len(result.boxes) == len(result.txts) == len(result.scores))
    ):
        raise ValueError("Incomplete neural OCR output")
    for polygon, text, score in zip(
        result.boxes, result.txts, result.scores, strict=True
    ):
        if (
            not isinstance(text, str)
            or not text.strip()
            or not math.isfinite(score)
            or not 0 <= score <= 1
        ):
            raise ValueError("Malformed neural OCR detection")
        x1 = max(0, math.floor(min(float(p[0]) for p in polygon)))
        y1 = max(0, math.floor(min(float(p[1]) for p in polygon)))
        x2 = min(image.width, math.ceil(max(float(p[0]) for p in polygon)))
        y2 = min(image.height, math.ceil(max(float(p[1]) for p in polygon)))
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Malformed neural OCR geometry")
        if refine:
            from .ocr_geometry import refine_text_box

            x1, y1, x2, y2 = refine_text_box(image, [x1, y1, x2, y2])
        words.append(
            {
                "text": text,
                "confidence": 100 * float(score),
                "box_xywh": [x1, y1, x2 - x1, y2 - y1],
            }
        )
    return words, revision
