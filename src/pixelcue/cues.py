"""Local discovery events; never let monitor availability change analysis results."""
from __future__ import annotations

import base64
import hashlib
from io import BytesIO
import struct
from functools import wraps
import logging
import math
import os
from pathlib import Path

log = logging.getLogger(__name__)


def start_producer():
    """Register the app socket even if individual CUEs are disabled."""
    try:
        from danceflow_vibeflow.moves import ensure_service
        return ensure_service(producer="PixelCue")
    except Exception as exc:
        log.debug("CUE producer unavailable (%s)", type(exc).__name__)
        return None


def _text(value, limit=120):
    # Display content is untrusted; remove controls and bound UTF-8 expansion.
    return "".join(c for c in str(value)[:limit] if c.isprintable()) or "unknown"


def _subject(source):
    name = str(source)
    return _text(name if os.environ.get("PIXELCUE_CUE_PATHS") == "1" else Path(name).name, 220)


def emit(kind, source, evidence, summary, details=None):
    if os.environ.get("PIXELCUE_CUES") == "0":
        return False
    try:
        from danceflow_vibeflow.cues import publish_cue
        return publish_cue(producer="PixelCue", kind=kind, subject=_subject(source),
                           evidence=evidence, summary=_text(summary, 220), details=details or {})
    except Exception as exc:
        # No file paths, model outputs, credentials or raw exception bodies in logs.
        log.debug("CUE publication unavailable (%s)", type(exc).__name__)
        return False


def _best_effort(function):
    @wraps(function)
    def safe(*args, **kwargs):
        if os.environ.get("PIXELCUE_CUES") == "0":
            return False
        try:
            return function(*args, **kwargs)
        except Exception as exc:
            log.debug("CUE formatting unavailable (%s)", type(exc).__name__)
            return False
    return safe


@_best_effort
def file_discovered(path, record):
    if record.get("error"):
        return False
    size = record.get("size_bytes")
    return emit("file.discovered", path, "metadata", "File discovered", {
        "mime_type": _text(record.get("mime_type") or "unknown"),
        "bytes": size if type(size) is int and size >= 0 else None,
        "source_id": hashlib.sha256(os.fsencode(str(path))).hexdigest(),
    })


@_best_effort
def tags_discovered(path, tags, model, *, cached=False):
    if not tags:
        return False
    return emit("tags.discovered", path, "cached" if cached else "interpretation",
                f"{len(tags)} {'cached' if cached else 'model'} tags", {
        "tags": [_text(tag, 80) for tag in tags[:24]], "count": len(tags),
        "model": _text(model), "truncated": len(tags) > 24,
    })


# Face CUEs share the VibeFlow bounded wire contract. Encode binary64 values
# without rounding or normalization; the detector's original vector is retained.
MAX_FACE_DIMENSIONS = 4096
MAX_FACE_PREVIEW = 12 * 1024


def _face_embedding(values, model, role):
    try:
        if not 0 < len(values) <= MAX_FACE_DIMENSIONS:
            return None
        vector = [float(v) for v in values]
        if not all(math.isfinite(v) for v in vector):
            return None
        return {"encoding": "f64le-base64", "dimensions": len(vector),
                "model": _text(model or "unknown", 120), "role": role,
                "data": base64.b64encode(struct.pack(f"<{len(vector)}d", *vector)).decode("ascii")}
    except (TypeError, ValueError, OverflowError, struct.error):
        return None


def _face_preview(path, area):
    """Crop only the detector-confirmed rectangle; never send a whole-image fallback."""
    from PIL import Image
    if not isinstance(area, dict):
        return None
    try:
        x, y, w, h = (int(area[k]) for k in ("x", "y", "w", "h"))
        if w <= 0 or h <= 0:
            return None
        with Image.open(path) as image:
            left, top = max(0, x), max(0, y)
            right, bottom = min(image.width, x+w), min(image.height, y+h)
            if left >= right or top >= bottom:
                return None
            crop = image.crop((left, top, right, bottom)).convert("RGB")
        # Bounded dimensions and bytes, even for a noisy photograph.
        crop.thumbnail((192, 192), Image.Resampling.LANCZOS)
        for quality in (85, 70, 50, 30, 15):
            stream = BytesIO()
            crop.save(stream, "JPEG", quality=quality, optimize=True)
            data = stream.getvalue()
            if len(data) <= MAX_FACE_PREVIEW:
                return {"mime_type": "image/jpeg", "width": crop.width, "height": crop.height,
                        "data": base64.b64encode(data).decode("ascii")}
        return None
    except (OSError, KeyError, TypeError, ValueError, OverflowError, Image.DecompressionBombError):
        return None


def _face_details(path, result, *, centroid=None):
    details = {"source_id": hashlib.sha256(os.fsencode(str(path))).hexdigest()}
    if os.environ.get("PIXELCUE_CUE_FACES") == "0":
        return details
    attrs = result.attributes if result is not None else {}
    vector = centroid if centroid is not None else (result.embedding if result is not None else None)
    if vector is not None:
        embedding = _face_embedding(vector, attrs.get("embedding_model"),
                                    "centroid" if centroid is not None else "sample")
        if embedding is not None:
            details["face_embedding"] = embedding
    preview = _face_preview(path, attrs.get("facial_area"))
    if preview is not None:
        details["face_preview"] = preview
    return details


@_best_effort
def face_discovered(path, result=None, *, cached=False):
    return emit("face.detected", path, "cached" if cached else "interpretation",
                "Face confirmed by detector" if not cached else "Cached face detection restored",
                _face_details(path, result))


@_best_effort
def cluster_discovered(path, count, *, result=None, centroid=None):
    details = {"member_count": count, "caveat": "Similarity is not verified identity."}
    # A cluster CUE includes its representative crop and the cluster centroid,
    # not a second copy of the representative's individual sample embedding.
    details.update(_face_details(path, result, centroid=centroid if centroid is not None else []))
    return emit("face.cluster", path, "interpretation", f"Face similarity cluster: {count} files", details)


def _number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


@_best_effort
def visual_discovered(analysis):
    """Emit independent, compact receipts; never serialize a model's full result."""
    if os.environ.get("PIXELCUE_CUES") == "0":
        return
    source = analysis.get("source", {})
    name = source.get("name", "image")
    measurements = analysis.get("measurements") or {}
    if measurements:
        colour = measurements.get("colour", {})
        palette = [_text(entry.get("hex"), 12) for entry in colour.get("palette", [])[:6]]
        emit("visual.measurement", name, "measurement", "Image measurements ready", {
            "palette": palette, "mean_saturation": _number(colour.get("mean_saturation")),
            "dimensions": source.get("analysis_dimensions", source.get("dimensions")),
        })
    for receipt in analysis.get("models", []):
        if receipt.get("status") != "completed":
            continue
        model = _text(receipt.get("name"), 100)
        result = receipt.get("result") or {}
        details = {"model": model}
        kind, summary = "visual.model", f"{model} result ready"
        if "words" in result:
            words = result["words"]
            if not words:
                continue
            kind, summary = "ocr.discovered", f"OCR: {len(words)} word regions"
            details["word_count"] = len(words)
            if os.environ.get("PIXELCUE_CUE_TEXT") == "1":
                details["words"] = [_text(w.get("text", ""), 80) for w in words[:20]]
        elif "detections" in result or "categories" in result:
            field = "detections" if "detections" in result else "categories"
            rows = result[field]
            if not rows:
                continue
            kind, summary = "objects.discovered" if field == "detections" else "categories.discovered", f"{model}: {len(rows)} {field}"
            details.update(count=len(rows), labels=[{"label": _text(r.get("label"), 80),
                            "score": _number(r.get("score"))} for r in rows[:20]])
        elif "caption" in result:
            kind, summary = "caption.discovered", "Model caption ready"
            details["caption"] = _text(result["caption"], 500)
        elif "tags" in result:
            # KeywordExtractionService already emits those tags.
            continue
        elif "axes" in result:
            kind, summary = "visual.interpretation", "Visual model prompt matches ready"
            details["matches"] = [{"axis": _text(axis, 64),
                                   "prompt": _text(rows[0].get("prompt"), 120),
                                   "cosine_similarity": _number(rows[0].get("cosine_similarity"))}
                                  for axis, rows in list(result["axes"].items())[:12] if rows]
        else:
            # Embeddings alone are not a semantic discovery.
            continue
        emit(kind, name, "interpretation", summary, details)


@_best_effort
def colors_discovered(source, samples):
    return emit("colour.sample", source.get("name", "image"), "measurement",
                f"{len(samples)} sampled colour(s)", {"count": len(samples), "samples": [
                    {key: sample[key] for key in ("x", "y", "hex", "hexa") if key in sample}
                    for sample in samples[:32]]})
