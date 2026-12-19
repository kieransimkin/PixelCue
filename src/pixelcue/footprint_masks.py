"""Source-frame foot outlines and explicit, bounded binary-mask interchange.

The image-assisted mask describes visible foreground near the pose points. It
cannot reveal a hidden sole or measure the physical ground-contact patch.
Geometric fallback masks are labelled ``estimated_contact`` rather than being
presented as segmented observations.
"""

from __future__ import annotations

from collections.abc import Mapping
import math

import numpy as np


MAX_MASK_PIXELS = 16_000_000
MAX_RLE_RUNS = 1_000_000
_HIDDEN_SURFACE = (
    "This image-space outline does not measure the hidden sole or physical "
    "floor-contact area."
)


def _dimensions(shape):
    if not isinstance(shape, (list, tuple)) or len(shape) != 2:
        raise ValueError("Mask size must be [height, width]")
    if any(type(value) is not int or value <= 0 for value in shape):
        raise ValueError("Mask dimensions must be positive integers")
    height, width = shape
    if height * width > MAX_MASK_PIXELS:
        raise ValueError(f"Mask exceeds the {MAX_MASK_PIXELS}-pixel limit")
    return height, width


def encode_mask(binary):
    """Encode a binary H×W raster as row-major zero-first uncompressed RLE.

    This deliberately is not COCO's column-major compressed RLE. The explicit
    ``order: C`` and integer counts make JSON portable without pycocotools.
    """
    array = np.asarray(binary)
    if array.ndim != 2:
        raise ValueError("A binary mask must have two dimensions")
    height, width = _dimensions(list(array.shape))
    if array.dtype.kind not in "bui":
        raise ValueError("Mask values must be boolean or integer 0/1/255")
    if array.dtype.kind != "b" and np.any(
        (array != 0) & (array != 1) & (array != 255)
    ):
        raise ValueError("Mask values must be boolean or integer 0/1/255")
    flat = np.ravel(array != 0, order="C")
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    if len(changes) + 2 > MAX_RLE_RUNS:
        raise ValueError("Mask contains too many runs for a bounded JSON receipt")
    boundaries = np.concatenate(([0], changes, [flat.size]))
    counts = np.diff(boundaries).tolist()
    if flat[0]:
        counts.insert(0, 0)
    return {
        "encoding": "rle",
        "size": [height, width],
        "counts": counts,
        "order": "C",
    }


def decode_mask(mask):
    """Validate and decode one footprint RLE to a boolean source-sized array."""
    if not isinstance(mask, Mapping):
        raise ValueError("Mask must be an RLE object")
    if mask.get("encoding") != "rle" or mask.get("order") != "C":
        raise ValueError("Expected explicit row-major RLE (encoding=rle, order=C)")
    height, width = _dimensions(mask.get("size"))
    counts = mask.get("counts")
    if not isinstance(counts, (list, tuple)) or not 1 <= len(counts) <= MAX_RLE_RUNS:
        raise ValueError("Mask counts must be a bounded nonempty list")
    total = 0
    pixels = height * width
    for index, count in enumerate(counts):
        if type(count) is not int or count < 0 or (index and count == 0):
            raise ValueError("RLE counts must be positive integers after the first run")
        total += count
        if total > pixels:
            raise ValueError("RLE counts exceed the source raster")
    if total != pixels:
        raise ValueError("RLE counts do not cover the source raster")
    flat = np.zeros(pixels, dtype=bool)
    offset = 0
    for index, count in enumerate(counts):
        if index % 2:
            flat[offset:offset + count] = True
        offset += count
    return flat.reshape(height, width)


def _points(value, name, *, minimum=1, maximum=32):
    try:
        points = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain finite [x, y] coordinates") from exc
    if (
        points.ndim != 2 or points.shape[1:] != (2,)
        or not minimum <= len(points) <= maximum or not np.isfinite(points).all()
    ):
        raise ValueError(f"{name} must contain {minimum}..{maximum} finite [x, y] pairs")
    # Protect the int32 rasterizer and arithmetic from extreme sidecar numbers.
    if np.max(np.abs(points)) > 1_000_000:
        raise ValueError(f"{name} coordinates are out of range")
    return points


def _bbox(value, width, height):
    try:
        box = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("subject_bbox must be a finite [x1,y1,x2,y2] box") from exc
    if box.shape != (4,) or not np.isfinite(box).all():
        raise ValueError("subject_bbox must be a finite [x1,y1,x2,y2] box")
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1 or x2 <= 0 or y2 <= 0 or x1 >= width or y1 >= height:
        raise ValueError("subject_bbox must intersect the source raster")
    if np.max(np.abs(box)) > 1_000_000:
        raise ValueError("subject_bbox coordinates are out of range")
    return box


def _connected_at_points(binary, points, cv2):
    """Keep one foreground component anchored to this particular foot."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary.astype(np.uint8), connectivity=8
    )
    if count <= 1:
        return None
    point_labels = []
    height, width = binary.shape
    for x, y in np.rint(points).astype(int):
        if 0 <= x < width and 0 <= y < height and labels[y, x]:
            point_labels.append(int(labels[y, x]))
    if not point_labels:
        return None
    # Anchor support comes first; area only breaks ties between supported pieces.
    chosen = max(set(point_labels), key=lambda label: (
        point_labels.count(label), int(stats[label, cv2.CC_STAT_AREA])
    ))
    return labels == chosen


def _receipt(local_mask, origin, shape, *, kind, method, confidence, warnings, cv2):
    height, width = shape
    x0, y0 = origin
    if not np.any(local_mask):
        raise ValueError("The footprint has no pixels inside the source raster")
    contours, _ = cv2.findContours(
        local_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    contour = max(contours, key=cv2.contourArea)
    # Keep exact raster contours. Approximation would detach the outline from RLE.
    outline = (contour.reshape(-1, 2) + [x0, y0]).astype(int).tolist()
    yy, xx = np.nonzero(local_mask)
    full = np.zeros((height, width), dtype=bool)
    full[y0:y0 + local_mask.shape[0], x0:x0 + local_mask.shape[1]] = local_mask
    return {
        **encode_mask(full),
        "outline": outline,
        "bbox_xyxy": [int(xx.min() + x0), int(yy.min() + y0),
                       int(xx.max() + x0 + 1), int(yy.max() + y0 + 1)],
        "area_pixels": int(np.count_nonzero(local_mask)),
        "kind": kind,
        "method": method,
        "confidence": round(float(confidence), 4),
        "warnings": list(warnings),
    }


def _provided_polygon(polygon, shape, confidence, cv2):
    height, width = shape
    points = _points(polygon, "polygon", minimum=3, maximum=1024)
    contour = np.rint(points).astype(np.int32)
    if abs(cv2.contourArea(contour)) < 0.5:
        raise ValueError("Foot polygon must enclose a nonzero area")
    x0 = max(0, int(np.floor(points[:, 0].min())))
    y0 = max(0, int(np.floor(points[:, 1].min())))
    x1 = min(width, int(np.ceil(points[:, 0].max())) + 1)
    y1 = min(height, int(np.ceil(points[:, 1].max())) + 1)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Foot polygon does not intersect the source raster")
    local = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillPoly(local, [(contour - [x0, y0]).astype(np.int32)], 1)
    return _receipt(
        local.astype(bool), (x0, y0), shape, kind="provided_outline",
        method="observation_polygon", confidence=confidence,
        warnings=["Outline supplied by the observation source; it is not independently verified.",
                  _HIDDEN_SURFACE], cv2=cv2,
    )


def extract_footprint(bgr, foot, *, subject_bbox):
    """Extract one foot's mask from its selected settled frame, at source size.

    ``points`` are this foot's toe/heel landmarks (or a single paw/hoof point).
    An optional ``polygon`` supplies an explicit observed outline. Without it,
    seeded GrabCut is constrained to a small foot-local region. Failed or weak
    segmentation produces a clearly labelled geometry-only estimate.
    """
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("Footprint masks require PixelCue's sequence extra (OpenCV)") from exc
    image = np.asarray(bgr)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Footprint extraction requires an H×W×3 uint8 BGR frame")
    height, width = _dimensions(list(image.shape[:2]))
    if not isinstance(foot, Mapping):
        raise ValueError("foot must be an observation object")
    confidence = foot.get("confidence", 0.0)
    if isinstance(confidence, (bool, str)):
        raise ValueError("Foot confidence must be finite and between zero and one")
    try:
        confidence = float(confidence)
    except (TypeError, ValueError) as exc:
        raise ValueError("Foot confidence must be finite and between zero and one") from exc
    if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("Foot confidence must be finite and between zero and one")
    box = _bbox(subject_bbox, width, height)
    if foot.get("polygon") is not None:
        return _provided_polygon(foot["polygon"], (height, width), confidence, cv2)
    points = _points(foot.get("points"), "foot points")
    inside = ((points[:, 0] >= 0) & (points[:, 0] < width)
              & (points[:, 1] >= 0) & (points[:, 1] < height))
    if not inside.any():
        raise ValueError("Foot points do not intersect the source raster")
    points = points[inside]
    body_scale = min(float(box[3] - box[1]), float(max(height, width)))
    span = float(np.linalg.norm(np.ptp(points, axis=0)))
    if span > max(12.0, body_scale * 0.4):
        raise ValueError("Points span too much of the subject to describe one foot")
    radius = max(1.5, min(body_scale * 0.015, max(3.0, span * 0.2)))
    if len(points) == 1:
        radius = max(1.5, body_scale * 0.022)
    padding = max(4, int(math.ceil(radius * 3)))
    x0 = max(0, int(math.floor(points[:, 0].min())) - padding)
    y0 = max(0, int(math.floor(points[:, 1].min())) - padding)
    x1 = min(width, int(math.ceil(points[:, 0].max())) + padding + 1)
    y1 = min(height, int(math.ceil(points[:, 1].max())) + padding + 1)
    if (x1 - x0) * (y1 - y0) > 1_000_000:
        raise ValueError("Foot region exceeds the one-million-pixel segmentation limit")
    crop = np.ascontiguousarray(image[y0:y1, x0:x1])
    local_points = points - [x0, y0]
    integer_points = np.rint(local_points).astype(np.int32)
    fallback = np.zeros(crop.shape[:2], dtype=np.uint8)
    if len(points) > 1:
        hull = cv2.convexHull(integer_points)
        cv2.fillConvexPoly(fallback, hull, 1)
        kernel_radius = max(1, int(round(radius)))
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_radius * 2 + 1, kernel_radius * 2 + 1)
        )
        fallback = cv2.dilate(fallback, kernel)
    else:
        cv2.ellipse(fallback, tuple(integer_points[0]),
                    (max(2, int(round(radius * 1.5))), max(1, int(round(radius)))),
                    0, 0, 360, 1, -1)
    fallback = fallback.astype(bool)
    warnings = [_HIDDEN_SURFACE]
    if not inside.all():
        warnings.append("Out-of-frame foot landmarks were excluded.")
    segmented = None
    # A seed alone is not segmentation evidence: require actual foreground to
    # differ from surrounding pixels, stay away from the crop edge, and include
    # every reliable foot landmark without swallowing a large connected leg.
    if min(crop.shape[:2]) >= 5 and np.count_nonzero(fallback) >= 3:
        labels = np.full(crop.shape[:2], cv2.GC_PR_BGD, dtype=np.uint8)
        labels[fallback] = cv2.GC_PR_FGD
        for x, y in integer_points:
            if 0 <= x < labels.shape[1] and 0 <= y < labels.shape[0]:
                labels[y, x] = cv2.GC_FGD
        labels[0, :] = labels[-1, :] = cv2.GC_BGD
        labels[:, 0] = labels[:, -1] = cv2.GC_BGD
        try:
            cv2.grabCut(crop, labels, None, np.zeros((1, 65), np.float64),
                        np.zeros((1, 65), np.float64), 3, cv2.GC_INIT_WITH_MASK)
            candidate = _connected_at_points(
                (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD), local_points, cv2
            )
            if candidate is not None:
                area = int(np.count_nonzero(candidate))
                seed_area = int(np.count_nonzero(fallback))
                anchor_support = [bool(candidate[y, x]) for x, y in integer_points
                                  if 0 <= x < candidate.shape[1] and 0 <= y < candidate.shape[0]]
                border = np.zeros(candidate.shape, bool)
                border[1:2, :] = border[-2:-1, :] = True
                border[:, 1:2] = border[:, -2:-1] = True
                touching_edge = bool(np.any(candidate & border))
                foreground = crop[candidate].astype(float)
                background = crop[~candidate].astype(float)
                contrast = float(np.linalg.norm(np.median(foreground, axis=0)
                                                - np.median(background, axis=0)))
                if (area >= max(3, len(points) * 2) and 0.25 * seed_area <= area <= 5 * seed_area
                        and area <= crop.shape[0] * crop.shape[1] * 0.55
                        and all(anchor_support) and not touching_edge and contrast >= 18):
                    segmented = candidate
        except cv2.error:
            # Small/flat crops cannot always initialise GrabCut's colour model.
            segmented = None
    if segmented is not None:
        return _receipt(
            segmented, (x0, y0), (height, width), kind="visible_foot",
            method="pose_seeded_grabcut", confidence=confidence,
            warnings=warnings + ["Local foreground segmentation is an uncalibrated foot-outline hypothesis."],
            cv2=cv2,
        )
    return _receipt(
        fallback, (x0, y0), (height, width), kind="estimated_contact",
        method="pose_geometry", confidence=min(confidence, 0.5),
        warnings=warnings + ["Image segmentation was inconclusive; the mask is a geometric foot-location estimate."],
        cv2=cv2,
    )
