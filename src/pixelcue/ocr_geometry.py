"""Conservative, local-pixel geometry refinement for OCR boxes.

Only shrink a detected box when its border is approximately a uniform background
and foreground pixels are distinctly contrasted. No recognition labels, confidence,
ground-truth data, or additional detections are used. Fallback to original for
textured backgrounds, clipped regions or weak evidence.
"""

import numpy as np


def refine_text_box(image, box):
    x1, y1, x2, y2 = box
    if (
        not all(type(v) is int for v in box)
        or not (0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height)
        or min(x2 - x1, y2 - y1) < 8
    ):
        return list(box)
    a = np.asarray(image.crop((x1, y1, x2, y2)).convert("RGB"), dtype=np.int16)
    border = np.concatenate((a[0], a[-1], a[1:-1, 0], a[1:-1, -1]), axis=0)
    background = np.median(border, axis=0)
    edge_diff = np.max(np.abs(border - background), axis=1)
    if np.quantile(edge_diff, 0.95) > 12:
        return list(box)
    delta = np.max(np.abs(a - background), axis=2)
    mask = delta >= max(20, 4 * float(np.median(edge_diff)) + 6)
    coords = np.argwhere(mask)
    if len(coords) < 8 or len(coords) > 0.80 * mask.size:
        return list(box)
    top, left = coords.min(axis=0)
    bottom, right = coords.max(axis=0)
    # Keep one pixel of fringe; original is already the outer bound.
    result = [
        max(x1, x1 + int(left) - 1),
        max(y1, y1 + int(top) - 1),
        min(x2, x1 + int(right) + 2),
        min(y2, y1 + int(bottom) + 2),
    ]
    if result[2] - result[0] < 4 or result[3] - result[1] < 4:
        return list(box)
    return result
