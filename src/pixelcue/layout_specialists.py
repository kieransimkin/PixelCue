"""Opt-in, pinned, synthetic-layout specialists (not general screenshot OCR)."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from importlib.resources import files

from . import _layout_simple, _layout_medium, _layout_hard
from .layout_geometry import extract

SPECS = {
    "layout-cart-easy": ("simple", "simple dashboard", (480, 780, 340, 540),
        "49e3f8b8a364cfa3ff4d57f355fceeb379cb2f761760058b9fcd8f66cfe7d88f", 563,
        "1ce5cc40ea81cef8a6b17392c6bd10055060255e7af7977d0bc77d830c98865f"),
    "layout-cart-medium": ("medium", "two-column nested cards", (650, 900, 520, 740),
        "6f83bc3517cb1a71e7d65dc97415c88903ee5dd0b2dbbb495ee6b3a72c9fd453", 110,
        "661a36f550e28139cad8cfc08680684c83acb59da5bb838469b542c5fa690a5b"),
    "layout-cart-difficult": ("hard", "irregular grouped cards with seven-segment ordering badges", (800, 1020, 650, 880),
        "4c022597745b639cd8a60227b6bf733f3367a2bb276c058e5d9f378e159d80ba", 53,
        "ef15607a829f7a8325af67460b192cc0ec0b033d5f4d599e8f3cb41973620255"),
}
LAYOUT_PROFILES = {name: {"checkpoint": f"pixelcue-bundled:{spec[0]}-layout-cart",
    "task": "qualified synthetic raster layout: " + spec[1]} for name, spec in SPECS.items()}


@lru_cache(maxsize=3)
def _checkpoint(name):
    family, _, _, sha, _, _ = SPECS[name]
    data = files("pixelcue").joinpath("layout_checkpoints", family + ".json").read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError("Bundled layout checkpoint integrity check failed")
    return json.loads(data)


def _abstain(reason):
    return {"disposition": "abstain", "regions": [], "reading_order": [], "reason": reason}


def infer_layout(name, image, *, source=None):
    """Apply a specifically selected layout family to its original-size RGB raster."""
    family, scope, bounds, sha, count, archive_sha = SPECS[name]
    w, h = image.size
    x0, x1, y0, y1 = bounds
    reason = None
    if source is not None and (source.get("dimensions") != [w, h] or
            source.get("alpha", {}).get("nonopaque_fraction", 1) != 0 or
            source.get("source_mode") != "RGB" or source.get("frames") != 1):
        reason = "Requires an opaque, original-size, single-frame RGB raster; increase max_edge if resized"
    elif image.mode != "RGB" or not (x0 <= w <= x1 and y0 <= h <= y1):
        reason = "Raster dimensions or mode outside this layout family's tested envelope"
    elif image.getcolors(4) is None:
        reason = "Requires the qualified flat four-colour drawing palette, not arbitrary screenshots"
    elif any(image.getpixel(point) != image.getpixel((0, 0)) for point in ((w-1,0), (0,h-1), (w-1,h-1))):
        reason = "Expected a uniform canvas at the four corners"
    if reason:
        result = _abstain(reason)
    else:
        ck = _checkpoint(name)
        try:
            if family == "simple":
                pred, _ = _layout_simple.predict(ck, image)
                roles = pred["reading_order"]
                _, merged = extract(image)
                if merged or len(set(roles)) != len(roles) or (roles and "content_panel" not in roles):
                    result = _abstain("Ambiguous dashboard roles")
                else:
                    result = {"disposition": "complete", **pred}
            elif family == "medium":
                result, _ = _layout_medium.infer(ck, image)
                cards = [r["bbox"] for r in result["regions"] if r["label"] == "card"]
                if cards and (not 2 <= len(cards) <= 6 or len({c[0] for c in cards}) != 2):
                    result = _abstain("Expected two independent card columns")
            else:
                result, raw = _layout_hard.infer(ck, image)
                groups = [r for r in result["regions"] if r["label"] == "group"]
                strokes = {1: "bc", 2: "abdeg", 3: "abcdg", 4: "bcfg", 5: "acdfg", 6: "acdefg"}
                if groups and (len(groups) != 2 or any(
                        "".join(k for k, score in zip("abcdefg", m["stroke_features"], strict=True)
                                if score > .5) != strokes.get(m["digit"]) for m in raw["markers"])):
                    result = _abstain("Unrecognised badge or group topology")
        except ValueError as exc:
            result = _abstain(str(exc))
        if result["disposition"] == "abstain":
            result.setdefault("reason", "Scene model rejected ambiguous or incomplete hierarchy/order")
    return {**result, "dimensions": [w,h], "coordinate_space": "analysis_raster",
        "box_convention": "half-open xyxy pixels; parent references the parent's exact bbox",
        "reading_order_type": "role labels" if family == "simple" else "region boxes",
        "qualification": {"scope": scope, "heldout_correct": count, "heldout_cases": count,
            "checkpoint_sha256": sha, "evidence_archive_sha256": archive_sha,
            "limits": "Original synthetic family only; no general OCR, screenshot, document, or UI action qualification."}}
