"""Original synthetic fixtures: no trained models or private media."""

import json

import numpy as np
import pytest

from pixelcue.footprint_masks import (
    MAX_MASK_PIXELS,
    decode_mask,
    encode_mask,
    extract_footprint,
)


@pytest.mark.parametrize("value", [False, True])
def test_rle_solid_masks_have_zero_first_row_major_contract(value):
    raster = np.full((3, 7), value, dtype=bool)
    encoded = encode_mask(raster)
    assert encoded == {"encoding": "rle", "size": [3, 7], "order": "C",
                       "counts": [0, 21] if value else [21]}
    assert np.array_equal(decode_mask(encoded), raster)


def test_rle_asymmetric_mask_round_trip_and_json():
    raster = np.array([[0, 255, 255, 0], [255, 0, 0, 0], [0, 0, 255, 0]], dtype=np.uint8)
    encoded = json.loads(json.dumps(encode_mask(raster), allow_nan=False))
    assert encoded["counts"] == [1, 2, 1, 1, 5, 1, 1]
    assert np.array_equal(decode_mask(encoded), raster != 0)
    assert decode_mask(encoded).dtype == np.bool_


def test_rle_handles_noncontiguous_source():
    raster = (np.indices((9, 5)).sum(axis=0) % 3 == 1)[:, ::-1]
    assert not raster.flags.c_contiguous
    assert np.array_equal(decode_mask(encode_mask(raster)), raster)


@pytest.mark.parametrize("change", [
    {"size": [0, 4]}, {"size": [True, 4]}, {"size": [3.0, 4]},
    {"size": [1, MAX_MASK_PIXELS + 1]}, {"size": [3]},
    {"counts": [11]}, {"counts": [13]}, {"counts": [-1, 13]},
    {"counts": [True, 11]}, {"counts": [1.0, 11]}, {"counts": [0, 0, 12]},
    {"counts": []}, {"counts": "12"}, {"order": "F"}, {"encoding": "coco"},
])
def test_rle_rejects_malformed_or_unbounded_receipts(change):
    encoded = {"encoding": "rle", "size": [3, 4], "order": "C", "counts": [12]}
    with pytest.raises(ValueError):
        decode_mask({**encoded, **change})


@pytest.mark.parametrize("raster", [
    np.zeros((1, 2, 3), dtype=bool), np.zeros((0, 2), dtype=bool),
    np.array([[0.0, 1.0]]), np.array([[0, 2]], dtype=np.uint8),
])
def test_rle_encode_rejects_non_binary_arrays(raster):
    with pytest.raises(ValueError):
        encode_mask(raster)


@pytest.fixture
def cv2():
    return pytest.importorskip("cv2")


def test_provided_polygon_uses_exact_source_pixels_and_exclusive_bbox(cv2):
    frame = np.zeros((80, 120, 3), dtype=np.uint8)
    result = extract_footprint(frame, {
        "foot_id": "left", "points": [[35, 55]], "confidence": .9,
        "polygon": [[30, 50], [40, 50], [40, 60], [30, 60]],
    }, subject_bbox=[10, 0, 60, 75])
    mask = decode_mask(result)
    assert mask.shape == frame.shape[:2]
    assert mask[50:61, 30:41].all()
    assert mask.sum() == 121
    assert result["bbox_xyxy"] == [30, 50, 41, 61]
    assert result["area_pixels"] == 121
    assert result["kind"] == "provided_outline"
    assert result["method"] == "observation_polygon"
    assert any("not independently verified" in message for message in result["warnings"])
    assert all(30 <= x <= 40 and 50 <= y <= 60 for x, y in result["outline"])
    json.dumps(result, allow_nan=False)


def test_provided_polygon_clips_to_source_without_wrapping(cv2):
    frame = np.zeros((30, 30, 3), dtype=np.uint8)
    result = extract_footprint(frame, {
        "confidence": 1, "polygon": [[-6, 24], [6, 24], [6, 40], [-6, 40]],
    }, subject_bbox=[-10, -20, 20, 40])
    assert result["bbox_xyxy"] == [0, 24, 7, 30]
    mask = decode_mask(result)
    assert mask[24:, :7].all()
    assert not mask[:, 7:].any()


@pytest.mark.parametrize("polygon", [
    [[35, 35], [38, 35], [38, 38]], [[1, 1], [2, 2], [3, 3]],
    [[1, 1], [float("nan"), 2], [3, 1]], [[1, 1], [2, 2]],
    [[1, 1], [2, 2], [1e10, 1]],
])
def test_invalid_polygon_is_rejected(cv2, polygon):
    with pytest.raises(ValueError):
        extract_footprint(np.zeros((30, 30, 3), np.uint8),
                          {"confidence": .9, "polygon": polygon},
                          subject_bbox=[0, 0, 29, 29])


def test_synthetic_visible_foot_segments_foreground_with_no_neighbour_merge(cv2):
    frame = np.full((120, 160, 3), 220, np.uint8)
    frame[87:95, 50:71] = [30, 40, 70]
    frame[87:95, 80:101] = [30, 40, 70]  # Another foot is a distinct object.
    result = extract_footprint(frame, {
        "foot_id": "left", "points": [[52, 90], [68, 90], [54, 92]],
        "confidence": .95,
    }, subject_bbox=[30, 5, 115, 105])
    mask = decode_mask(result)
    assert result["kind"] == "visible_foot"
    assert result["method"] == "pose_seeded_grabcut"
    assert mask[90, 60]
    assert not mask[:, 80:].any()
    assert np.all(frame[mask] == [30, 40, 70])
    assert any("hidden sole" in message for message in result["warnings"])


def test_uniform_scene_falls_back_to_explicit_estimate(cv2):
    frame = np.full((120, 160, 3), 100, np.uint8)
    result = extract_footprint(frame, {
        "foot_id": "left", "points": [[52, 90], [68, 90], [54, 92]],
        "confidence": .95,
    }, subject_bbox=[30, 5, 115, 105])
    mask = decode_mask(result)
    assert result["kind"] == "estimated_contact"
    assert result["method"] == "pose_geometry"
    assert result["confidence"] <= .5
    assert 0 < mask.sum() < 500
    assert mask[90, 60]
    assert any("geometric" in message for message in result["warnings"])


def test_single_paw_at_frame_edge_remains_bounded(cv2):
    result = extract_footprint(np.zeros((80, 80, 3), np.uint8), {
        "foot_id": "front_left", "points": [[0, 79]], "confidence": .8,
    }, subject_bbox=[0, 0, 50, 80])
    mask = decode_mask(result)
    assert mask[79, 0]
    assert result["bbox_xyxy"][0] == 0
    assert result["bbox_xyxy"][3] == 80
    assert mask.sum() < 50


@pytest.mark.parametrize("foot", [
    {"points": [[-10, -10]], "confidence": .5},
    {"points": [[10, 20], [70, 70]], "confidence": .5},
    {"points": [[10, float("inf")]], "confidence": .5},
    {"points": [[10, 20]], "confidence": float("nan")},
    {"points": [[10, 20]], "confidence": True},
    {"points": [[10, 20]], "confidence": "0.9"},
    {"points": [[10, 20]], "confidence": 1.01},
])
def test_bad_foot_observations_are_rejected(cv2, foot):
    with pytest.raises(ValueError):
        extract_footprint(np.zeros((80, 80, 3), np.uint8), foot,
                          subject_bbox=[0, 0, 50, 80])
