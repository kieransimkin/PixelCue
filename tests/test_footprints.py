"""Lossless local video integration fixtures: clocks, settled frames and masks.

These original synthetic fixtures exercise plumbing, not pretrained accuracy.
No downloaded model weights, private media or external network is used.
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
import hashlib
import json

import av
import numpy as np
import pytest

from pixelcue.footprint_events import SettledPlacementDetector
from pixelcue.footprint_masks import decode_mask
from pixelcue.footprints import _prepare_subjects, analyse_foot_placements
import pixelcue.footprints as footprints


WIDTH, HEIGHT = 128, 96


def _foot(x, *, y=80, grounded=True, foot_id="left"):
    return {
        "foot_id": foot_id, "points": [[x, y]], "confidence": 1.0,
        "grounded": grounded,
        "polygon": [[x-4, y-2], [x+4, y-2], [x+5, y+2], [x-4, y+2]],
    }


def _subject(*feet, subject_type="human", track_id="walker"):
    return {"track_id": track_id, "subject_type": subject_type,
            "bbox": [4, 4, 124, 92], "feet": list(feet)}


def _clip(tmp_path, observations, *, pts=None, textured=True, stem="walking", camera_shifts=None,
          foreground_texture=None):
    """Use FFV1 with exact millisecond PTS; store frame index in one blue pixel."""
    path = tmp_path / f"{stem}.mkv"
    clock = list(range(0, len(observations)*40, 40)) if pts is None else pts
    rng = np.random.default_rng(7)
    background = (rng.integers(25, 75, (HEIGHT, WIDTH, 3), dtype=np.uint8)
                  if textured else np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8))
    if foreground_texture is not None:
        x1, y1, x2, y2 = foreground_texture
        background[y1:y2, x1:x2] = rng.integers(0, 255, (y2-y1, x2-x1, 3), dtype=np.uint8)
    time_base = Fraction(1, 1000)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("ffv1", rate=25)
        stream.codec_context.width = WIDTH
        stream.codec_context.height = HEIGHT
        stream.codec_context.pix_fmt = "bgr0"
        stream.time_base = stream.codec_context.time_base = time_base
        for index, stamp in enumerate(clock):
            image = (np.roll(background, camera_shifts[index], axis=1)
                     if camera_shifts is not None else background.copy())
            image[0, 0] = [index, 0, 0]
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts, frame.time_base = stamp, time_base
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    payload = {
        "schema": "pixelcue.foot-observations/1",
        "source": {"sha256": digest, "width": WIDTH, "height": HEIGHT},
        "provenance": "Original synthetic FFV1 test fixture; MIT licence.",
        "frames": [{"frame_index": i, "subjects": subjects}
                   for i, subjects in enumerate(observations)],
    }
    sidecar = tmp_path / f"{stem}.json"
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    return path, sidecar, payload


def test_partial_custom_landmarks_keep_stable_identity_at_frame_edge():
    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    diagnostics = Counter()
    first = _prepare_subjects(
        [_subject({
            "foot_id": "left",
            "points": [[20, 80], [30, 80], [140, 80]],
            "point_names": ["big_toe", "small_toe", "heel"],
            "confidence": .95,
        })],
        image, diagnostics,
    )[0]["feet"][0]
    second = _prepare_subjects(
        [_subject({
            "foot_id": "left",
            "points": [[20.5, 80], [30.5, 80], [140, 80]],
            "point_names": ["big_toe", "small_toe", "heel"],
            "confidence": .95,
        })],
        image, diagnostics,
    )[0]["feet"][0]
    assert first["landmark_visibility"] == "partial"
    assert first["visible_point_count"] == 2
    assert first["expected_point_count"] == 3
    assert first["visible_point_names"] == ["big_toe", "small_toe"]
    a = {"_points": first["_stability_points"], "_stability_ids": first["_stability_ids"], "_scale": 100.}
    b = {"_points": second["_stability_points"], "_stability_ids": second["_stability_ids"], "_scale": 100.}
    assert SettledPlacementDetector._distance(a, b) == pytest.approx(.005)
    assert diagnostics["partially_visible_feet"] == 2


def _analyse(path, sidecar, **options):
    defaults = dict(
        pose_backend="observations", observations_path=sidecar,
        camera_motion=False, contact_speed_threshold=0.003,
        release_speed_threshold=0.01,
    )
    defaults.update(options)
    return analyse_foot_placements(path, **defaults)


def _sliding_stance():
    # Two swing frames, two sliding frames, then a confirmed final plateau.
    return [[_subject(_foot(x, grounded=i >= 2))]
            for i, x in enumerate((10, 14, 20, 25, 30, 30, 30, 30))]


def test_selected_frame_follows_sliding_and_keeps_full_size_outline(tmp_path):
    path, sidecar, _ = _clip(tmp_path, _sliding_stance())
    result = _analyse(path, sidecar)
    assert result["status"] == "completed", result
    [placement] = result["placements"]
    assert placement["frame_index"] == 4
    assert placement["frame_number"] == 5
    assert placement["timestamp_seconds"] == pytest.approx(0.160)
    assert placement["confirmed_frame_index"] == 6
    mask = decode_mask(placement["footprint"])
    assert mask.shape == (HEIGHT, WIDTH)
    assert mask[80, 30]
    assert not mask[80, 20]  # Earlier touchdown/sliding location is absent.
    assert placement["footprint"]["kind"] == "provided_outline"


def test_first_decoded_frame_is_zero_and_display_number_one(tmp_path):
    path, sidecar, _ = _clip(tmp_path, [[_subject(_foot(30))] for _ in range(4)])
    result = _analyse(path, sidecar)
    [placement] = result["placements"]
    assert (placement["frame_index"], placement["frame_number"]) == (0, 1)
    assert placement["timestamp_seconds"] == pytest.approx(0.0)


def test_variable_frame_rate_uses_decoded_pts_not_nominal_fps(tmp_path):
    stamps = [0, 40, 95, 130, 205, 245, 310, 355]
    path, sidecar, _ = _clip(tmp_path, _sliding_stance(), pts=stamps)
    with av.open(str(path)) as container:
        actual = [float(frame.pts*frame.time_base) for frame in container.decode(video=0)]
    assert actual == pytest.approx([value/1000 for value in stamps])
    result = _analyse(path, sidecar)
    [placement] = result["placements"]
    assert placement["frame_index"] == 4
    assert placement["timestamp_seconds"] == pytest.approx(0.205)
    assert placement["timestamp_seconds"] != pytest.approx(4/25)


def test_end_frame_is_exclusive_and_dense_confirmation_is_required(tmp_path):
    path, sidecar, _ = _clip(tmp_path, _sliding_stance())
    # At exclusive end=6 the stable plateau has only frames 4 and 5.
    short = _analyse(path, sidecar, start_frame=2, end_frame=6)
    assert short["placements"] == []
    # Including frame 6 confirms onset frame 4, retaining absolute source indices.
    enough = _analyse(path, sidecar, start_frame=2, end_frame=7)
    assert [row["frame_index"] for row in enough["placements"]] == [4]


def test_multiple_subjects_and_simultaneous_feet_remain_separate(tmp_path):
    human = _subject(_foot(20, foot_id="left"), _foot(38, foot_id="right"))
    animal = _subject(
        *(_foot(x, foot_id=name) for x, name in zip(
            (60, 75, 90, 105), ("front_left", "front_right", "hind_left", "hind_right"))),
        subject_type="quadruped", track_id="animal-1",
    )
    path, sidecar, _ = _clip(tmp_path, [[human, animal] for _ in range(4)])
    result = _analyse(path, sidecar)
    assert len(result["placements"]) == 6
    assert {row["track_id"] for row in result["placements"]} == {"walker", "animal-1"}
    assert {row["frame_index"] for row in result["placements"]} == {0}
    masks = [decode_mask(row["footprint"]) for row in result["placements"]]
    for i, mask in enumerate(masks):
        assert mask.any()
        for other in masks[i+1:]:
            assert not np.array_equal(mask, other)


def test_empty_valid_observations_return_completed_empty_list(tmp_path):
    path, sidecar, _ = _clip(tmp_path, [[] for _ in range(4)])
    result = _analyse(path, sidecar)
    assert result["status"] == "completed"
    assert result["placements"] == []


def test_source_hash_and_dimensions_bind_observations_to_exact_video(tmp_path):
    path, sidecar, payload = _clip(tmp_path, _sliding_stance())
    payload["source"]["sha256"] = "0" * 64
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        _analyse(path, sidecar)
    with path.open("rb") as source:
        payload["source"]["sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
    payload["source"]["width"] += 1
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        _analyse(path, sidecar)


def test_duplicate_frame_indices_do_not_silently_replace_observations(tmp_path):
    path, sidecar, payload = _clip(tmp_path, _sliding_stance())
    payload["frames"].append(payload["frames"][0])
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        _analyse(path, sidecar)


@pytest.mark.parametrize("options", [
    {"start_frame": -1}, {"start_frame": 4, "end_frame": 3},
    {"max_frames": 0}, {"min_contact_frames": 0}, {"max_events": 0},
])
def test_invalid_frame_windows_and_budgets_fail_explicitly(tmp_path, options):
    path, sidecar, _ = _clip(tmp_path, _sliding_stance())
    with pytest.raises(ValueError):
        _analyse(path, sidecar, **options)


def test_mask_second_pass_uses_exact_selected_source_frame(tmp_path, monkeypatch):
    path, sidecar, _ = _clip(tmp_path, _sliding_stance())
    observed_frames = []
    original = footprints.extract_footprint

    def capture_source_frame(bgr, foot, *, subject_bbox):
        observed_frames.append(int(bgr[0, 0, 0]))
        return original(bgr, foot, subject_bbox=subject_bbox)

    monkeypatch.setattr(footprints, "extract_footprint", capture_source_frame)
    result = _analyse(path, sidecar)
    assert observed_frames == [4]
    assert observed_frames == [row["frame_index"] for row in result["placements"]]
    assert result["placements"][0]["pts"] == 160
    assert result["placements"][0]["time_base"] == "1/1000"


def test_frame_budget_is_dense_and_reports_truncation(tmp_path):
    path, sidecar, _ = _clip(tmp_path, _sliding_stance())
    result = _analyse(path, sidecar, max_frames=6)
    assert result["status"] == "partial"
    assert result["coverage"]["analysed_frames"] == 6
    assert result["coverage"]["frame_stride"] == 1
    assert result["coverage"]["truncated"] is True
    assert result["coverage"]["last_frame_index"] == 5
    assert result["placements"] == []


def test_missing_models_are_unavailable_not_empty_success(tmp_path):
    path, _, _ = _clip(tmp_path, [[] for _ in range(4)])
    result = analyse_foot_placements(path, pose_backend="auto", models_dir=tmp_path / "absent-models")
    assert result["status"] == "unavailable"
    assert result["placements"] == []
    assert result["coverage"]["analysed_frames"] == 0
    assert any("animal_pose" in warning and "human_pose" in warning for warning in result["warnings"])


def test_supported_camera_stationarity_preserves_placement(tmp_path):
    subject = _subject(_foot(30))
    subject["bbox"] = [10, 40, 50, 90]
    path, sidecar, _ = _clip(tmp_path, [[subject] for _ in range(5)])
    result = _analyse(path, sidecar, camera_motion=True)
    assert result["status"] == "completed", result
    assert len(result["placements"]) == 1
    assert result["placements"][0]["frame_index"] == 0
    assert result["diagnostics"]["camera_transitions"] == 4


def test_unsupported_camera_motion_reports_partial_without_assumed_stability(tmp_path):
    subject = _subject(_foot(30))
    subject["bbox"] = [10, 40, 50, 90]
    path, sidecar, _ = _clip(tmp_path, [[subject] for _ in range(5)], textured=False)
    result = _analyse(path, sidecar, camera_motion=True)
    assert result["status"] == "partial", result
    assert result["placements"] == []
    assert result["diagnostics"]["unavailable_camera_transitions"] == 4
    assert any("Camera correction" in warning for warning in result["warnings"])


def test_missing_observation_frame_is_reported_incomplete(tmp_path):
    path, sidecar, payload = _clip(tmp_path, _sliding_stance())
    payload["frames"] = [row for row in payload["frames"] if row["frame_index"] != 4]
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    result = _analyse(path, sidecar)
    assert result["status"] == "partial"
    assert result["diagnostics"]["missing_observation_frames"] == 1
    assert [row["frame_index"] for row in result["placements"]] == [5]


def test_requested_interval_does_not_exist_is_not_empty_success(tmp_path):
    path, sidecar, _ = _clip(tmp_path, _sliding_stance())
    with pytest.raises(ValueError, match="No source video frame"):
        _analyse(path, sidecar, start_frame=100)


@pytest.mark.parametrize("source", [None, [], "invalid"])
def test_malformed_sidecar_source_is_a_validation_error(tmp_path, source):
    path, sidecar, payload = _clip(tmp_path, _sliding_stance())
    payload["source"] = source
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        _analyse(path, sidecar)


def test_one_mask_failure_preserves_other_foot_placements(tmp_path, monkeypatch):
    subjects = [[_subject(_foot(30, foot_id="left"), _foot(60, foot_id="right"))]
                for _ in range(4)]
    path, sidecar, _ = _clip(tmp_path, subjects)
    original = footprints.extract_footprint

    def reject_one(bgr, foot, *, subject_bbox):
        if foot["foot_id"] == "left":
            raise RuntimeError("Synthetic one-foot mask failure")
        return original(bgr, foot, subject_bbox=subject_bbox)

    monkeypatch.setattr(footprints, "extract_footprint", reject_one)
    result = _analyse(path, sidecar)
    assert result["status"] == "partial"
    assert len(result["placements"]) == 2
    left = next(row for row in result["placements"] if row["foot_id"] == "left")
    right = next(row for row in result["placements"] if row["foot_id"] == "right")
    assert left["footprint"] is None
    assert any("Synthetic one-foot mask failure" in warning for warning in left["warnings"])
    assert decode_mask(right["footprint"])[80, 60]
    assert all(row["frame_index"] == 0 for row in result["placements"])


def test_pose_backend_is_closed_when_inference_fails(tmp_path, monkeypatch):
    path, _, _ = _clip(tmp_path, [[] for _ in range(4)])
    closed = []

    class FailingBackend:
        metadata = {"test": "synthetic failure"}

        def infer(self, bgr):
            raise RuntimeError("Synthetic pose inference failure")

        def close(self):
            closed.append(True)

    monkeypatch.setattr(footprints, "make_pose_backend", lambda *args, **kwargs: FailingBackend())
    with pytest.raises(RuntimeError, match="Synthetic pose inference failure"):
        analyse_foot_placements(path, pose_backend="human", camera_motion=False)
    assert closed == [True]


def test_camera_pan_preserves_ground_stationary_foot(tmp_path):
    shifts = [0, 2, 4, 6, 8]
    observations = []
    for shift in shifts:
        subject = _subject(_foot(30 + shift))
        subject["bbox"] = [10 + shift, 40, 50 + shift, 90]
        observations.append([subject])
    path, sidecar, _ = _clip(tmp_path, observations, camera_shifts=shifts)
    result = _analyse(path, sidecar, camera_motion=True)
    assert result["status"] == "completed", result
    assert len(result["placements"]) == 1
    assert result["placements"][0]["frame_index"] == 0
    assert result["diagnostics"]["camera_transitions"] == len(shifts)-1


def test_foreground_texture_does_not_prove_camera_stationarity(tmp_path):
    subject = _subject(_foot(30))
    subject["bbox"] = [10, 40, 50, 90]
    path, sidecar, _ = _clip(
        tmp_path, [[subject] for _ in range(5)], textured=False,
        foreground_texture=(10, 40, 50, 90),
    )
    result = _analyse(path, sidecar, camera_motion=True)
    assert result["status"] == "partial", result
    assert result["placements"] == []
    assert result["diagnostics"]["unavailable_camera_transitions"] == 4
