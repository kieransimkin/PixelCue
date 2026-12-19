"""Ground-truth trajectories for final settled positions, without pose models."""

import math

import numpy as np
import pytest

from pixelcue.footprint_events import SettledPlacementDetector, SubjectTracker


def detector(**options):
    defaults = dict(min_contact_frames=3, min_swing_frames=2, max_gap_frames=2,
                    confidence_threshold=.35, contact_speed_threshold=.01,
                    release_speed_threshold=.05)
    return SettledPlacementDetector(**{**defaults, **options})


def foot(x=30, y=90, *, foot_id="left", grounded=True, confidence=.95, points=None):
    result = {"foot_id": foot_id, "points": points or [[x, y], [x + 8, y], [x + 2, y - 2]],
              "confidence": confidence}
    if grounded is not None:
        result["grounded"] = grounded
    return result


def subject(feet, *, track_id="subject-1", subject_type="human", bbox=None):
    return {"track_id": track_id, "subject_type": subject_type,
            "bbox": bbox or [0, 0, 100, 100], "feet": feet}


def update(engine, index, feet, **options):
    engine.update(index, index / 30, [subject(feet)], **options)


def test_named_partial_landmarks_remain_comparable_when_one_is_clipped():
    left = {
        "_points": np.array([[10., 20.], [30., 20.]]),
        "_stability_ids": (("name", "big_toe"), ("name", "heel")),
        "_scale": 100.,
    }
    partial = {
        "_points": np.array([[30.5, 20.]]),
        "_stability_ids": (("name", "heel"),),
        "_scale": 100.,
    }
    unrelated = {
        "_points": np.array([[10., 20.]]),
        "_stability_ids": (("name", "small_toe"),),
        "_scale": 100.,
    }
    assert SettledPlacementDetector._distance(left, partial) == pytest.approx(.005)
    assert math.isinf(SettledPlacementDetector._distance(left, unrelated))


def test_initial_planted_foot_is_one_event_for_entire_stance():
    engine = detector()
    for frame in range(100):
        update(engine, frame, [foot()])
    events = engine.finish()
    assert len(events) == 1
    assert events[0]["frame_index"] == 0
    assert events[0]["frame_number"] == 1
    assert events[0]["confirmed_frame_index"] == 2
    assert events[0]["initial_contact"] is True
    assert events[0]["stance_end_frame_index"] == 99
    assert events[0]["ground_evidence"] == "provided_contact"


def test_heel_roll_waits_for_heel_and_toes_to_finish_moving():
    engine = detector()
    for frame, heel_y in enumerate([72, 77, 82, 87, 90, 90, 90, 90]):
        # Toe is on the floor throughout, but the heel is not yet settled.
        update(engine, frame, [foot(points=[[30, 90], [40, 90], [24, heel_y]])])
    events = engine.finish()
    assert len(events) == 1
    assert events[0]["frame_index"] == 4
    assert events[0]["confirmed_frame_index"] == 6


def test_slide_replaces_earlier_plateau_with_final_settled_position():
    engine = detector()
    positions = [10, 10, 10, 10, 13, 16, 19, 22, 22, 22, 22]
    for frame, x in enumerate(positions):
        update(engine, frame, [foot(x=x)])
    update(engine, 11, [foot(x=24, y=70, grounded=False)])
    update(engine, 12, [foot(x=28, y=60, grounded=False)])
    events = engine.finish()
    assert len(events) == 1
    assert events[0]["frame_index"] == 7
    assert events[0]["confirmed_frame_index"] == 9
    assert events[0]["stance_end_frame_index"] == 10
    assert events[0]["end_reason"] == "lift_off"


def test_rotation_with_stationary_centroid_does_not_pass_stability_check():
    engine = detector()
    for frame, angle in enumerate([90, 60, 30, 0, 0, 0, 0]):
        radians = math.radians(angle)
        vector = np.array([math.cos(radians), math.sin(radians)]) * 10
        centre = np.array([40, 80])
        points = [(centre - vector).tolist(), (centre + vector).tolist()]
        update(engine, frame, [foot(points=points)])
    events = engine.finish()
    assert len(events) == 1
    assert events[0]["frame_index"] == 3
    assert events[0]["confirmed_frame_index"] == 5


def test_provided_outline_must_settle_even_when_paw_landmark_stays_fixed():
    engine = detector()
    for frame, shift in enumerate([0, 5, 10, 10, 10, 10]):
        observation = foot(points=[[40, 90]])
        observation["_stability_points"] = observation["points"] + [
            [32 + shift, 85], [46 + shift, 85], [46 + shift, 95], [32 + shift, 95]
        ]
        update(engine, frame, [observation])
    events = engine.finish()
    assert len(events) == 1
    assert events[0]["frame_index"] == 2


def test_single_paw_appearance_must_settle_before_position_is_confirmed():
    engine = detector()
    for frame, shade in enumerate([0., .25, .5, .75, .75, .75, .75]):
        observation = foot(points=[[40, 90]])
        observation["_appearance"] = np.full((12, 12), shade, dtype=np.float32)
        update(engine, frame, [observation])
    events = engine.finish()
    assert len(events) == 1
    assert events[0]["frame_index"] == 3


def test_repeated_stances_return_multiple_placements_for_same_foot():
    engine = detector()
    sequence = [(10, 90, True)] * 4 + [(20, 50, False)] * 2
    sequence += [(35, 90, True)] * 5 + [(40, 50, False)] * 2
    for frame, (x, y, grounded) in enumerate(sequence):
        update(engine, frame, [foot(x=x, y=y, grounded=grounded)])
    events = engine.finish()
    assert [event["frame_index"] for event in events] == [0, 6]
    assert [event["initial_contact"] for event in events] == [True, False]
    assert all(event["foot_id"] == "left" for event in events)


def test_simultaneous_quadrupeds_keep_subject_and_each_paw_separate():
    engine = detector()
    ids = ["front_left", "front_right", "hind_left", "hind_right"]
    for frame in range(5):
        subjects = [subject([
            foot(x=10 + i * 20, foot_id=name, points=[[10 + i * 20, 90]])
            for i, name in enumerate(ids)
        ], track_id=name, subject_type="quadruped") for name in ["dog-1", "dog-2"]]
        engine.update(frame, frame / 30, subjects)
    events = engine.finish()
    assert len(events) == 8
    assert {(event["track_id"], event["foot_id"]) for event in events} == {
        (track, name) for track in ["dog-1", "dog-2"] for name in ids
    }
    assert all(event["frame_index"] == 0 for event in events)


def test_missing_frame_cannot_complete_confirmation_window():
    engine = detector()
    update(engine, 0, [foot()])
    engine.update(1, 1 / 30, [])
    for frame in [2, 3, 4]:
        update(engine, frame, [foot()])
    events = engine.finish()
    assert len(events) == 1
    assert events[0]["frame_index"] == 2
    assert events[0]["confirmed_frame_index"] == 4


def test_occlusion_emits_previous_stance_once_and_requires_new_swing():
    engine = detector()
    for frame in range(4):
        update(engine, frame, [foot()])
    for frame in [4, 5, 6]:
        engine.update(frame, frame / 30, [])
    for frame in range(7, 11):
        update(engine, frame, [foot()])
    assert len(engine.events) == 1
    assert engine.events[0]["end_reason"] == "tracking_lost"
    assert engine.events[0]["truncated"] is True
    for frame in [11, 12]:
        update(engine, frame, [foot(y=50, grounded=False)])
    for frame in range(13, 17):
        update(engine, frame, [foot(x=45)])
    events = engine.finish()
    assert [event["frame_index"] for event in events] == [0, 13]


def test_low_confidence_does_not_count_toward_settlement():
    engine = detector()
    for frame in range(3):
        update(engine, frame, [foot(confidence=.1)])
    for frame in range(3, 6):
        update(engine, frame, [foot(confidence=.9)])
    events = engine.finish()
    assert len(events) == 1
    assert events[0]["frame_index"] == 3


def test_stationary_airborne_foot_is_not_a_placement():
    engine = detector()
    for frame in range(10):
        update(engine, frame, [foot(y=40, grounded=False)])
    assert engine.finish() == []


def test_lower_envelope_rejects_swing_apex_beside_planted_foot():
    engine = detector()
    for frame in range(8):
        update(engine, frame, [foot(y=90, grounded=None),
                               foot(x=60, y=40, foot_id="right", grounded=None)])
    events = engine.finish()
    assert len(events) == 1
    assert events[0]["foot_id"] == "left"
    assert events[0]["ground_contact_is_inferred"] is True


def test_quadruped_foot_support_follows_perspective_instead_of_one_horizontal_line():
    engine = detector()
    ids = ["front_left", "front_right", "hind_left", "hind_right"]
    for frame in range(5):
        paws = [foot(foot_id=name, points=[[20 + i * 20, y]], grounded=None)
                for i, (name, y) in enumerate(zip(ids, [65, 75, 90, 95]))]
        engine.update(frame, frame / 30, [subject(paws, subject_type="quadruped")])
    events = engine.finish()
    assert {event["foot_id"] for event in events} == set(ids)
    assert all(event["frame_index"] == 0 for event in events)
    assert all(event["ground_contact_is_inferred"] for event in events)


def test_ground_polygon_supports_steep_perspective_without_shared_y_rejection():
    pytest.importorskip("cv2")
    engine = detector()
    roi = [[5, 15], [99, 15], [99, 99], [5, 99]]
    for frame in range(5):
        update(engine, frame, [
            foot(foot_id="front_left", points=[[25, 30]], grounded=None),
            foot(foot_id="hind_left", points=[[75, 95]], grounded=None),
            foot(foot_id="front_right", points=[[40, 45]], grounded=False),
        ], ground_roi=roi)
    events = engine.finish()
    assert {event["foot_id"] for event in events} == {"front_left", "hind_left"}
    assert all(event["ground_evidence"].endswith("+ground_roi") for event in events)


def test_per_foot_history_still_rejects_a_raised_paw_after_lift_off():
    engine = detector()
    for frame in range(10):
        rear_y = 75 if frame < 3 else 60
        update(engine, frame, [
            foot(foot_id="front", points=[[25, 95]], grounded=None),
            foot(foot_id="hind", points=[[75, rear_y]], grounded=None),
        ])
    events = engine.finish()
    rear = [event for event in events if event["foot_id"] == "hind"]
    assert len(rear) == 1
    assert rear[0]["frame_index"] == 0
    assert rear[0]["end_reason"] == "lift_off"


def test_scene_reset_drops_old_per_foot_floor_history():
    engine = detector()
    for frame in range(3):
        update(engine, frame, [foot(y=95, grounded=None)])
    engine.reset()
    for frame in range(3, 6):
        update(engine, frame, [foot(y=40, grounded=None)])
    assert [event["frame_index"] for event in engine.finish()] == [0, 3]


def test_ground_region_excludes_stationary_foot_outside_floor():
    pytest.importorskip("cv2")
    engine = detector()
    for frame in range(5):
        update(engine, frame, [foot(y=40)],
               ground_roi=[[0, 80], [100, 80], [100, 100], [0, 100]])
    assert engine.finish() == []


def test_camera_pan_compensation_retains_stationary_world_foot():
    engine = detector()
    for frame in range(6):
        pan = frame * 8
        compensation = np.array([[1., 0., -pan], [0., 1., 0.], [0., 0., 1.]])
        engine.update(frame, frame / 30, [subject([foot(x=30 + pan)],
                      bbox=[pan, 0, 100 + pan, 100])], world_from_frame=compensation)
    events = engine.finish()
    assert len(events) == 1
    assert events[0]["frame_index"] == 0


def test_camera_rotation_preserves_body_scale_for_stability():
    engine = detector()
    c = math.sqrt(.5)
    compensation = np.array([[c, c, 0.], [-c, c, 0.], [0., 0., 1.]])
    for frame, jitter in enumerate([0., .4, 0., .3]):
        update(engine, frame, [foot(x=30 + jitter)], world_from_frame=compensation)
    events = engine.finish()
    assert len(events) == 1
    assert events[0]["frame_index"] == 0


def test_final_short_plateau_does_not_claim_confirmed_placement():
    engine = detector()
    update(engine, 0, [foot(x=10)])
    update(engine, 1, [foot(x=30)])
    update(engine, 2, [foot(x=30)])
    assert engine.finish() == []


def test_discontinuity_never_confirms_across_scene_boundary():
    engine = detector()
    for frame in range(2):
        update(engine, frame, [foot()])
    engine.reset()
    for frame in range(2, 5):
        update(engine, frame, [foot()])
    events = engine.finish()
    assert len(events) == 1
    assert events[0]["frame_index"] == 2


def test_subject_tracker_matches_reordered_detections_and_keeps_species_separate():
    tracker = SubjectTracker()
    a = {"subject_type": "human", "bbox": [0, 0, 20, 100], "feet": []}
    b = {"subject_type": "quadruped", "bbox": [80, 0, 100, 100], "feet": []}
    first = tracker.update([a, b], 0)
    later = tracker.update([b, a], 1)
    assert later[0]["track_id"] == first[1]["track_id"]
    assert later[1]["track_id"] == first[0]["track_id"]


def test_duplicate_frame_indices_fail_instead_of_counting_as_stability():
    engine = detector()
    update(engine, 3, [foot()])
    with pytest.raises(ValueError, match="strictly increase"):
        update(engine, 3, [foot()])
