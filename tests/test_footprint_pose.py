"""Pose adapter contract checks with local dummy paths and model-free outputs."""

from types import SimpleNamespace
import hashlib
import sys

import numpy as np
import pytest

from pixelcue.footprint_pose import make_pose_backend
import pixelcue.footprint_onnx as onnx_adapters


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    root = tmp_path / "models"
    model_dir = root / "footprints"
    model_dir.mkdir(parents=True)
    for name in ("detector", "human_pose", "animal_pose"):
        (model_dir / f"{name}.onnx").write_bytes(b"synthetic path fixture, not model weights")
    state = SimpleNamespace(
        root=root, calls=[], pose_calls=[], boxes=np.empty((0, 4)), classes=np.empty(0),
        count=26, available=["CPUExecutionProvider"], activated=["CPUExecutionProvider"],
        size_overrides={}, keypoints=None, scores=None,
    )

    class Session:
        def __init__(self, name, size, count=None):
            self.name, self.size, self.count = name, size, count

        def get_inputs(self):
            size = state.size_overrides.get(self.name, self.size)
            return [SimpleNamespace(shape=[1, 3, size[1], size[0]])]

        def get_outputs(self):
            if self.count is None:
                return [SimpleNamespace(shape=[1, 8400, 85])]
            return [SimpleNamespace(shape=[1, self.count, 384]), SimpleNamespace(shape=[1, self.count, 512])]

        def get_providers(self):
            return state.activated

    class Detector:
        def __init__(self, path, **options):
            state.calls.append(("detector", path, options))
            width, height = options["model_input_size"]
            self.session = Session("detector", (width, height))

        def __call__(self, image):
            return state.boxes, state.classes

    class Pose:
        def __init__(self, path, **options):
            self.name = "human_pose" if "human" in path else "animal_pose"
            self.count = state.count if self.name == "human_pose" else 17
            state.calls.append((self.name, path, options))
            self.session = Session(self.name, options["model_input_size"], self.count)

        def __call__(self, image, *, bboxes):
            state.pose_calls.append((self.name, bboxes))
            if state.keypoints is not None:
                return state.keypoints, state.scores
            # Each point has a distinct value so incorrect anatomical mappings
            # cannot pass just because every landmark is located at the origin.
            points = np.array([[20.0 + i, 40.0 + i] for i in range(self.count)])
            scores = np.linspace(0.5, 0.95, self.count)
            return np.repeat(points[None], len(bboxes), axis=0), np.repeat(scores[None], len(bboxes), axis=0)

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(get_available_providers=lambda: state.available))
    monkeypatch.setattr(onnx_adapters, "YoloXSession", Detector)
    monkeypatch.setattr(onnx_adapters, "RTMPoseSession", Pose)
    return state


def test_auto_reports_all_missing_models_before_loading_runtime(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(FileNotFoundError) as error:
        make_pose_backend("auto", models_dir=tmp_path)
    assert all(name in str(error.value) for name in ("detector.onnx", "human_pose.onnx", "animal_pose.onnx"))
    assert "No models were downloaded" in str(error.value)


def test_mixed_subjects_keep_all_feet_and_filter_nonquadrupeds(runtime):
    runtime.boxes = np.array([[5, 10, 170, 190], [100, 40, 200, 180], [30, 50, 250, 190],
                              [20, 20, 60, 80], [10, 10, 20, 20]])
    runtime.classes = np.array([0, 16, 17, 14, 24])  # human, dog, horse, bird, backpack
    backend = make_pose_backend("auto", models_dir=runtime.root)
    subjects = backend.infer(np.zeros((200, 300, 3), dtype=np.uint8))
    assert [item["label"] for item in subjects] == ["person", "dog", "horse"]
    assert [len(item["feet"]) for item in subjects] == [2, 4, 4]
    assert subjects[1]["subject_type"] == "quadruped"
    assert subjects[1]["bbox"] == [100, 40, 200, 180]
    assert {foot["foot_id"] for foot in subjects[1]["feet"]} == {
        "front_left", "front_right", "hind_left", "hind_right",
    }
    assert subjects[1]["feet"][0]["points"] == [[27, 47]]
    assert subjects[1]["feet"][0]["parent_joint"] == [26, 46]
    assert all(call[2]["device"] == "cpu" for call in runtime.calls)
    assert backend.metadata["backend"] == "onnxruntime"


def test_halpe26_keeps_toes_and_heel_in_stable_order(runtime):
    runtime.boxes, runtime.classes = np.array([[0, 0, 200, 200]]), np.array([0])
    backend = make_pose_backend("human", models_dir=runtime.root)
    [subject] = backend.infer(np.zeros((200, 300, 3), dtype=np.uint8))
    left, right = subject["feet"]
    assert left["points"] == [[40, 60], [42, 62], [44, 64]]
    assert right["points"] == [[41, 61], [43, 63], [45, 65]]
    assert left["point_names"] == ["big_toe", "small_toe", "heel"]
    assert left["parent_joint"] == [35, 55]
    assert left["confidence"] == pytest.approx(0.86)
    assert len(runtime.calls) == 2  # No animal session allocated in human-only mode.


def test_wholebody133_is_explicit_and_uses_its_own_mapping(runtime):
    runtime.count = 133
    runtime.boxes, runtime.classes = np.array([[0, 0, 200, 200]]), np.array([0])
    backend = make_pose_backend("human", models_dir=runtime.root,
                                model_paths={"human_layout": "coco_wholebody133"})
    [subject] = backend.infer(np.zeros((200, 300, 3), dtype=np.uint8))
    assert subject["feet"][0]["points"] == [[37, 57], [38, 58], [39, 59]]
    assert subject["feet"][1]["points"] == [[40, 60], [41, 61], [42, 62]]


@pytest.mark.parametrize("classes,boxes", [([], []), ([14], [[0, 0, 30, 30]]), ([24], [[0, 0, 30, 30]])])
def test_empty_or_unsupported_detections_never_request_full_image_pose(runtime, classes, boxes):
    runtime.boxes, runtime.classes = np.array(boxes), np.array(classes)
    backend = make_pose_backend("auto", models_dir=runtime.root)
    assert backend.infer(np.zeros((100, 100, 3), dtype=np.uint8)) == []
    assert runtime.pose_calls == []


def test_auto_never_silently_reduces_to_humans(runtime):
    (runtime.root / "footprints" / "animal_pose.onnx").unlink()
    with pytest.raises(FileNotFoundError, match="animal_pose"):
        make_pose_backend("auto", models_dir=runtime.root)
    assert runtime.calls == []
    make_pose_backend("human", models_dir=runtime.root)
    assert len(runtime.calls) == 2


@pytest.mark.parametrize("bad", ["https://example.com/model.onnx", "weights.zip"])
def test_remote_or_packed_models_are_rejected_without_runtime_use(runtime, bad):
    with pytest.raises(ValueError, match="local .onnx"):
        make_pose_backend("human", models_dir=runtime.root, model_paths={"detector": bad})
    assert runtime.calls == []


@pytest.mark.parametrize("options", [
    {"human_layout": "openpose"}, {"human_input_size": "256,192"},
    {"human_input_size": "0x256"}, {"human_input_size": "9999x256"}, {"typo": "value"},
])
def test_configuration_errors_fail_early(runtime, options):
    with pytest.raises(ValueError):
        make_pose_backend("human", models_dir=runtime.root, model_paths=options)
    assert runtime.calls == []


def test_model_shape_mismatch_is_reported(runtime):
    runtime.size_overrides["human_pose"] = (288, 384)
    with pytest.raises(ValueError, match="does not match configured"):
        make_pose_backend("human", models_dir=runtime.root)


def test_size_overrides_have_documented_width_height_order(runtime):
    make_pose_backend("human", models_dir=runtime.root, model_paths={
        "detector_input_size": "640x416", "human_input_size": "288x384",
    })
    assert runtime.calls[0][2]["model_input_size"] == (640, 416)
    assert runtime.calls[1][2]["model_input_size"] == (288, 384)


def test_cuda_requests_do_not_silently_fall_back_to_cpu(runtime):
    with pytest.raises(RuntimeError, match="no CUDAExecutionProvider"):
        make_pose_backend("human", models_dir=runtime.root, device="cuda")
    assert runtime.calls == []
    runtime.available = ["CPUExecutionProvider", "CUDAExecutionProvider"]
    with pytest.raises(RuntimeError, match="did not activate"):
        make_pose_backend("human", models_dir=runtime.root, device="cuda:0")


def test_missing_runtime_gives_actionable_error(runtime, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(RuntimeError, match=r"pixelcue\[footprints\]"):
        make_pose_backend("human", models_dir=runtime.root)


def test_bad_pose_output_is_not_attached_to_wrong_subject(runtime):
    runtime.boxes, runtime.classes = np.array([[0, 0, 90, 90], [10, 0, 90, 90]]), np.array([0, 0])
    runtime.keypoints, runtime.scores = np.zeros((1, 26, 2)), np.ones((1, 26))
    backend = make_pose_backend("human", models_dir=runtime.root)
    with pytest.raises(ValueError, match="incompatible shapes"):
        backend.infer(np.zeros((100, 100, 3), dtype=np.uint8))


def test_unobserved_foot_does_not_become_zero_coordinate_placement(runtime):
    runtime.boxes, runtime.classes = np.array([[0, 0, 90, 90]]), np.array([0])
    runtime.keypoints, runtime.scores = np.full((1, 26, 2), 30.0), np.ones((1, 26))
    runtime.keypoints[0, 20] = [np.nan, 20]  # Left big toe missing.
    runtime.keypoints[0, 16] = [-1, 20]  # Right ankle outside image.
    backend = make_pose_backend("human", models_dir=runtime.root)
    [subject] = backend.infer(np.zeros((100, 100, 3), dtype=np.uint8))
    assert {foot["foot_id"] for foot in subject["feet"]} == {"left", "right"}
    left = next(foot for foot in subject["feet"] if foot["foot_id"] == "left")
    right = next(foot for foot in subject["feet"] if foot["foot_id"] == "right")
    assert left["point_names"] == ["small_toe", "heel"]
    assert left["_expected_point_count"] == 3
    assert right["parent_joint"] is None


def test_human_foot_with_only_one_visible_landmark_is_not_claimed(runtime):
    runtime.boxes, runtime.classes = np.array([[0, 0, 90, 90]]), np.array([0])
    runtime.keypoints, runtime.scores = np.full((1, 26, 2), 30.0), np.ones((1, 26))
    runtime.keypoints[0, 20] = [np.nan, 20]
    runtime.keypoints[0, 22] = [np.nan, 20]
    backend = make_pose_backend("human", models_dir=runtime.root)
    [subject] = backend.infer(np.zeros((100, 100, 3), dtype=np.uint8))
    assert [foot["foot_id"] for foot in subject["feet"]] == ["right"]


def test_box_coordinates_are_clipped_and_degenerate_boxes_skipped(runtime):
    runtime.boxes = np.array([[-10, -20, 110, 120], [20, 20, 20, 70]])
    runtime.classes = np.array([16, 16])
    backend = make_pose_backend("animal", models_dir=runtime.root)
    [subject] = backend.infer(np.zeros((100, 100, 3), dtype=np.uint8))
    assert subject["bbox"] == [0, 0, 100, 100]
    assert len(runtime.pose_calls[0][1]) == 1


def test_backend_releases_sessions_and_rejects_later_inference(runtime):
    backend = make_pose_backend("quadruped", models_dir=runtime.root)
    assert backend.metadata["selection"] == "animal"
    backend.close()
    assert backend.models == {}
    with pytest.raises(RuntimeError, match="closed"):
        backend.infer(np.zeros((100, 100, 3), dtype=np.uint8))


def test_model_receipt_has_byte_identity_and_runtime_versions(runtime):
    backend = make_pose_backend("auto", models_dir=runtime.root)
    expected = hashlib.sha256(b"synthetic path fixture, not model weights").hexdigest()
    assert backend.metadata["model_sha256"] == {
        "detector": expected, "human_pose": expected, "animal_pose": expected,
    }
    assert set(backend.metadata["runtime_versions"]) == {"opencv", "onnxruntime"}


def test_excessive_subjects_fail_before_any_pose_inference(runtime):
    runtime.boxes = np.repeat(np.array([[0, 0, 90, 90]]), 65, axis=0)
    runtime.classes = np.zeros(65, dtype=int)
    backend = make_pose_backend("auto", models_dir=runtime.root)
    with pytest.raises(ValueError, match="at most 64"):
        backend.infer(np.zeros((100, 100, 3), dtype=np.uint8))
    assert runtime.pose_calls == []
